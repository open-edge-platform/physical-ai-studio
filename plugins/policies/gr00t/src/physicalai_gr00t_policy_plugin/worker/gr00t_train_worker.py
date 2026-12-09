# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run upstream GR00T fine-tuning inside the pinned native environment.

The worker executes Isaac-GR00T's own ``launch_finetune.py`` with the native
command-line flags. It adds only Physical AI policy around the native run:

- remote model code is refused (upstream defaults to ``trust_remote_code``);
- training runs on one GPU, the first visible one, as upstream's single-GPU recipe does;
- LeRobot v3.0 datasets are read as recorded (upstream reads only v2.1);
- training progress and cancellation flow through ``physicalai.isolate``'s ``ctx``;
- an explicit backbone-source override can replace the gated default
  backbone repository for development (``PHYSICALAI_GR00T_BACKBONE_SOURCE``).

It also records ``physicalai_run.json`` beside the native checkpoint so a later
export knows the dataset, embodiment, and pins that produced the checkpoint.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import json
import os
import runpy
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import gr00t_lerobot_v3 as lerobot_v3
from gr00t_worker_common import guard_remote_code, install_hf_progress, single_gpu

if TYPE_CHECKING:
    from collections.abc import Sequence

RUN_INFO_NAME = "physicalai_run.json"
_BACKBONE_ENV = "PHYSICALAI_GR00T_BACKBONE_SOURCE"


def train(ctx: Any, argv: Sequence[str]) -> dict[str, str | None]:  # ruff: ignore[any-type]
    """Train with native GR00T arguments and return the output and checkpoint paths.

    Works in both hosted RPC mode (``ctx.hosted is True``, streaming progress and
    handling cancellation) and direct CLI mode (``ctx.hosted is False``,
    inheriting terminal streams and propagating ``SystemExit`` from flags such as
    ``--help``).

    Returns:
        Mapping with ``output_dir`` and ``checkpoint`` paths.

    Raises:
        RuntimeError: If the GR00T project path is unset or native fine-tuning
            exited without building a training config.
    """
    if (device := single_gpu(os.environ)) is not None:
        print(f"GR00T fine-tunes on one GPU: CUDA_VISIBLE_DEVICES={device}", file=sys.stderr)
    ctx.raise_if_cancelled()

    guard_remote_code()
    lerobot_v3.install()
    if ctx.project is None:
        msg = "PHYSICALAI_WORKER_PROJECT must name the Isaac-GR00T checkout of this environment."
        raise RuntimeError(msg)
    script = Path(ctx.project) / "gr00t" / "experiment" / "launch_finetune.py"
    backbone = os.environ.get(_BACKBONE_ENV) or None
    state: dict[str, Any] = {}

    from gr00t.experiment import experiment
    from transformers import AutoModel, TrainerCallback

    native_run = experiment.run
    native_from_pretrained = AutoModel.from_pretrained

    def run(config: Any) -> Any:  # ruff: ignore[any-type]
        if config.training.num_gpus > 1 and int(os.environ.get("WORLD_SIZE", "1")) <= 1:
            msg = (
                f"num_gpus={config.training.num_gpus}: the GR00T plugin fine-tunes on one GPU. "
                "Multi-GPU training (upstream's torchrun recipe) is not supported yet."
            )
            raise ValueError(msg)
        config.training.transformers_trust_remote_code = False
        if backbone:
            config.model.model_name = backbone
        state["config"] = config
        state["output_dir"] = _output_dir(config)
        return native_run(config)

    def from_pretrained(*args: Any, **kwargs: Any) -> Any:  # ruff: ignore[any-type]
        kwargs.setdefault("model_name", backbone)
        return native_from_pretrained(*args, **kwargs)

    progress_trainer = install_hf_progress(experiment.Gr00tTrainer, ctx, callback_base=TrainerCallback, state=state)
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(experiment, "run", run))
        stack.enter_context(patch.object(experiment, "Gr00tTrainer", progress_trainer))
        if backbone:
            stack.enter_context(patch.object(AutoModel, "from_pretrained", from_pretrained))
        stack.enter_context(patch.object(sys, "argv", [str(script), *(str(token) for token in argv)]))
        runpy.run_path(str(script), run_name="__main__")

    if "output_dir" not in state:
        msg = "Native fine-tuning finished without building a training configuration."
        raise RuntimeError(msg)
    output_dir: Path = state["output_dir"]
    _write_run_info(output_dir, state, backbone)
    if state.get("cancelled_step") is not None:
        ctx.raise_if_cancelled(state["cancelled_step"])
    return {"output_dir": str(output_dir), "checkpoint": str(output_dir)}


def _output_dir(config: Any) -> Path:  # ruff: ignore[any-type]
    output_dir = Path(config.training.output_dir)
    if config.training.experiment_name is not None:
        output_dir /= config.training.experiment_name
    return output_dir.resolve()


def _dataset(config: Any) -> tuple[str | None, str | None]:  # ruff: ignore[any-type]
    datasets = list(getattr(config.data, "datasets", None) or [])
    if not datasets:
        return None, None
    first = datasets[0]
    paths = first.get("dataset_paths") if isinstance(first, dict) else getattr(first, "dataset_paths", None)
    tag = first.get("embodiment_tag") if isinstance(first, dict) else getattr(first, "embodiment_tag", None)
    path = str(Path(paths[0]).resolve()) if paths else None
    return path, (str(getattr(tag, "value", tag)) if tag is not None else None)


def _write_run_info(output_dir: Path, state: dict[str, Any], backbone: str | None) -> None:
    config = state["config"]
    dataset_path, embodiment_tag = _dataset(config)
    info = {
        "format": 1,
        "framework": "gr00t",
        "policy": "gr00t_n1d7",
        "worker": {
            "framework": "gr00t",
            "package": "gr00t",
            "version": importlib.metadata.version("gr00t"),
        },
        "base_model_path": config.training.start_from_checkpoint,
        "dataset_path": dataset_path,
        "embodiment_tag": embodiment_tag,
        "backbone_source": config.model.model_name,
        "backbone_override": backbone is not None,
        "max_steps": config.training.max_steps,
        "global_step": state.get("global_step"),
        "cancelled_step": state.get("cancelled_step"),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / RUN_INFO_NAME).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
