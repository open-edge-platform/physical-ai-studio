# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Index a LeRobot dataset and run ``flux-action train`` inside the locked worker environment.

Plain Python handler invoked by ``physicalai.isolate.Worker`` (for Studio runs with progress
and cancellation) or ``physicalai.isolate.run_handler`` (for ``physicalai train flux3`` with
inherited terminal streams). Trains on every visible GPU, under ``torchrun`` when there are
several. Needs no imports from ``physicalai``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def _command(request: dict[str, Any], world: int) -> tuple[Any, list[str]]:
    """Index the dataset, write the resolved config for *world* GPUs, and return the training command.

    Returns:
        The upstream ``TrainConfig`` and the command that trains with it.

    Raises:
        ValueError: If the global batch size does not split evenly across the GPUs.
    """
    from flux_action.data.lerobot.index import index_dataset
    from flux_action.training.trainer import TrainConfig

    # Studio-owned paths go last so they win over the config and user overrides; JSON keeps them strings.
    paths = [f"{key}={json.dumps(request[key])}" for key in ("source_root", "index_dir", "output_dir")]
    config = TrainConfig.from_file(request["config"], [*request["overrides"], *paths])
    # The index must cut windows as long as the policy's action chunk.
    index = {"chunk_size": config.policy["chunk_size"]} if "chunk_size" in config.policy else {}
    index.update(request["index"])
    summary = index_dataset(request["source_root"], request["index_dir"], request["cameras"], **index)

    if (batch := request.get("global_batch_size")) is not None:
        if batch < world or batch % world:
            msg = f"The global batch size {batch} must be a multiple of the {world} visible GPU(s)."
            raise ValueError(msg)
        per_gpu = batch // world
        # Keep the recipe's windows per GPU as the ceiling; accumulate gradients for the rest.
        cap = min(config.windows_per_rank, per_gpu)
        config.windows_per_rank = max(n for n in range(1, cap + 1) if per_gpu % n == 0)
        config.grad_accumulation = per_gpu // config.windows_per_rank
    if not any(item.startswith("visits_per_epoch=") for item in request["overrides"]):
        # shortcut: visits just enough for one epoch to fill an update, so a tiny dataset rebuilds its loader
        # every few updates; set visits_per_epoch explicitly when that overhead shows in data_wait.
        needed = world * config.num_workers * config.windows_per_rank * config.grad_accumulation
        episodes = max(1, int(summary["counts"]["train_episodes"]))
        config.visits_per_epoch = max(config.visits_per_epoch, math.ceil(needed / episodes))

    path = Path(config.output_dir) / "flux3_train.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config.to_dict(), indent=2) + "\n", encoding="utf-8")
    print(f"flux3: training on {world} GPU(s) with {path}", flush=True)  # ruff: ignore[print]
    launcher = ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world}"] if world > 1 else []
    return config, ["python", *launcher, "-m", "flux_action.cli", "train", "--config", str(path)]


def train(
    ctx: Any,  # ruff: ignore[any-type]  # Worker context injected by physicalai.isolate.
    request: dict[str, Any],
) -> dict[str, str | None]:
    """Index the dataset and run ``flux-action train`` inside the isolated worker environment.

    Returns:
        Mapping with ``output_dir`` and ``checkpoint`` paths (or ``None``).
    """
    import torch
    from flux_action.training.checkpoint import latest_checkpoint

    config, command = _command(request, max(1, torch.cuda.device_count()))
    # Upstream logs one JSON line per log_every updates; other lines (checkpoint, epoch) carry an "event".
    ctx.run_subprocess(command, total=config.steps, is_progress=lambda record: "loss" in record)
    checkpoint = latest_checkpoint(config.output_dir)
    return {"output_dir": str(config.output_dir), "checkpoint": checkpoint and str(checkpoint)}
