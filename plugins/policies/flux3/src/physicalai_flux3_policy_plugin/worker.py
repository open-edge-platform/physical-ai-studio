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
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

_DEFAULT_SAMPLER: dict[str, Any] = {
    "sampler": "euler",
    "num_inference_steps": 4,
    "sampler_shift": 6.93,
    "guidance_scale": 3.0,
}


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


def export_checkpoint(
    ctx: Any,  # ruff: ignore[any-type]  # Worker context injected by physicalai.isolate.
    *,
    checkpoint: str,
    output_dir: str,
    dtype: str = "bfloat16",
) -> dict[str, str]:
    """Export a ``step-N`` training checkpoint to a standalone inference directory.

    Returns:
        Mapping containing the populated ``output_dir``.
    """
    command = [
        "python",
        "-m",
        "flux_action.cli",
        "export-checkpoint",
        "--checkpoint",
        checkpoint,
        "--output",
        output_dir,
        "--dtype",
        dtype,
    ]
    ctx.run_subprocess(command)
    return {"output_dir": output_dir}


def _apply_sampler_settings(config: Any, sampler: dict[str, Any] | None) -> None:  # ruff: ignore[any-type]
    """Fill missing sampler fields with SO-101 defaults and apply explicit overrides."""
    for name, default in _DEFAULT_SAMPLER.items():
        if getattr(config, name, None) is None:
            setattr(config, name, default)
    if sampler:
        for name, value in sampler.items():
            if value is not None:
                setattr(config, name, value)


class InferenceServer:
    """Stateful FLUX 3 inference worker loaded inside the locked ``flux-action`` environment."""

    def __init__(self) -> None:
        """Initialize an empty inference server before :meth:`load`."""
        self._policy: Any = None
        self._device: str = "cuda"
        self._frame_hw: tuple[int, int] = (256, 256)
        self._seed: int | None = None

    def load(
        self,
        ctx: Any,  # ruff: ignore[any-type,unused-method-argument]
        *,
        model_dir: str,
        device: str = "cuda",
        sampler: dict[str, Any] | None = None,
        frame_hw: list[int] | tuple[int, int] = (256, 256),
        compile: bool = False,  # ruff: ignore[builtin-argument-shadowing]
        seed: int | None = None,
        offline: bool = True,
        video_vae_id: str | None = None,
        text_encoder_id: str | None = None,
    ) -> dict[str, Any]:
        """Load a standalone FLUX 3 export and prepare it for inference.

        Returns:
            Model metadata (``camera_order``, ``action_dim``, ``n_action_steps``).
        """
        if offline:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")

        import torch
        from flux_action.policy import FluxActionPolicy

        load_kwargs: dict[str, Any] = {"device": device}
        if video_vae_id is not None:
            from flux_action.models.video_vae import load_video_vae

            load_kwargs["video_vae"] = load_video_vae(video_vae_id, compile_model=False)
        if text_encoder_id is not None:
            from flux_action.models.text_encoder import load_text_encoder

            load_kwargs["text_encoder"] = load_text_encoder(text_encoder_id, compile_model=False)

        policy = FluxActionPolicy.from_pretrained(model_dir, **load_kwargs)
        if video_vae_id is not None:
            policy.config.video_vae_id = video_vae_id
        if text_encoder_id is not None:
            policy.config.text_encoder_id = text_encoder_id

        _apply_sampler_settings(policy.config, sampler)
        if seed is not None:
            policy.config.inference_seed = seed
            if hasattr(torch, "manual_seed"):
                torch.manual_seed(seed)

        policy.prepare_inference(compile=compile)
        policy.reset()

        self._policy = policy
        self._device = device
        self._frame_hw = (frame_hw[0], frame_hw[1])
        self._seed = seed

        return {
            "camera_order": list(policy.config.camera_order),
            "action_dim": int(policy.config.action_dim),
            "n_action_steps": int(policy.config.n_action_steps),
        }

    def predict(
        self,
        ctx: Any,  # ruff: ignore[any-type,unused-method-argument]
        *,
        images: dict[str, np.ndarray],
        state: np.ndarray,
        task: str,
        seed: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Run one step of FLUX 3 ``select_action`` on the loaded policy.

        Returns:
            Mapping with ``action`` as a contiguous ``(1, 1, action_dim)`` ``float32`` array.

        Raises:
            RuntimeError: If :meth:`load` has not been called yet.
        """
        if self._policy is None:
            msg = "FLUX 3 policy not loaded. Call load() first."
            raise RuntimeError(msg)

        import numpy as np
        import torch
        from torch.nn import functional

        state_arr = np.ascontiguousarray(state, dtype=np.float32)
        if not state_arr.flags.writeable:
            state_arr = state_arr.copy()

        batch: dict[str, Any] = {
            "task": [task],
            "state": torch.from_numpy(state_arr)[None].to(self._device),
        }
        for key, frame in images.items():
            frame_arr = np.ascontiguousarray(frame, dtype=np.uint8)
            if not frame_arr.flags.writeable:
                frame_arr = frame_arr.copy()
            tensor = torch.from_numpy(frame_arr).permute(2, 0, 1)[None].float()
            resized = (
                functional
                .interpolate(tensor, size=self._frame_hw, mode="bilinear", align_corners=False)
                .round()
                .clamp(0, 255)
                .to(torch.uint8)
                .to(self._device)
            )
            batch[key] = resized

        if seed is not None:
            self._policy.config.inference_seed = seed

        with torch.no_grad():
            action = self._policy.select_action(batch).float().cpu().numpy().reshape(1, 1, -1)
        return {"action": np.ascontiguousarray(action, dtype=np.float32)}

    def reset(
        self,
        ctx: Any,  # ruff: ignore[any-type,unused-method-argument]
    ) -> None:
        """Reset the loaded policy's internal queues, caches, and observation history."""
        if self._policy is not None:
            if self._seed is not None:
                self._policy.config.inference_seed = self._seed
            self._policy.reset()
