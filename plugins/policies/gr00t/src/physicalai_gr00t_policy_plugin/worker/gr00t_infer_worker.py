# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Serve GR00T inference requests inside a ``physicalai.isolate.Worker``.

Two package formats are supported:

- ``native``: upstream ``Gr00tPolicy`` on PyTorch (native environment);
- ``openvino``: the Robotics AI Suite single-IR OpenVINO path (patched environment).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gr00t_patches as patches
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping


class InferenceServer:
    """Hold one loaded GR00T policy and serve ``isolate.Worker`` RPC calls."""

    def __init__(self) -> None:
        """Create a server with no policy loaded."""
        self.policy: Any = None

    def load(
        self,
        ctx: Any,
        format: str,  # ruff: ignore[builtin-argument-shadowing]  # Matches package descriptor field.
        path: str,
        embodiment_tag: str,
        device: str = "auto",
        *,
        static_shape: bool = False,
        cache_dir: str | None = None,
    ) -> dict[str, Any]:
        """Load a native checkpoint or an OpenVINO single-IR export.

        Returns:
            Model description used by the host to validate its I/O mapping.

        Raises:
            ValueError: If *format* is unknown.
        """
        patches.guard_remote_code()
        started = time.monotonic()
        if format == "native":
            resolved_device = _torch_device(device)
            from gr00t.policy.gr00t_policy import Gr00tPolicy

            self.policy = Gr00tPolicy(
                embodiment_tag=embodiment_tag,
                model_path=path,
                device=resolved_device,
                strict=True,
            )
        elif format == "openvino":
            resolved_device = _openvino_device(device)
            self.policy = patches.suite_openvino_policy(
                patches.project_dir(ctx),
                Path(path),
                embodiment_tag,
                resolved_device,
                static_shape=bool(static_shape),
                cache_dir=cache_dir,
            )
        else:
            msg = f"Unknown GR00T package format {format!r}."
            raise ValueError(msg)
        configs = self.policy.modality_configs
        action_head = self.policy.model.action_head.config
        return {
            "device": resolved_device,
            "load_seconds": time.monotonic() - started,
            "video_keys": list(configs["video"].modality_keys),
            "state_keys": list(configs["state"].modality_keys),
            "action_keys": list(configs["action"].modality_keys),
            "video_horizon": len(configs["video"].delta_indices),
            "state_horizon": len(configs["state"].delta_indices),
            "action_horizon": len(configs["action"].delta_indices),
            "language_key": self.policy.language_key,
            "model_action_horizon": int(action_head.action_horizon),
            "max_action_dim": int(action_head.max_action_dim),
        }

    def predict(
        self,
        video: Mapping[str, np.ndarray],
        state: Mapping[str, np.ndarray],
        task: str,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run one GR00T action-chunk prediction.

        Returns:
            Unbatched per-key actions and the worker-side latency.

        Raises:
            RuntimeError: If no policy is loaded.
        """
        if self.policy is None:
            msg = "Load a GR00T package before predicting."
            raise RuntimeError(msg)
        observation = {
            "video": {key: value[np.newaxis, np.newaxis] for key, value in video.items()},
            "state": {key: value[np.newaxis].astype(np.float32) for key, value in state.items()},
            "language": {self.policy.language_key: [[str(task)]]},
        }
        started = time.monotonic()
        with patches.seeded_noise(seed):
            actions, _ = self.policy.get_action(observation)
        latency = time.monotonic() - started
        return {
            "actions": {key: np.asarray(value[0], dtype=np.float32) for key, value in actions.items()},
            "latency_seconds": latency,
        }

    def reset(self) -> None:
        """Reset worker-side policy state if a policy is loaded."""
        if self.policy is not None:
            self.policy.reset()


def _torch_device(requested: str) -> str:
    import torch

    if requested in {"auto", ""}:
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def _openvino_device(requested: str) -> str:
    if requested in {"auto", "", "cpu"}:
        return "CPU"
    return requested.upper()
