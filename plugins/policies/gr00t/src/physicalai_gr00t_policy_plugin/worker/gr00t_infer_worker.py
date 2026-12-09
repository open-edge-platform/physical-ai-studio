# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Serve GR00T inference requests inside a ``physicalai.isolate.Worker``.

Two package formats are supported:

- ``native``: upstream ``Gr00tPolicy`` on PyTorch (native environment);
- ``openvino``: the Robotics AI Suite single-IR OpenVINO path (patched environment).
"""

from __future__ import annotations

import contextlib
import hashlib
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import numpy as np
from gr00t_worker_common import guard_remote_code, project_dir

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping


class InferenceServer:
    """Hold one loaded GR00T policy and serve ``isolate.Worker`` RPC calls."""

    def __init__(self) -> None:
        """Create a server with no policy loaded."""
        self.policy: Any = None

    def load(
        self,
        ctx: Any,  # ruff: ignore[any-type]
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
        guard_remote_code()
        model_path = Path(path)
        started = time.monotonic()
        if format == "native":
            resolved_device = _torch_device(device)
            from gr00t.policy.gr00t_policy import Gr00tPolicy

            self.policy = Gr00tPolicy(
                embodiment_tag=embodiment_tag,
                model_path=str(model_path),
                device=resolved_device,
                strict=True,
            )
        elif format == "openvino":
            project = project_dir(ctx)
            resolved_device = _openvino_device(device)
            self.policy = _load_openvino_policy(
                project,
                model_path,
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
        with seed_torch_rng(seed):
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


@contextlib.contextmanager
def seed_torch_rng(seed: int | None) -> Generator[None, None, None]:
    """Draw ``torch.randn`` noise from a seeded CPU generator for one block.

    Noise is drawn in float32 on the CPU, then cast to the requested device and
    dtype, so native and OpenVINO packages receive identical noise. ``None`` is a
    no-op that never imports ``torch``.

    Yields:
        Control while seeding is active.
    """
    if seed is None:
        yield
        return

    import torch

    native_randn = torch.randn
    generator = torch.Generator(device="cpu").manual_seed(int(seed))

    def randn(*size: Any, **kwargs: Any) -> Any:  # ruff: ignore[any-type]  # Matches torch.randn.
        shape = kwargs.pop("size", None)
        if shape is None:
            shape = size[0] if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)) else size
        noise = native_randn(*tuple(shape), generator=generator, dtype=torch.float32)
        return noise.to(device=kwargs.get("device") or "cpu", dtype=kwargs.get("dtype") or torch.float32)

    with patch.object(torch, "randn", randn):
        yield


def _load_openvino_policy(
    project_dir: Path,
    path: Path,
    embodiment_tag: str,
    device: str,
    *,
    static_shape: bool,
    cache_dir: str | None,
) -> Any:  # ruff: ignore[any-type]
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.eval.run_gr00t_server import _load_policy_config_only  # ruff: ignore[import-private-name]

    deployment = project_dir / "scripts" / "deployment"
    if str(deployment) not in sys.path:
        sys.path.insert(0, str(deployment))
    from ov_n1d7_forward import setup_openvino_models_n1d7_single

    model_dir = _cache_view(path, Path(cache_dir)) if cache_dir else path
    policy = _load_policy_config_only(str(model_dir), EmbodimentTag.resolve(embodiment_tag))
    setup_openvino_models_n1d7_single(policy, ov_model_path=str(model_dir), device=device, static_shape=static_shape)
    return policy


def _cache_view(model_dir: Path, view: Path) -> Path:
    """Expose *model_dir* through a symlink in a writable cache directory.

    The Suite loader writes OpenVINO's compiled-model cache to
    ``<model_dir>/../.ov_cache``. Loading through this view keeps that cache out
    of the Runtime package, which stays unchanged and may be read-only.

    Returns:
        The symlinked model directory inside *view*.

    Raises:
        ValueError: If the target path already exists and is not a symbolic link.
    """
    view.mkdir(parents=True, exist_ok=True)
    resolved = model_dir.resolve()
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:16]
    link = view / f"{resolved.name}-{digest}"
    if link.is_symlink():
        if link.resolve() == resolved:
            return link
        link.unlink()
    elif link.exists():
        msg = f"OpenVINO cache path {link} already exists and is not a symbolic link."
        raise ValueError(msg)
    link.symlink_to(resolved, target_is_directory=True)
    return link


def _torch_device(requested: str) -> str:
    import torch

    if requested in {"auto", ""}:
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def _openvino_device(requested: str) -> str:
    if requested in {"auto", "", "cpu"}:
        return "CPU"
    return requested.upper()
