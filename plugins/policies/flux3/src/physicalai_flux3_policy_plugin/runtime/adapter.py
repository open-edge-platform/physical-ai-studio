# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Host-side Runtime adapter for isolated FLUX 3 Action packages (``.flux3``)."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, Self

import numpy as np
from physicalai.inference.adapters.base import RuntimeAdapter
from physicalai.inference.adapters.registry import adapter_registry
from physicalai.inference.utils import contained_path, extract_images, extract_task, to_hwc_uint8
from physicalai.isolate import require_environment

from physicalai_flux3_policy_plugin.envs import ENV, WORKER_FILE

from .descriptor import (
    BACKEND,
    DEFAULT_SAMPLER,
    PACKAGE_FORMAT_VERSION,
    POLICY_NAME,
    normalize_cameras,
    validate_frame_hw,
    validate_optional_str,
    validate_sampler,
)

if TYPE_CHECKING:
    from physicalai.isolate import Environment, Worker

_BATCHED_STATE_NDIM = 2


class _PackageConfig(NamedTuple):
    model_dir: Path
    cameras: dict[str, str]
    frame_hw: tuple[int, int]
    sampler: dict[str, str | int | float]
    environment: object
    video_vae_id: str | None
    text_encoder_id: str | None


@adapter_registry.register(BACKEND, extensions=(f".{BACKEND}",))
class Flux3RuntimeAdapter(RuntimeAdapter):
    """Run packaged FLUX 3 Action models inside a persistent isolated worker process.

    Treat ``.flux3`` packages and component path overrides (``video_vae_id`` /
    ``text_encoder_id``) as trusted artifacts (like executable code): upstream
    ``flux_action.models.video_vae.load_video_vae`` may read PyTorch distributed
    checkpoint metadata when given local directory paths.
    """

    def __init__(
        self,
        device: str = "cuda",
        *,
        seed: int | None = None,
        interpreter: str | Path | None = None,
        offline: bool = False,
        hub_offline: bool = True,
        compile: bool = False,  # ruff: ignore[builtin-argument-shadowing]
        sampler: Mapping[str, Any] | None = None,
        video_vae_id: str | None = None,
        text_encoder_id: str | None = None,
        env_override: Environment | None = None,
    ) -> None:
        """Initialize the FLUX 3 Runtime adapter.

        Args:
            device: Target CUDA device string (``"cuda"`` or ``"cuda:N"``).
            seed: Optional deterministic sampling seed forwarded to the worker.
            interpreter: Optional Python interpreter path bypassing ``uv`` provisioning.
            offline: Forward ``offline=True`` to ``uv`` environment provisioning.
            hub_offline: Force ``HF_HUB_OFFLINE=1`` inside the worker during inference.
            compile: Enable ``torch.compile`` inside ``prepare_inference``.
            sampler: Optional sampler setting overrides merged on top of ``package.json``.
            video_vae_id: Optional override for the frozen video VAE weight reference.
            text_encoder_id: Optional override for the frozen text encoder weight reference.
            env_override: Optional :class:`~physicalai.isolate.Environment` override for tests.

        Raises:
            ValueError: If *device* is not a CUDA device or sampler / component IDs are invalid.
        """
        normalized_device = device.strip().lower()
        if normalized_device != "cuda" and not normalized_device.startswith("cuda:"):
            msg = f"FLUX 3 inference requires a CUDA device ('cuda' or 'cuda:N'), got {device!r}."
            raise ValueError(msg)

        super().__init__(device=device)
        self._seed = seed
        self._interpreter = interpreter
        self._offline = offline
        self._hub_offline = hub_offline
        self._compile = compile
        self._sampler = None if sampler is None else validate_sampler(sampler)
        self._video_vae_id = validate_optional_str(video_vae_id, label="video_vae_id")
        self._text_encoder_id = validate_optional_str(text_encoder_id, label="text_encoder_id")
        self._env_override = env_override
        self._worker: Worker | None = None
        self._cameras: dict[str, str] = {}

    def load(self, model_path: Path | str) -> None:
        """Validate a ``.flux3`` artifact, spawn its worker, and load the policy atomically.

        Args:
            model_path: Path to the ``.flux3`` artifact directory.

        Raises:
            FileNotFoundError: If *model_path* does not exist as a directory.
        """
        artifact = Path(model_path).expanduser()
        if not artifact.is_dir():
            msg = f"FLUX 3 artifact directory not found: {artifact}"
            raise FileNotFoundError(msg)

        pkg = _read_package_descriptor(artifact, sampler_override=self._sampler)
        target_env = (
            self._env_override if self._env_override is not None else require_environment(pkg.environment, (ENV,))
        )

        extra_env = _cuda_visible_devices(self.device)
        worker = target_env.worker(
            WORKER_FILE,
            handler="InferenceServer",
            accelerator="cuda",
            interpreter=self._interpreter,
            offline=self._offline,
            extra_env=extra_env or None,
            capture_stderr=True,
            log_label="flux3 inference",
        )
        try:
            load_info = worker.call(
                "load",
                model_dir=str(pkg.model_dir),
                device="cuda",
                sampler=pkg.sampler,
                frame_hw=list(pkg.frame_hw),
                compile=self._compile,
                seed=self._seed,
                offline=self._hub_offline,
                video_vae_id=self._video_vae_id if self._video_vae_id is not None else pkg.video_vae_id,
                text_encoder_id=self._text_encoder_id if self._text_encoder_id is not None else pkg.text_encoder_id,
            )
            _validate_camera_order(load_info, pkg.cameras)
        except Exception:
            worker.close()
            raise

        previous = self._worker
        self._worker = worker
        self._cameras = pkg.cameras
        if previous is not None:
            previous.close()

    def predict(self, inputs: dict[str, Any]) -> dict[str, np.ndarray]:
        """Run one FLUX 3 inference step through the persistent worker.

        Args:
            inputs: Runtime observation dictionary with camera images, ``state``, and ``task``.

        Returns:
            Dictionary with ``"action"`` as a ``float32`` NumPy array.

        Raises:
            RuntimeError: If the model has not been loaded yet.
        """
        if self._worker is None:
            msg = "FLUX 3 model not loaded. Call load() first."
            raise RuntimeError(msg)

        mapped_images = _prepare_images(inputs, self._cameras)
        state_arr = _extract_state(inputs)
        task = extract_task(inputs)
        result = self._worker.call("predict", images=mapped_images, state=state_arr, task=task)
        return {"action": np.asarray(result["action"], dtype=np.float32)}

    def reset(self) -> None:
        """Reset episode state inside the isolated inference worker."""
        if self._worker is not None:
            self._worker.call("reset")

    def close(self) -> None:
        """Stop the isolated inference worker and release adapter state."""
        worker = self._worker
        self._worker = None
        self._cameras = {}
        if worker is not None:
            worker.close()

    def __enter__(self) -> Self:
        """Enter the adapter context manager.

        Returns:
            This adapter instance.
        """
        return self

    def __exit__(self, *args: object) -> None:
        """Close the adapter on context exit."""
        self.close()

    @property
    def input_names(self) -> list[str]:
        """Empty input list so ``InferenceModel`` forwards structured observations unchanged.

        Raises:
            RuntimeError: If the model has not been loaded yet.
        """
        if self._worker is None:
            msg = "FLUX 3 model not loaded. Call load() first."
            raise RuntimeError(msg)
        return []

    @property
    def output_names(self) -> list[str]:
        """Output names after loading.

        Raises:
            RuntimeError: If the model has not been loaded yet.
        """
        if self._worker is None:
            msg = "FLUX 3 model not loaded. Call load() first."
            raise RuntimeError(msg)
        return ["action"]


def _cuda_visible_devices(device: str) -> dict[str, str]:
    """Return a ``CUDA_VISIBLE_DEVICES`` override for indexed ``cuda:N`` devices.

    Returns:
        Environment override dictionary (empty for unindexed devices).

    Raises:
        ValueError: If *device* is a malformed ``cuda:`` string or out of range.
    """
    normalized = device.strip().lower()
    if not normalized.startswith("cuda:"):
        return {}
    index = normalized.removeprefix("cuda:")
    if not index.isdigit():
        msg = f"Invalid CUDA device {device!r}; expected 'cuda' or 'cuda:N'."
        raise ValueError(msg)
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return {"CUDA_VISIBLE_DEVICES": index}
    visible = [entry.strip() for entry in mask.split(",") if entry.strip()]
    if int(index) >= len(visible):
        msg = f"{device} is outside CUDA_VISIBLE_DEVICES={mask!r}, which exposes {len(visible)} device(s)."
        raise ValueError(msg)
    return {"CUDA_VISIBLE_DEVICES": visible[int(index)]}


def _read_package_descriptor(
    artifact: Path,
    *,
    sampler_override: dict[str, str | int | float] | None,
) -> _PackageConfig:
    package_file = contained_path(artifact, "package.json", kind="file")
    try:
        desc = json.loads(package_file.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        msg = f"FLUX 3 package.json is not valid JSON: {exc}"
        raise ValueError(msg) from exc
    if not isinstance(desc, dict):
        msg = "FLUX 3 package.json must contain a JSON object."
        raise TypeError(msg)
    if desc.get("format_version") != PACKAGE_FORMAT_VERSION:
        version = desc.get("format_version")
        msg = f"Unsupported FLUX 3 package format_version {version!r}; expected {PACKAGE_FORMAT_VERSION}."
        raise ValueError(msg)
    if desc.get("policy") != POLICY_NAME:
        policy = desc.get("policy")
        msg = f"Unsupported FLUX 3 package policy {policy!r}; expected {POLICY_NAME!r}."
        raise ValueError(msg)

    model_dir = contained_path(artifact, desc.get("model_dir", ""), kind="dir")
    cameras = normalize_cameras(desc.get("cameras"))
    frame_hw = validate_frame_hw(desc.get("frame_hw"))
    desc_vae_id = validate_optional_str(desc.get("video_vae_id"), label="package.json 'video_vae_id'")
    desc_text_id = validate_optional_str(desc.get("text_encoder_id"), label="package.json 'text_encoder_id'")

    merged: dict[str, str | int | float] = dict(DEFAULT_SAMPLER)
    desc_sampler = desc.get("sampler")
    if desc_sampler is not None:
        merged.update(validate_sampler(desc_sampler))
    if sampler_override is not None:
        merged.update(sampler_override)
    return _PackageConfig(
        model_dir=model_dir,
        cameras=cameras,
        frame_hw=frame_hw,
        sampler=merged,
        environment=desc.get("environment"),
        video_vae_id=desc_vae_id,
        text_encoder_id=desc_text_id,
    )


def _validate_camera_order(load_info: object, cameras: Mapping[str, str]) -> None:
    if not isinstance(load_info, Mapping):
        msg = f"FLUX 3 worker load() returned invalid metadata: {load_info!r}."
        raise TypeError(msg)
    camera_order = load_info.get("camera_order")
    if not isinstance(camera_order, list) or not all(isinstance(key, str) for key in camera_order):
        msg = f"FLUX 3 worker load() returned invalid camera_order: {camera_order!r}."
        raise ValueError(msg)
    if set(camera_order) != set(cameras):
        msg = (
            f"FLUX 3 package cameras {sorted(cameras)} do not match loaded policy camera_order {sorted(camera_order)}."
        )
        raise ValueError(msg)


def _prepare_images(inputs: Mapping[str, Any], cameras: Mapping[str, str]) -> dict[str, np.ndarray]:
    only_camera = next(iter(cameras.values())) if len(cameras) == 1 else None
    raw_images = extract_images(inputs, default_camera=only_camera)
    if not raw_images and only_camera is not None and inputs.get("image") is not None:
        raw_images[only_camera] = inputs["image"]

    mapped: dict[str, np.ndarray] = {}
    for stream_key, obs_cam_name in cameras.items():
        if obs_cam_name in raw_images:
            frame = raw_images[obs_cam_name]
        elif len(cameras) == 1 and len(raw_images) == 1:
            frame = next(iter(raw_images.values()))
        else:
            msg = (
                f"Missing required camera {obs_cam_name!r} for stream {stream_key!r}; "
                f"available cameras: {sorted(raw_images)}."
            )
            raise KeyError(msg)
        mapped[stream_key] = to_hwc_uint8(frame)
    return mapped


def _extract_state(inputs: Mapping[str, Any]) -> np.ndarray:
    raw = inputs.get("state")
    if raw is None:
        raw = inputs.get("observation.state")
    if raw is None:
        msg = "Expected 'state' (or 'observation.state') in inputs."
        raise KeyError(msg)
    state = np.asarray(raw, dtype=np.float32)
    if state.ndim == _BATCHED_STATE_NDIM and state.shape[0] == 1:
        state = state[0]
    if state.ndim != 1 or state.size == 0 or not np.isfinite(state).all():
        msg = f"Expected a non-empty finite 1D state vector, got shape {state.shape}."
        raise ValueError(msg)
    return np.ascontiguousarray(state, dtype=np.float32)
