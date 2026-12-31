# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Runtime adapter for GR00T packages, backed by an isolated worker process.

GR00T cannot be imported in the Runtime process because its pinned
dependencies conflict with Runtime's. The adapter converts Runtime
observations into GR00T modality arrays, sends them over
``physicalai.isolate``'s pickle-free ``PAI1`` channel to a worker in the
package's pinned environment, and flattens the returned action chunk.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Self

from physicalai import isolate
from physicalai.inference.adapters.base import RuntimeAdapter
from physicalai.inference.adapters.registry import adapter_registry
from physicalai.inference.utils import pack_action_chunk, split_observation

from physicalai_gr00t_policy_plugin import envs

from .descriptor import ARTIFACT_SUFFIX, BACKEND, FORMAT_OPENVINO, IoSpec, load_descriptor

if TYPE_CHECKING:
    from importlib.resources.abc import Traversable  # nosemgrep  # Python 3.10+ only.
    from types import TracebackType

    import numpy as np

logger = logging.getLogger(__name__)

_CACHE_ENV = "PHYSICALAI_GR00T_CACHE"


@adapter_registry.register(BACKEND, extensions=(ARTIFACT_SUFFIX,))
class Gr00tRuntimeAdapter(RuntimeAdapter):
    """Run native or OpenVINO GR00T packages through a pinned worker process."""

    entrypoint: ClassVar[str | os.PathLike[str] | Traversable] = envs.WORKER_DIR
    handler: ClassVar[str] = "gr00t_infer_worker:InferenceServer"

    def __init__(
        self,
        device: str = "auto",
        *,
        interpreter: str | Path | None = None,
        project: str | Path | None = None,
        seed: int | None = None,
        static_shape: bool = False,
        cache_dir: str | Path | None = None,
        offline: bool = False,
        **kwargs: Any,  # ruff: ignore[any-type]  # Runtime forwards backend-specific options.
    ) -> None:
        """Configure the adapter.

        Args:
            device: A PyTorch device for native packages or an OpenVINO device for
                OpenVINO packages. ``auto`` picks a GPU if there is one, else the CPU.
            interpreter: User-managed worker interpreter instead of a managed environment.
            project: Isaac-GR00T checkout used by *interpreter*.
            seed: Draw flow-matching noise from a seeded CPU generator. Calls use
                ``seed + n`` for the n-th prediction since the last reset, so two
                adapters with the same seed see identical noise.
            static_shape: Compile OpenVINO models with static input shapes. Predictions
                are faster, but the first one compiles the model and takes seconds.
            cache_dir: Writable directory for OpenVINO's compiled-model cache.
                Defaults to a per-package directory in the GR00T cache; the
                package itself is never written.
            offline: Forward ``offline=True`` to ``Environment.prepare()``.
            **kwargs: Additional Runtime options.
        """
        super().__init__(device, **kwargs)
        self._interpreter: str | Path | None = interpreter
        self._project: str | Path | None = project
        self._seed: int | None = seed
        self._static_shape = static_shape
        self._cache_dir = cache_dir
        self._offline = offline
        self._worker: isolate.Worker | None = None
        self.model_path: Path | None = None
        self.descriptor: dict[str, Any] | None = None
        self.io: IoSpec | None = None
        self._calls: int = 0

    def __enter__(self) -> Self:
        """Enter context manager returning this adapter.

        Returns:
            This adapter instance.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the active worker when exiting a context manager."""
        del exc_type, exc_value, traceback
        self.close()

    def load(self, model_path: Path | str) -> None:
        """Validate the package, start its pinned worker, load the policy, and swap atomically.

        Raises:
            ValueError: If the package descriptor or modalities are invalid, its environment
                does not match the installed plugin, or an external interpreter is missing
                its GR00T checkout.
        """
        resolved = Path(model_path).expanduser().resolve(strict=True)
        descriptor = load_descriptor(resolved)
        if descriptor.get("backbone_override"):
            logger.warning(
                "GR00T package uses development backbone source %r instead of the upstream default.",
                descriptor.get("backbone_source"),
            )
        io = IoSpec.from_dict(descriptor["io"])
        env = envs.match_package_environment(descriptor["environment"])
        if self._interpreter is not None and self._project is None and not os.environ.get(envs.PROJECT_ENV):
            msg = f"Pass project= or set {envs.PROJECT_ENV} to the Isaac-GR00T checkout used by {self._interpreter}."
            raise ValueError(msg)
        if self._interpreter is not None:
            logger.warning(
                "Using external interpreter %s; skipping uv.lock verification for environment %r.",
                self._interpreter,
                env.name or "default",
            )

        extra_env = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"} if self._offline else None
        worker = env.worker(
            self.entrypoint,
            handler=self.handler,
            accelerator="auto",
            interpreter=self._interpreter,
            project=self._project,
            offline=self._offline,
            extra_env=extra_env,
            capture_stderr=True,
            log_label=type(self).__name__,
        )
        try:
            load_info = self._invoke_worker(
                worker,
                "load",
                format=descriptor["format"],
                path=str(resolved / descriptor["model_dir"]),
                embodiment_tag=descriptor["embodiment_tag"],
                device=self.device,
                static_shape=self._static_shape,
                cache_dir=(str(self._openvino_cache(resolved)) if descriptor["format"] == FORMAT_OPENVINO else None),
            )
            io = _check_modalities(io, load_info)
        except BaseException:
            worker.close()
            raise

        previous = self._worker
        self._worker = worker
        self.model_path = resolved
        self.model = load_info
        self.descriptor = descriptor
        self.io = io
        self._calls = 0
        if previous is not None and previous is not worker:
            previous.close()

        logger.info(
            "Loaded %s GR00T package on %s in %.1fs.",
            descriptor["format"],
            load_info.get("device"),
            load_info.get("load_seconds", 0.0),
        )

    def predict(self, inputs: dict[str, Any]) -> dict[str, np.ndarray]:
        """Run one action-chunk prediction in the active isolated worker.

        Returns:
            Dictionary containing the packed ``action`` chunk.

        Raises:
            RuntimeError: If no worker is loaded or the worker fails.
            TypeError: If the worker did not return a mapping with ``"actions"``.
        """
        if self._worker is None or self._worker.closed or self.io is None:
            msg = f"{type(self).__name__} is not loaded. Call load() first."
            raise RuntimeError(msg)
        kwargs = split_observation(inputs, self.io)
        if self._seed is not None:
            kwargs["seed"] = self._seed + self._calls
        result = self._invoke_worker(self._worker, "predict", **kwargs)
        if not isinstance(result, Mapping) or "actions" not in result:
            msg = f"GR00T worker predict() must return a mapping with 'actions', got {type(result).__name__}."
            raise TypeError(msg)
        action = pack_action_chunk(result["actions"], self.io)
        self._calls += 1
        return {"action": action}

    def reset(self) -> None:
        """Reset the deterministic seed counter and forward ``reset`` to the active worker."""
        self._calls = 0
        if self._worker is not None and not self._worker.closed:
            self._invoke_worker(self._worker, "reset")

    def close(self) -> None:
        """Close the active worker if running (idempotent)."""
        worker = self._worker
        self._worker = None
        self.model = None
        self.model_path = None
        self.descriptor = None
        self.io = None
        self._calls = 0
        if worker is not None:
            worker.close()

    def default_device(self) -> str:  # ruff: ignore[no-self-use]  # RuntimeAdapter override.
        """Return ``"auto"`` so device selection happens inside the isolated worker."""
        return "auto"

    @property
    def input_names(self) -> list[str]:
        """Empty list so ``InferenceModel`` passes full observations through."""
        return []

    @property
    def output_names(self) -> list[str]:
        """Default output tensor names."""
        return ["action"]

    @property
    def model_info(self) -> dict[str, Any] | None:
        """Worker metadata returned by ``InferenceServer.load()``."""
        return self.model

    def _openvino_cache(self, artifact: Path) -> Path:
        if self._cache_dir is not None:
            return Path(self._cache_dir).expanduser().resolve()
        key = hashlib.sha256(str(artifact).encode("utf-8")).hexdigest()[:16]
        configured = os.environ.get(_CACHE_ENV)
        cache_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser()
        root = Path(configured).expanduser() if configured else cache_home / "physicalai" / "gr00t"
        return root / "openvino-cache" / key

    def _invoke_worker(self, worker: isolate.Worker, method: str, /, **kwargs: Any) -> Any:  # ruff: ignore[any-type]
        try:
            return worker.call(method, **kwargs)
        except isolate.WorkerError as exc:
            msg = f"{type(self).__name__} worker failed in {method}(): {exc.error}: {exc.detail}"
            raise RuntimeError(msg) from exc


def _check_modalities(io: IoSpec, info: Mapping[str, Any]) -> IoSpec:
    video_keys = list(info.get("video_keys", []))
    if set(io.cameras) != set(video_keys):
        if len(io.cameras) != len(video_keys) or len(set(video_keys)) != len(video_keys):
            msg = f"Package video keys {sorted(io.cameras)} do not match the model's {sorted(video_keys)}."
            raise ValueError(msg)
        remapped = dict(zip(video_keys, io.cameras.values(), strict=True))
        logger.warning(
            "Package video keys %s do not match the model's %s; mapping by position: %s.",
            list(io.cameras),
            video_keys,
            remapped,
        )
        io = dataclasses.replace(io, cameras=remapped)
    for label, expected, actual in (
        ("state", set(io.state), set(info.get("state_keys", []))),
        ("action", set(io.action), set(info.get("action_keys", []))),
    ):
        if expected != actual:
            msg = f"Package {label} keys {sorted(expected)} do not match the model's {sorted(actual)}."
            raise ValueError(msg)
    for horizon in ("video_horizon", "state_horizon"):
        if info.get(horizon) != 1:
            msg = f"GR00T models with {horizon} {info.get(horizon)} need observation history, which is not supported."
            raise ValueError(msg)
    return io


__all__ = ["Gr00tRuntimeAdapter"]
