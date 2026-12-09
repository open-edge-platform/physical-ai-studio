# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Runtime-only StarVLA adapter backed by an isolated ``physicalai.isolate`` worker."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Self

from physicalai.inference.adapters.base import RuntimeAdapter
from physicalai.inference.adapters.registry import adapter_registry
from physicalai.inference.utils import contained_path

from physicalai_starvla_policy_plugin import envs
from physicalai_starvla_policy_plugin.models import (
    BACKBONES,
    DEFAULT_BACKBONE,
    FAST_TOKENIZER_FILES,
    PACKAGE_CHECKPOINT,
)

from .descriptor import (
    ACTION_MARKER,
    BACKBONE_DIR,
    BACKEND,
    FAST_DIR,
    WORLD_MODEL_FOLDERS,
    IoSpec,
    flatten_actions,
    parse_config_overrides,
    to_observation,
)

if TYPE_CHECKING:
    import os
    from importlib.resources.abc import Traversable  # nosemgrep  # Python 3.10+ only.
    from types import TracebackType

    import numpy as np
    from physicalai.isolate import Worker

_OFFLINE_ENV: dict[str, str] = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def package_environment(descriptor: dict[str, Any]) -> envs.PolicyEnvironment:
    """Return the worker environment a validated package runs in: its framework on its backbone type.

    Returns:
        The environment declaration.
    """
    folder = str(descriptor.get("backbone", BACKBONE_DIR)).removesuffix(ACTION_MARKER)
    kind = WORLD_MODEL_FOLDERS.get(folder) or next(
        (model_type for model_type, name in BACKBONES.items() if name == folder),
        DEFAULT_BACKBONE,
    )
    return envs.for_policy(descriptor["policy"], kind)


def load_descriptor(artifact: Path) -> dict[str, Any]:
    """Read and validate a native package before starting its isolated model worker.

    Returns:
        Validated package metadata.

    Raises:
        ValueError: If metadata, paths, or environment pins are invalid.
    """
    descriptor = json.loads(contained_path(artifact, "package.json", kind="file").read_text())
    if (
        not isinstance(descriptor, dict)
        or type(descriptor.get("format_version")) is not int
        or descriptor["format_version"] != 1
        or descriptor.get("policy") not in envs.POLICY_ENVIRONMENTS
    ):
        msg = "Unsupported StarVLA package descriptor."
        raise ValueError(msg)
    backbone = descriptor.get("backbone", BACKBONE_DIR)
    vlm_folders = {name + suffix for name in BACKBONES.values() for suffix in ("", ACTION_MARKER)}
    if backbone not in vlm_folders | set(WORLD_MODEL_FOLDERS):
        msg = "Unsupported StarVLA package backbone."
        raise ValueError(msg)
    if descriptor.get("environment") != package_environment(descriptor).provenance():
        msg = "StarVLA environment pins differ; install the plugin version that exported this package."
        raise ValueError(msg)
    if not isinstance(descriptor.get("unnorm_key"), str) or not descriptor["unnorm_key"]:
        msg = "An explicit normalization key is required."
        raise ValueError(msg)
    IoSpec.from_dict(descriptor.get("io"))
    if descriptor.get("checkpoint") != PACKAGE_CHECKPOINT:
        msg = f"Package checkpoint must be {PACKAGE_CHECKPOINT!r}."
        raise ValueError(msg)
    checkpoint = contained_path(artifact, PACKAGE_CHECKPOINT, kind="file")
    if checkpoint != artifact.resolve(strict=True) / PACKAGE_CHECKPOINT:
        msg = f"Package checkpoint must resolve directly to {PACKAGE_CHECKPOINT!r}."
        raise ValueError(msg)
    contained_path(artifact, "model/config.yaml", kind="file")
    contained_path(artifact, "model/dataset_statistics.json", kind="file")
    if "config_overrides" in descriptor:
        overrides = descriptor["config_overrides"]
        if not isinstance(overrides, list) or not overrides or not all(isinstance(item, str) for item in overrides):
            msg = "Package config_overrides must be a non-empty list of KEY=VALUE strings."
            raise ValueError(msg)
        parse_config_overrides(overrides)
    # A world model is a diffusers folder: model_index.json names its parts.
    contained_path(
        artifact,
        f"{backbone}/{'model_index.json' if backbone in WORLD_MODEL_FOLDERS else 'config.json'}",
        kind="file",
    )
    if descriptor["policy"] == "QwenFast":
        if descriptor.get("fast_tokenizer") != FAST_DIR:
            msg = "QwenFast packages carry their FAST tokenizer."
            raise ValueError(msg)
        for name in FAST_TOKENIZER_FILES:
            contained_path(artifact, f"{FAST_DIR}/{name}", kind="file")
    return descriptor


@adapter_registry.register(BACKEND, extensions=(".starvla",))
class StarVLARuntimeAdapter(RuntimeAdapter):
    """Run packaged StarVLA checkpoints in their framework's isolated CUDA environment."""

    entrypoint: ClassVar[str | os.PathLike[str] | Traversable] = envs.WORKER_DIR
    handler: ClassVar[str | None] = "starvla_infer_worker:InferenceHandler"

    def __init__(
        self,
        device: str = "auto",
        *,
        interpreter: str | Path | None = None,
        seed: int | None = None,
        offline: bool = False,
        **kwargs: Any,  # ruff: ignore[any-type]  # Runtime forwards backend-specific options.
    ) -> None:
        """Configure the worker; an explicit interpreter bypasses lock provisioning."""
        super().__init__(device=device, **kwargs)
        self._interpreter = interpreter
        self._seed = seed
        self._offline = offline
        self._calls = 0
        self._worker: Worker | None = None
        self._io: IoSpec | None = None

    def default_device(self) -> str:  # ruff: ignore[no-self-use]
        """Use CUDA, as required by the upstream inference implementation.

        Returns:
            CUDA device name.
        """
        return "cuda"

    def load(self, model_path: Path | str) -> None:
        """Validate the package, start an isolated worker, and load the checkpoint atomically."""
        resolved = Path(model_path).expanduser().resolve(strict=True)
        descriptor = load_descriptor(resolved)
        io = IoSpec.from_dict(descriptor["io"])
        spec = package_environment(descriptor)
        raw_device = (self.device or "auto").strip().lower()
        prefix, _, index = raw_device.partition(":")
        if prefix == "gpu":
            accelerator = "auto"
            worker_device = f"cuda:{index}" if index else "cuda"
        else:
            accelerator = prefix
            worker_device = raw_device
        worker = spec.env.worker(
            self.entrypoint,
            handler=self.handler,
            accelerator=accelerator,
            interpreter=self._interpreter,
            extra_env=_OFFLINE_ENV,
            offline=self._offline,
        )
        try:
            info = worker.call(
                "load",
                artifact=str(resolved),
                descriptor=descriptor,
                device=worker_device,
            )
        except BaseException:
            worker.close(force=True)
            raise
        previous = self._worker
        self._worker = worker
        self._io = io
        self.model = info
        self._calls = 0
        if previous is not None:
            previous.close()

    def predict(self, inputs: dict[str, Any]) -> dict[str, np.ndarray]:
        """Run one isolated prediction and return unnormalized actions shaped ``(1, horizon, action_dim)``.

        Returns:
            Dictionary with ``"action"`` array.

        Raises:
            RuntimeError: If the model has not been loaded or its worker is closed.
        """
        if self._worker is None or self._worker.closed or self._io is None:
            msg = "Load a StarVLA package before predicting."
            raise RuntimeError(msg)
        kwargs = to_observation(inputs, self._io)
        if self._seed is not None:
            kwargs["seed"] = self._seed + self._calls
        result = self._worker.call("predict", **kwargs)
        action = flatten_actions(result["actions"], self._io)
        self._calls += 1
        return {"action": action}

    def reset(self) -> None:
        """Reset episode state on the worker and restart the deterministic seed counter."""
        self._calls = 0
        if self._worker is not None and not self._worker.closed:
            self._worker.call("reset")

    def close(self) -> None:
        """Stop the isolated worker and release adapter state."""
        worker = self._worker
        self._worker = None
        self._io = None
        self.model = None
        if worker is not None:
            worker.close()

    def __enter__(self) -> Self:
        """Return this adapter for ``with``-block cleanup."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the isolated worker when leaving a ``with`` block."""
        del exc_type, exc_value, traceback
        self.close()

    @property
    def input_names(self) -> list[str]:
        """Pass Runtime's structured observation through unchanged."""
        return []

    @property
    def output_names(self) -> list[str]:
        """Expose the Runtime action chunk."""
        return ["action"]


__all__ = ["StarVLARuntimeAdapter", "flatten_actions", "load_descriptor", "package_environment", "to_observation"]
