# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pure Runtime I/O specification, config/override helpers, and Tier-3 descriptor validation.

Never imports ``physicalai.isolate``, ``physicalai.engine``, ``torch``, or ``..envs``.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from physicalai.inference.utils import (
    ModalityIoSpec,
    contained_path,
    extract_images,
    pack_action_chunk,
    split_observation,
)

from physicalai_starvla_policy_plugin.models import (
    BACKBONES,
    DEFAULT_BACKBONE,
    OPENVINO_EXPORT_POLICIES,
    WORLD_MODELS,
    trained_with_state,
)

from . import openvino_pipeline as pipeline

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

BACKEND = "starvla"
ARTIFACT = "policy.starvla"
OPENVINO_BACKEND = "starvla_openvino"
OPENVINO_ARTIFACT = "policy.starvla_ov"
RUN_INFO = "physicalai_run.json"
# StarVLA picks its VLM implementation by a substring of the backbone path (BACKBONES); packages name
# the backbone folder after it and record that name as "backbone" in package.json. Packages without
# the field hold Qwen3-VL.
BACKBONE_DIR = BACKBONES[DEFAULT_BACKBONE]
# StarVLA also reads this marker in the backbone path: it enables the action tokens of StarVLA's
# "-Action" backbones, which QwenFast predicts. Packages keep it in the backbone folder's name.
ACTION_MARKER = "-Action"
# World-model packages keep the diffusers folder (model_index.json and its parts) under these names.
WORLD_MODEL_FOLDERS = {folder: kind for kind, (folder, _pipeline) in WORLD_MODELS.items()}
# QwenFast packages carry their FAST action tokenizer's data files (never its code) in this folder.
FAST_DIR = "FAST"
# Config settings the packager and Runtime decide from: the framework and its environment, the
# backbone (replaced by the package's folder at inference), whether training used state, the action
# chunk length, and QwenFast's tokenizer. An export override may not change them or their parents.
PROTECTED_CONFIG_KEYS = (
    "framework.name",
    "framework.qwenvl.base_vlm",
    "framework.world_model.base_wm",
    "framework.action_model.action_horizon",
    "framework.action_model.future_action_window_size",
    "framework.action_model.past_action_window_size",
    "framework.action_model.fast_tokenizer_path",
    "datasets.vla_data.include_state",
)
_OVERRIDE_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")


@dataclass(frozen=True)
class IoSpec(ModalityIoSpec):
    """Map ordered StarVLA video/state/action keys to Runtime cameras and vector slices.

    State/action slices refer to the Runtime vectors, not normalized model values.
    Empty state explicitly disables proprioception. Actions cover the output vector
    exactly once; their names must match the checkpoint's training DataConfig.
    """

    cameras: dict[str, str]
    state: dict[str, tuple[int, int]]
    action: dict[str, tuple[int, int]]

    def __post_init__(self) -> None:
        """Reject ambiguous or incomplete robot mappings.

        Raises:
            ValueError: If modality prefixes are invalid or action slices are empty/non-contiguous.
        """
        super().__post_init__()
        if not self.cameras or any(not k.startswith("video.") or not v for k, v in self.cameras.items()):
            msg = "Camera mapping must map 'video.*' keys to non-empty Runtime camera names."
            raise ValueError(msg)
        if any(not k.startswith("state.") for k in self.state):
            msg = "State mapping keys must start with 'state.'."
            raise ValueError(msg)
        if not self.action or any(not k.startswith("action.") for k in self.action):
            msg = "Action mapping must map 'action.*' keys to slices."
            raise ValueError(msg)
        cursor = 0
        for start, end in sorted(self.action.values()):
            if start != cursor:
                msg = "Action slices must cover [0, action_dim) contiguously."
                raise ValueError(msg)
            cursor = end

    @classmethod
    def from_dict(cls, data: Any) -> IoSpec:  # ruff: ignore[any-type]  # Untrusted JSON payload.
        """Validate the JSON form of an I/O mapping, which may come from an untrusted package.

        Returns:
            Validated mapping.
        """
        spec = ModalityIoSpec.from_dict(data)
        return cls(cameras=spec.cameras, state=spec.state, action=spec.action)


def config_value(config_yaml: str | Path | None, overrides: Sequence[str], key: str) -> str | None:
    """Return a dotted string setting from a StarVLA YAML file, letting ``KEY=VALUE`` overrides win.

    Returns:
        The value, or ``None`` when neither the overrides nor the file set a non-empty string.
    """
    for token in reversed(overrides):
        name, _, value = token.removeprefix("--").partition("=")
        if name == key and value.strip():
            return value.strip().strip("'\"")
    if config_yaml is None:
        return None
    import yaml  # ruff: ignore[import-outside-top-level]  # Only needed when reading training configs.

    data: object = yaml.safe_load(Path(config_yaml).expanduser().read_text(encoding="utf-8"))
    for part in key.split("."):
        data = data.get(part) if isinstance(data, dict) else None
    return data if isinstance(data, str) and data else None


def framework_from_config(config_yaml: str | Path | None, overrides: Sequence[str] = ()) -> str | None:
    """Return ``framework.name`` from a StarVLA YAML file, letting ``framework.name=...`` overrides win.

    Returns:
        The framework name, or ``None`` when neither the overrides nor the file set one.
    """
    return config_value(config_yaml, overrides, "framework.name")


def checkpoint_uses_state(config_yaml: Path) -> bool:
    """Whether a run's checkpoint was trained with proprioceptive state (``include_state``).

    Returns:
        True when StarVLA's loader packed state into the run's training samples.
    """
    import yaml  # ruff: ignore[import-outside-top-level]  # Only needed when reading training configs.

    data = yaml.safe_load(Path(config_yaml).read_text(encoding="utf-8"))
    datasets = data.get("datasets") if isinstance(data, dict) else None
    vla_data = datasets.get("vla_data") if isinstance(datasets, dict) else None
    return trained_with_state(vla_data if isinstance(vla_data, dict) else {})


def parse_config_overrides(overrides: Sequence[str]) -> list[tuple[str, Any]]:
    """Check ``KEY=VALUE`` config overrides, as StarVLA's ``--config_override`` takes them.

    Keys are dotted paths into the checkpoint's ``config.yaml``; a leading ``--`` is dropped. Values
    are parsed as YAML, as OmegaConf's dotlist does, so ``false`` and ``8`` are a boolean and an int.

    Returns:
        ``(key, value)`` pairs in order.

    Raises:
        TypeError: If the overrides are one string instead of a list.
        ValueError: If an override is not ``KEY=VALUE`` with a dotted key, or touches a protected key.
    """
    import yaml  # ruff: ignore[import-outside-top-level]  # Only needed when overrides are given.

    if isinstance(overrides, str):
        msg = "Config overrides are a list of KEY=VALUE strings, not one string."
        raise TypeError(msg)
    parsed: list[tuple[str, Any]] = []
    for item in overrides:
        key, separator, value = item.removeprefix("--").partition("=") if isinstance(item, str) else ("", "", "")
        if not separator or not _OVERRIDE_KEY.fullmatch(key):
            msg = f"Config override {item!r} is not KEY=VALUE with a dotted key."
            raise ValueError(msg)
        for protected in PROTECTED_CONFIG_KEYS:
            if key == protected or protected.startswith(f"{key}.") or key.startswith(f"{protected}."):
                msg = f"Config override {key!r} would change {protected}, which the package is built from."
                raise ValueError(msg)
        parsed.append((key, yaml.safe_load(value) if value else ""))
    return parsed


def apply_config_overrides(config: dict[str, Any], overrides: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    """Set parsed overrides in a loaded config, creating missing parents.

    Returns:
        The same config, changed in place.

    Raises:
        ValueError: If a key passes through a setting that is not a mapping.
    """
    for key, value in overrides:
        *parents, leaf = key.split(".")
        node: Any = config
        try:
            for part in parents:
                node = node.setdefault(part, {})
            node[leaf] = value
        except (AttributeError, TypeError) as error:
            msg = f"Config override {key!r} passes through a setting that is not a mapping in the checkpoint's config."
            raise ValueError(msg) from error
    return config


def copy_config(source: Path, target: Path, overrides: Sequence[tuple[str, Any]]) -> None:
    """Copy a StarVLA config, with parsed config overrides applied (an exact copy without any)."""
    if not overrides:
        shutil.copy2(source, target)
        return
    import yaml  # ruff: ignore[import-outside-top-level]  # Only needed when overrides are given.

    config = apply_config_overrides(yaml.safe_load(source.read_text(encoding="utf-8")), overrides)
    target.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def load_openvino_descriptor(artifact: Path) -> dict[str, Any]:
    """Validate an OpenVINO package before compiling its graphs.

    Returns:
        Validated package metadata.

    Raises:
        ValueError: If metadata, files, or the robot mapping are invalid.
    """
    artifact = artifact.resolve(strict=True)
    contained_path(artifact, pipeline.DESCRIPTOR, kind="file")
    descriptor = pipeline.load_descriptor(artifact)
    if descriptor.get("policy") not in OPENVINO_EXPORT_POLICIES or "validation" not in descriptor:
        msg = "Unsupported or unvalidated StarVLA OpenVINO package."
        raise ValueError(msg)
    for name in pipeline.MODELS:
        contained_path(artifact, f"{name}.xml", kind="file")
        contained_path(artifact, f"{name}.bin", kind="file")
    contained_path(artifact, pipeline.EMBEDDINGS, kind="file")
    contained_path(artifact, pipeline.TOKENIZER, kind="file")
    io = IoSpec.from_dict(descriptor.get("io"))
    for label, mapping in (("state", io.state), ("action", io.action)):
        widths = dict(descriptor[label]["keys"])
        if set(mapping) != set(widths) or any(end - start != widths[key] for key, (start, end) in mapping.items()):
            msg = f"Package {label} mapping differs from the exported {label} keys."
            raise ValueError(msg)
    image = descriptor.get("image")
    if not isinstance(image, dict) or type(image.get("cameras")) is not int or len(io.cameras) != image["cameras"]:
        msg = "Package camera mapping differs from the exported camera count."
        raise ValueError(msg)
    if "config_overrides" in descriptor:
        overrides = descriptor["config_overrides"]
        if not isinstance(overrides, list) or not overrides or not all(isinstance(item, str) for item in overrides):
            msg = "Package config_overrides must be a non-empty list of KEY=VALUE strings."
            raise ValueError(msg)
        parse_config_overrides(overrides)
    return descriptor


def to_observation(inputs: Mapping[str, Any], io: IoSpec) -> dict[str, Any]:
    """Convert explicit Runtime camera and state mappings into named raw model inputs.

    Returns:
        Named uint8 images, raw float32 states, and task text.

    Raises:
        KeyError: If a required camera, state, or task key is missing.
        ValueError: If float images are outside ``[0, 1]``, images are invalid, or ``task`` is not a string.
    """
    default_camera = next(iter(io.cameras.values())) if len(io.cameras) == 1 else None
    images = extract_images(inputs, default_camera=default_camera)
    for camera in io.cameras.values():
        if camera in images:
            arr = np.asarray(images[camera])
            if not np.isfinite(arr).all() or (
                np.issubdtype(arr.dtype, np.floating) and (float(arr.min()) < 0.0 or float(arr.max()) > 1.0)
            ):
                msg = f"Images for camera {camera!r} must be finite uint8 or float in [0, 1]."
                raise ValueError(msg)
    try:
        return split_observation(inputs, io)
    except KeyError as error:
        if "task" in inputs and "task" in str(error):
            msg = "Observation requires a single task instruction string."
            raise ValueError(msg) from error
        raise
    except ValueError as error:
        if "image" in str(error).lower() and "images" not in str(error).lower():
            msg = f"Invalid images: {error}"
            raise ValueError(msg) from error
        raise


def flatten_actions(actions: Mapping[str, Any], io: IoSpec) -> np.ndarray:
    """Reorder named native action groups into the explicitly mapped Runtime vector.

    Returns:
        Finite float32 action chunk of shape (1, horizon, action_dim).

    Raises:
        ValueError: If returned action keys differ from *io*, or shapes/values are invalid.
    """
    if set(actions) != set(io.action):
        msg = "Worker returned action keys that differ from the package mapping."
        raise ValueError(msg)
    try:
        return pack_action_chunk(actions, io)
    except ValueError as error:
        if "horizons" in str(error):
            raise
        msg = f"Invalid action shape or values: {error}"
        raise ValueError(msg) from error
