# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Structural and security validation for LeRobot policy types and processor pipelines.

Stdlib-only so both Studio (``engine/``) and Runtime (``runtime/``) can enforce the same
safety checks without importing heavy dependencies: valid policy identifiers, ``lerobot.*``
processor namespaces for checkpoints, and plain ``.safetensors`` state files without
symlinks or path traversal.
"""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

REMOTE_CODE_POLICIES = frozenset({"fineart_vla", "gaussian_actor", "groot", "pi0_fast", "wall_x"})
PROCESSOR_CONFIGS = ("policy_preprocessor.json", "policy_postprocessor.json")

# LeRobot 0.7 processor steps that invoke Hugging Face loaders with trust_remote_code=True
# (and without pinned revisions); block them in checkpoint processor configs until upstream
# requires explicit authorization and immutable revision pinning.
_REMOTE_CODE_PROCESSOR_STEPS = frozenset({
    "action_tokenizer_processor",
    "groot_n1_7_vlm_encode_v1",
    "robometer_encoder",
    "topreward_encoder",
    "wall_x_tokenizer",
})
_REMOTE_CODE_PROCESSOR_CLASSES = frozenset({
    "lerobot.policies.groot.processor_groot.GrootN17VLMEncodeStep",
    "lerobot.policies.wall_x.processor_wall_x.WallXTokenizerStep",
    "lerobot.processor.tokenizer_processor.ActionTokenizerProcessorStep",
})
_DISALLOWED_CLASS_PREFIXES = ("lerobot.rewards.",)

_POLICY_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_REGISTRY_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")
_LEROBOT_CLASS_RE = re.compile(r"^lerobot(?:\.[A-Za-z_][A-Za-z0-9_]*)+$")
_STATE_FILE_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.safetensors")


def require_supported_policy(policy_type: object) -> str:
    """Validate *policy_type* syntax for training, native packaging, and inference.

    Returns:
        The validated policy type.

    Raises:
        ValueError: If the policy type is missing or not a valid identifier.
    """
    if not isinstance(policy_type, str) or not policy_type.strip():
        msg = "Cannot determine the LeRobot policy type; set `policy.type`."
        raise ValueError(msg)
    normalized = policy_type.strip()
    if _POLICY_NAME_RE.fullmatch(normalized) is None:
        msg = f"LeRobot policy type must match [a-zA-Z0-9_-]{{1,64}}, got {policy_type!r}."
        raise ValueError(msg)
    if normalized in REMOTE_CODE_POLICIES:
        logger.warning(
            "LeRobot policy %r may execute unpinned remote code.",
            normalized,
        )
    return normalized


def validate_export_processor_configs(
    model_dir: Path,
    *,
    allowed_symlink_root: Path | None = None,
) -> None:
    """Validate any processor pipeline JSONs present in a checkpoint before export-time loading.

    Args:
        model_dir: Resolved local checkpoint or pinned Hub snapshot directory.
        allowed_symlink_root: Optional cache root (e.g., Hugging Face Hub cache containing
            ``blobs/``) that symlinks inside a Hub snapshot are permitted to resolve within.
    """
    _validate_processor_configs(
        model_dir.resolve(strict=True),
        require_present=False,
        allowed_symlink_root=allowed_symlink_root,
    )


def validate_processor_configs(model_dir: Path) -> None:
    """Check a checkpoint's saved processor pipelines before LeRobot loads them.

    LeRobot instantiates registered steps or ``class`` paths named in these files, and
    loads each step's ``state_file`` from the model directory. Allow registered LeRobot
    steps (excluding unpinned remote-code steps), classes strictly under the ``lerobot.*``
    namespace, and plain ``.safetensors`` state files inside *model_dir*.
    """
    _validate_processor_configs(model_dir, require_present=True, allowed_symlink_root=None)


def _validate_processor_configs(
    model_dir: Path,
    *,
    require_present: bool,
    allowed_symlink_root: Path | None,
) -> None:
    for name in PROCESSOR_CONFIGS:
        path = model_dir / name
        if not path.exists() and not path.is_symlink():
            if require_present:
                msg = f"LeRobot checkpoint is missing {name}: {model_dir}"
                raise FileNotFoundError(msg)
            continue
        _check_file_link(path, label=name, allowed_symlink_root=allowed_symlink_root)
        if not path.is_file():
            msg = f"LeRobot checkpoint is missing {name}: {model_dir}"
            raise FileNotFoundError(msg)
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            msg = f"LeRobot {name} is not valid JSON."
            raise ValueError(msg) from error
        steps = config.get("steps") if isinstance(config, dict) else None
        if not isinstance(steps, list):
            msg = f"LeRobot {name} must contain a list of steps."
            raise ValueError(msg)  # ruff: ignore[type-check-without-type-error]
        for index, step in enumerate(steps):
            _validate_step(
                model_dir,
                name,
                index,
                step,
                allowed_symlink_root=allowed_symlink_root,
            )


def _check_file_link(path: Path, *, label: str, allowed_symlink_root: Path | None) -> None:
    if not path.is_symlink():
        return
    if allowed_symlink_root is None:
        msg = f"LeRobot {label} cannot be a symbolic link: {path}"
        raise ValueError(msg)
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(allowed_symlink_root.resolve(strict=True)):
        msg = f"LeRobot {label} symbolic link escapes cache root: {path}"
        raise ValueError(msg)


def _validate_step(
    model_dir: Path,
    name: str,
    index: int,
    step: object,
    *,
    allowed_symlink_root: Path | None,
) -> None:
    if not isinstance(step, dict):
        msg = f"LeRobot {name} step {index} must be an object."
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error]
    registry_name = step.get("registry_name")
    class_path = step.get("class")
    if registry_name is not None:
        if not isinstance(registry_name, str) or class_path is not None:
            msg = f"LeRobot {name} step {index} must name a registered step or a class, not both."
            raise ValueError(msg)
        if _REGISTRY_NAME_RE.fullmatch(registry_name) is None:
            msg = f"LeRobot {name} step {index} uses an invalid processor step name: {registry_name!r}."
            raise ValueError(msg)
        if registry_name in _REMOTE_CODE_PROCESSOR_STEPS:
            msg = f"LeRobot {name} step {index} uses disallowed remote-code processor step: {registry_name!r}."
            raise ValueError(msg)
    elif (
        not isinstance(class_path, str)
        or _LEROBOT_CLASS_RE.fullmatch(class_path) is None
        or class_path in _REMOTE_CODE_PROCESSOR_CLASSES
        or class_path.startswith(_DISALLOWED_CLASS_PREFIXES)
    ):
        msg = f"LeRobot {name} step {index} names a disallowed processor class: {class_path!r}."
        raise ValueError(msg)
    step_config = step.get("config")
    if isinstance(step_config, dict) and step_config.get("trust_remote_code"):
        msg = f"LeRobot {name} step {index} cannot enable trust_remote_code in checkpoint processor config."
        raise ValueError(msg)
    state_file = step.get("state_file")
    if state_file is None:
        return
    if not isinstance(state_file, str) or ".." in state_file or _STATE_FILE_RE.fullmatch(state_file) is None:
        msg = f"LeRobot {name} step {index} has an invalid state file: {state_file!r}."
        raise ValueError(msg)
    state_path = model_dir / state_file
    _check_file_link(
        state_path,
        label=f"{name} step {index} state file",
        allowed_symlink_root=allowed_symlink_root,
    )
    if not state_path.is_file():
        msg = f"LeRobot {name} step {index} state file is missing: {state_file}"
        raise FileNotFoundError(msg)
