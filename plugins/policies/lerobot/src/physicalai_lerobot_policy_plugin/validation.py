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
_HUB_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_PEFT_REVISION_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def is_valid_policy_name(policy_type: object) -> bool:
    """Return whether *policy_type* is a syntactically valid LeRobot policy identifier."""
    return isinstance(policy_type, str) and _POLICY_NAME_RE.fullmatch(policy_type.strip()) is not None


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


def validate_peft_adapter_config(
    model_dir: Path,
    *,
    allowed_symlink_root: Path | None = None,
) -> dict[str, object]:
    """Validate a PEFT adapter checkpoint directory before packaging or loading.

    Rejects symlinks, path traversal, invalid JSON, missing ``adapter_model.safetensors``,
    unsafe ``base_model_name_or_path`` references, and remote-code or arbitrary-import gadgets
    inside ``adapter_config.json``.

    Args:
        model_dir: Resolved LeRobot model directory containing ``adapter_config.json``.
        allowed_symlink_root: Optional cache root that symlinks inside a Hub snapshot are
            permitted to resolve within.

    Returns:
        Parsed ``adapter_config.json`` dictionary.

    Raises:
        FileNotFoundError: If ``adapter_config.json`` or ``adapter_model.safetensors`` is missing.
        ValueError: If any file is a symlink, escapes *model_dir*, contains invalid JSON,
            enables remote code, or specifies an unsafe ``base_model_name_or_path``.
    """
    resolved_dir = model_dir.resolve(strict=True)
    config_path = model_dir / "adapter_config.json"
    _check_file_link(config_path, label="adapter_config.json", allowed_symlink_root=allowed_symlink_root)
    if not config_path.is_file():
        msg = f"LeRobot PEFT checkpoint is missing adapter_config.json: {model_dir}"
        raise FileNotFoundError(msg)
    if allowed_symlink_root is None and not config_path.resolve(strict=True).is_relative_to(resolved_dir):
        msg = f"LeRobot adapter_config.json escapes checkpoint directory: {config_path}"
        raise ValueError(msg)

    try:
        adapter_config = json.loads(config_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        msg = "LeRobot adapter_config.json is not valid JSON."
        raise ValueError(msg) from error
    if not isinstance(adapter_config, dict):
        msg = "LeRobot adapter_config.json must contain a JSON object."
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error]

    weights_path = model_dir / "adapter_model.safetensors"
    _check_file_link(weights_path, label="adapter_model.safetensors", allowed_symlink_root=allowed_symlink_root)
    if not weights_path.is_file():
        msg = f"LeRobot PEFT checkpoint is missing adapter_model.safetensors: {model_dir}"
        raise FileNotFoundError(msg)
    if allowed_symlink_root is None and not weights_path.resolve(strict=True).is_relative_to(resolved_dir):
        msg = f"LeRobot adapter_model.safetensors escapes checkpoint directory: {weights_path}"
        raise ValueError(msg)

    if adapter_config.get("trust_remote_code"):
        msg = "LeRobot adapter_config.json cannot enable trust_remote_code."
        raise ValueError(msg)

    _validate_peft_imports(adapter_config)
    _validate_peft_revision(adapter_config.get("revision"))
    _validate_peft_base_model(adapter_config.get("base_model_name_or_path"))
    return adapter_config


def _validate_peft_imports(adapter_config: dict[str, object]) -> None:
    auto_mapping = adapter_config.get("auto_mapping")
    if auto_mapping is not None:
        if not isinstance(auto_mapping, dict):
            msg = "LeRobot adapter_config.json field 'auto_mapping' must be an object or null."
            raise ValueError(msg)
        parent_library = auto_mapping.get("parent_library")
        if parent_library is not None and (
            not isinstance(parent_library, str) or _LEROBOT_CLASS_RE.fullmatch(parent_library) is None
        ):
            msg = f"LeRobot adapter_config.json names a disallowed auto_mapping library: {parent_library!r}."
            raise ValueError(msg)
        base_class = auto_mapping.get("base_model_class")
        if base_class is not None and (not isinstance(base_class, str) or _IDENTIFIER_RE.fullmatch(base_class) is None):
            msg = f"LeRobot adapter_config.json names an invalid base_model_class: {base_class!r}."
            raise ValueError(msg)

    megatron_core = adapter_config.get("megatron_core")
    if megatron_core is not None and megatron_core != "megatron.core":
        msg = f"LeRobot adapter_config.json names a disallowed megatron_core module: {megatron_core!r}."
        raise ValueError(msg)


def _validate_peft_revision(revision: object) -> None:
    if revision is None:
        return
    if not isinstance(revision, str) or ".." in revision or _PEFT_REVISION_RE.fullmatch(revision) is None:
        msg = f"LeRobot adapter_config.json contains an invalid revision: {revision!r}."
        raise ValueError(msg)


def _validate_peft_base_model(base_model: object) -> None:
    if not isinstance(base_model, str) or not base_model or base_model.strip() != base_model:
        msg = "LeRobot adapter_config.json must specify a non-empty 'base_model_name_or_path'."
        raise ValueError(msg)
    if "\x00" in base_model or "\\" in base_model or "://" in base_model:
        msg = f"LeRobot adapter_config.json has an unsafe base_model_name_or_path: {base_model!r}."
        raise ValueError(msg)
    if ".." in Path(base_model).parts:
        msg = f"LeRobot adapter_config.json base_model_name_or_path cannot contain '..': {base_model!r}."
        raise ValueError(msg)

    base_path = Path(base_model).expanduser()
    if _HUB_REPO_RE.fullmatch(base_model) is not None and ".." not in base_model:
        if base_path.exists() and not base_path.is_dir():
            msg = f"LeRobot PEFT base_model_name_or_path is not a directory: {base_model!r}."
            raise ValueError(msg)
        if not base_path.exists() and not base_path.is_symlink():
            return

    if base_path.is_symlink():
        msg = f"LeRobot PEFT base_model_name_or_path cannot be a symbolic link: {base_model!r}."
        raise ValueError(msg)
    if not base_path.is_dir():
        msg = (
            "LeRobot PEFT base_model_name_or_path must be a valid Hugging Face repo id or existing "
            f"local directory, got {base_model!r}."
        )
        raise ValueError(msg)
    resolved_base = base_path.resolve(strict=True)
    blobs_pair = _hf_snapshot_blobs_dir(base_path)
    try:
        for entry in base_path.iterdir():
            _check_base_model_file(entry, resolved_base, blobs_pair, base_model)
    except OSError as error:
        msg = f"LeRobot PEFT base model directory cannot be scanned: {base_model!r}."
        raise ValueError(msg) from error


def _check_base_model_file(entry: Path, resolved_base: Path, blobs_pair: tuple[Path, Path] | None, base: str) -> None:
    msg = f"LeRobot PEFT base model {entry.name} cannot escape base directory: {base!r}."
    if entry.is_symlink():
        if not _is_direct_hf_blob(entry, blobs_pair):
            raise ValueError(msg)
    else:
        try:
            if not entry.resolve(strict=True).is_relative_to(resolved_base):
                raise ValueError(msg)
        except (OSError, RuntimeError) as error:
            raise ValueError(msg) from error


def _hf_snapshot_blobs_dir(base_path: Path) -> tuple[Path, Path] | None:
    abs_base = base_path.absolute()
    snaps, repo = abs_base.parent, abs_base.parent.parent
    blobs = repo / "blobs"
    if (
        snaps.name != "snapshots"
        or repo.name.removeprefix("models--") in {"", repo.name}
        or ".." in repo.name
        or any(p.is_symlink() or not p.is_dir() for p in (repo, snaps, abs_base, blobs))
    ):
        return None
    try:
        return blobs.resolve(strict=True), blobs
    except (OSError, RuntimeError):
        return None


def _is_direct_hf_blob(link: Path, blobs_pair: tuple[Path, Path] | None) -> bool:
    if blobs_pair is None:
        return False
    blobs_dir, abs_blobs = blobs_pair
    try:
        raw = link.readlink()
        is_direct = raw.name not in {"", ".", ".."} and (
            (".." not in raw.parts and raw.parent in {blobs_dir, abs_blobs})
            if raw.is_absolute()
            else raw.parts == ("..", "..", "blobs", raw.name)
        )
        target = blobs_dir / raw.name
        return is_direct and not target.is_symlink() and target.is_file() and link.resolve(strict=True) == target
    except (OSError, RuntimeError):
        return False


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
