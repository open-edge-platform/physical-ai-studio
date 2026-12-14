# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Package native LeRobot checkpoints in the Physical AI Runtime format."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from physicalai.engine import copy_files, staged_package

from physicalai_lerobot_policy_plugin.validation import (
    require_supported_policy,
    validate_peft_adapter_config,
    validate_processor_configs,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from physicalai.engine import Run

logger = logging.getLogger(__name__)
_ACTION_CHUNK_TRIMMER = "physicalai.inference.postprocessors.ActionChunkTrimmer"


def package_lerobot_checkpoint(
    source: Run | str | Path,
    output_dir: Path,
    *,
    use_ema: bool | None = None,
) -> Path:
    """Copy a native LeRobot model directory into a Runtime package.

    The native checkpoint remains under ``<policy>.lerobot/pretrained_model``.
    Runtime locates the ``.lerobot`` directory through its adapter suffix
    lookup; the manifest also declares that artifact for backend detection.

    Args:
        source: Native ``pretrained_model`` / ``pretrained_model_ema`` directory, a
            containing checkpoint directory, a run output directory, or a LeRobot Engine ``Run``.
        output_dir: New directory where the package will be created.
        use_ema: Whether to select EMA weights (``pretrained_model_ema``) when resolving
            from a run/checkpoint step directory or ``Run``. ``None`` prefers EMA when
            configured and valid. Explicit model directory paths are always respected verbatim.

    Returns:
        The completed Runtime package directory.
    """
    native_dir = native_model_directory(source, use_ema=use_ema)
    policy_name = require_supported_policy(policy_name_from_dir(native_dir))
    # Runtime loads these processors; fail here rather than when the package is loaded.
    validate_processor_configs(native_dir)
    adapter_config = native_dir / "adapter_config.json"
    if adapter_config.exists() or adapter_config.is_symlink():
        validate_peft_adapter_config(native_dir)
    with staged_package(output_dir, sources=(native_dir,)) as package_root:
        artifact_name = f"{policy_name}.lerobot"
        copy_files(native_dir, package_root / artifact_name / "pretrained_model")
        _write_native_manifest(package_root, policy_name, artifact_name)
    return Path(output_dir).expanduser().resolve()


def package_lerobot_bundle(
    bundle_dir: Path,
    output_dir: Path,
    *,
    policy_name: str,
    export_backend: str,
    environment: Mapping[str, Any] | None = None,
    n_action_steps: int | None = None,
) -> Path:
    """Wrap an unmodified ``lerobot-export`` bundle folder in a Physical AI Runtime package.

    The original LeRobot bundle folder is placed verbatim under
    ``<policy>.lerobot-bundle/`` so the same artifact runs under both
    ``InferenceModel(package)`` and upstream ``lerobot-rollout --bundle.path=...``.

    Args:
        bundle_dir: Verified bundle folder produced by ``lerobot-export``.
        output_dir: New directory where the Runtime package will be created.
        policy_name: Validated LeRobot policy type.
        export_backend: Export backend name (``"openvino"`` or ``"executorch_openvino"``).
        environment: Optional ``isolate.environment_record(...)`` for Tier 2 provenance checks.
        n_action_steps: Optional ``ActionChunkTrimmer`` postprocessor limit.

    Returns:
        The completed Runtime package directory.

    Raises:
        FileNotFoundError: If *bundle_dir* does not contain ``export.json``.
        ValueError: If *n_action_steps* is invalid.
    """
    validated_policy = require_supported_policy(policy_name)
    resolved_bundle = Path(bundle_dir).expanduser().resolve(strict=True)
    if not resolved_bundle.is_dir() or not (resolved_bundle / "export.json").is_file():
        msg = f"LeRobot bundle is missing export.json: {resolved_bundle}"
        raise FileNotFoundError(msg)
    if n_action_steps is not None and (
        not isinstance(n_action_steps, int) or isinstance(n_action_steps, bool) or n_action_steps < 1
    ):
        msg = f"n_action_steps must be a positive integer, got {n_action_steps!r}."
        raise ValueError(msg)

    export_manifest = _read_json_object(resolved_bundle / "export.json")
    package_metadata: dict[str, object] = {
        "source_framework": "lerobot",
        "export_backend": export_backend,
        "bundle_runtime": export_manifest.get("runtime"),
        "policy": validated_policy,
        "tolerance": export_manifest.get("tolerance"),
    }
    if n_action_steps is not None:
        package_metadata["n_action_steps"] = n_action_steps
    if environment is not None:
        package_metadata["environment"] = dict(environment)

    with staged_package(output_dir, sources=(resolved_bundle,)) as package_root:
        artifact_name = f"{validated_policy}.lerobot-bundle"
        copy_files(resolved_bundle, package_root / artifact_name)
        _write_bundle_manifest(
            package_root,
            validated_policy,
            artifact_name,
            n_action_steps=n_action_steps,
            extra=package_metadata,
        )
    return Path(output_dir).expanduser().resolve()


def native_model_directory(source: Run | str | Path, *, use_ema: bool | None = None) -> Path:
    """Resolve a Run, checkpoint, or run directory to its native model folder.

    Precedence:
    1. Explicit model directory paths (``.../pretrained_model``, ``.../pretrained_model_ema``,
       or any directory directly containing ``config.json``) are always returned verbatim.
    2. Run directories, checkpoint step directories, and ``Run`` objects resolve according to
       *use_ema*:
       - ``True``: require ``pretrained_model_ema/config.json``.
       - ``False``: require ``pretrained_model/config.json``.
       - ``None`` (default): select ``pretrained_model_ema`` when it contains a valid
         ``config.json`` and ``train_config.json`` does not explicitly disable EMA
         (``"ema": null``); otherwise select ``pretrained_model``.

    Args:
        source: LeRobot Run, checkpoint folder, or model directory.
        use_ema: Optional EMA selection override for run/step directories and ``Run`` inputs.

    Returns:
        Resolved ``pretrained_model`` or ``pretrained_model_ema`` directory.

    Raises:
        TypeError: If *use_ema* is not a bool/None or a Run lacks a path-like checkpoint.
        ValueError: If a candidate model folder escapes the source directory.
    """
    if use_ema is not None and not isinstance(use_ema, bool):
        msg = f"use_ema must be a bool or None, got {type(use_ema).__name__}."
        raise TypeError(msg)

    if not isinstance(source, (str, Path)):
        return _resolve_run_model_directory(source, use_ema=use_ema)

    source_path = Path(source).expanduser()
    if source_path.is_file():
        if source_path.name not in {"config.json", "train_config.json"}:
            msg = f"Expected a LeRobot model directory, got file {source_path.name!r}."
            raise ValueError(msg)
        source_path = source_path.parent

    root = source_path.resolve(strict=True)
    if not root.is_dir():
        msg = f"LeRobot checkpoint is not a directory: {root}"
        raise ValueError(msg)

    if (root / "config.json").is_file():
        if (use_ema is True and root.name == "pretrained_model") or (
            use_ema is False and root.name == "pretrained_model_ema"
        ):
            logger.warning(
                "Ignoring use_ema=%s for explicit LeRobot model directory %s.",
                use_ema,
                root.name,
            )
        return root

    step_dir = _resolve_step_directory(root)
    return _select_model_in_step_dir(step_dir, root=root, use_ema=use_ema)


def _resolve_run_model_directory(source: Run, *, use_ema: bool | None) -> Path:
    if getattr(source, "framework", None) != "lerobot":
        msg = "The source Run must belong to the 'lerobot' framework."
        raise ValueError(msg)
    checkpoint = getattr(source, "checkpoint", None)
    if not isinstance(checkpoint, (str, Path)):
        msg = "The LeRobot Run has no native checkpoint to export."
        raise TypeError(msg)
    checkpoint_path = Path(checkpoint).expanduser()
    if checkpoint_path.name in {"pretrained_model", "pretrained_model_ema"}:
        step_dir = checkpoint_path.parent.resolve(strict=True)
        if use_ema is None and checkpoint_path.name == "pretrained_model_ema":
            resolved = checkpoint_path.resolve(strict=True)
            if not resolved.is_relative_to(step_dir):
                msg = "The native LeRobot model directory escapes the supplied checkpoint directory."
                raise ValueError(msg)
            if (resolved / "config.json").is_file():
                return resolved
        return _select_model_in_step_dir(step_dir, root=step_dir, use_ema=use_ema)
    return native_model_directory(checkpoint_path, use_ema=use_ema)


def _resolve_step_directory(root: Path) -> Path:
    if (root / "pretrained_model" / "config.json").is_file() or (
        root / "pretrained_model_ema" / "config.json"
    ).is_file():
        return root
    last_step = root / "checkpoints" / "last"
    if last_step.is_dir():
        resolved_step = last_step.resolve(strict=True)
        if not resolved_step.is_relative_to(root):
            msg = "The native LeRobot model directory escapes the supplied checkpoint directory."
            raise ValueError(msg)
        return resolved_step
    msg = f"No native LeRobot config.json found under {root}."
    raise FileNotFoundError(msg)


def _select_model_in_step_dir(step_dir: Path, *, root: Path, use_ema: bool | None) -> Path:
    ema_candidate = step_dir / "pretrained_model_ema"
    live_candidate = step_dir / "pretrained_model"

    if use_ema is True:
        if not (ema_candidate / "config.json").is_file():
            msg = f"No EMA LeRobot config.json found under {root}."
            raise FileNotFoundError(msg)
        return _require_contained_dir(ema_candidate, root=root)

    if use_ema is False:
        if not (live_candidate / "config.json").is_file():
            msg = f"No native LeRobot config.json found under {root}."
            raise FileNotFoundError(msg)
        return _require_contained_dir(live_candidate, root=root)

    if (ema_candidate / "config.json").is_file():
        resolved_ema = _require_contained_dir(ema_candidate, root=root)
        if _ema_enabled_for_step(resolved_ema, live_candidate, root=root):
            return resolved_ema

    if (live_candidate / "config.json").is_file():
        return _require_contained_dir(live_candidate, root=root)

    msg = f"No native LeRobot config.json found under {root}."
    raise FileNotFoundError(msg)


def _require_contained_dir(candidate: Path, *, root: Path) -> Path:
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root):
        msg = "The native LeRobot model directory escapes the supplied checkpoint directory."
        raise ValueError(msg)
    return resolved


def _ema_enabled_for_step(resolved_ema: Path, live_candidate: Path, *, root: Path) -> bool:
    train_configs: list[Path] = []
    if (resolved_ema / "train_config.json").is_file():
        train_configs.append(resolved_ema / "train_config.json")
    if (live_candidate / "train_config.json").is_file():
        resolved_live = _require_contained_dir(live_candidate, root=root)
        train_configs.append(resolved_live / "train_config.json")
    for train_config_path in train_configs:
        train_config = _read_json_object(train_config_path)
        if "ema" in train_config:
            return train_config["ema"] is not None
    return True


def policy_name_from_dir(native_dir: Path) -> str:
    """Read and validate LeRobot's native policy type from its JSON config.

    Args:
        native_dir: Resolved LeRobot model directory.

    Returns:
        Safe policy type used for the Runtime artifact directory.

    Raises:
        ValueError: If the saved config contains an invalid policy type.
    """
    train_config_path = native_dir / "train_config.json"
    if train_config_path.is_file():
        train_config = _read_json_object(train_config_path)
        if "policy" in train_config:
            policy = train_config["policy"]
            if policy is not None and not isinstance(policy, dict):
                msg = "LeRobot train_config.json field 'policy' must be an object or null."
                raise ValueError(msg)
            if isinstance(policy, dict) and "type" in policy:
                return require_supported_policy(policy["type"])

    model_config = _read_json_object(native_dir / "config.json")
    if "type" not in model_config:
        msg = "LeRobot config.json is missing its 'type' field."
        raise ValueError(msg)
    return require_supported_policy(model_config["type"])


def _read_json_object(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        msg = f"Expected a JSON object in {path.name}."
        raise TypeError(msg)
    return value


def _write_native_manifest(package_root: Path, policy_name: str, artifact_name: str) -> None:
    """Write Runtime's manifest schema for a native ``.lerobot`` checkpoint package."""
    from physicalai.inference.manifest import (  # ruff: ignore[import-outside-top-level]
        Manifest,
        MetadataSpec,
        ModelSpec,
        PolicySource,
        PolicySpec,
    )

    manifest = Manifest(
        policy=PolicySpec(name=policy_name, source=PolicySource()),
        model=ModelSpec(artifacts={"lerobot": artifact_name}),
        metadata=MetadataSpec(created_by="physicalai-lerobot-policy-plugin"),
    )
    manifest.save(package_root / "manifest.json")


def _write_bundle_manifest(
    package_root: Path,
    policy_name: str,
    artifact_name: str,
    *,
    n_action_steps: int | None,
    extra: dict[str, object],
) -> None:
    """Write Runtime's manifest schema for an exported ``.lerobot-bundle`` package."""
    from physicalai.inference.manifest import (  # ruff: ignore[import-outside-top-level]
        ComponentSpec,
        Manifest,
        MetadataSpec,
        ModelSpec,
        PolicySource,
        PolicySpec,
    )

    postprocessors = (
        [ComponentSpec(class_path=_ACTION_CHUNK_TRIMMER, init_args={"n_action_steps": n_action_steps})]
        if n_action_steps is not None
        else []
    )
    manifest = Manifest(
        policy=PolicySpec(name=policy_name, source=PolicySource()),
        model=ModelSpec(
            artifacts={"lerobot_bundle": artifact_name},
            postprocessors=postprocessors,
        ),
        metadata=MetadataSpec(created_by="physicalai-lerobot-policy-plugin"),
        lerobot_bundle=extra,
    )
    manifest.save(package_root / "manifest.json")
