# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Package native LeRobot checkpoints in the Physical AI Runtime format."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

from physicalai.engine import copy_files, staged_package
from physicalai_lerobot_policy_plugin.validation import require_supported_policy, validate_processor_configs

if TYPE_CHECKING:
    from physicalai.engine import Run


def package_lerobot_checkpoint(source: Run | str | Path, output_dir: Path) -> Path:
    """Copy a native LeRobot model directory into a Runtime package.

    The native checkpoint remains under ``<policy>.lerobot/pretrained_model``.
    Runtime locates the ``.lerobot`` directory through its adapter suffix
    lookup; the manifest also declares that artifact for backend detection.

    Args:
        source: Native ``pretrained_model`` directory, a containing checkpoint
            directory, a run output directory, or a LeRobot Engine ``Run``.
        output_dir: New directory where the package will be created.

    Returns:
        The completed Runtime package directory.
    """
    native_dir = native_model_directory(source)
    policy_name = require_supported_policy(policy_name_from_dir(native_dir))
    # Runtime loads these processors; fail here rather than when the package is loaded.
    validate_processor_configs(native_dir)
    with staged_package(output_dir, sources=(native_dir,)) as package_root:
        artifact_name = f"{policy_name}.lerobot"
        copy_files(native_dir, package_root / artifact_name / "pretrained_model")
        _write_native_manifest(package_root, policy_name, artifact_name)
    return Path(output_dir).expanduser().resolve()


def native_model_directory(source: Run | str | Path) -> Path:
    """Resolve a Run, checkpoint, or run directory to its native model folder.

    Args:
        source: LeRobot Run, checkpoint folder, or model directory.

    Returns:
        Resolved ``pretrained_model`` directory.

    Raises:
        FileNotFoundError: If no native model config is present.
        TypeError: If a Run does not contain a path-like checkpoint.
        ValueError: If a candidate model folder escapes the source directory.
    """
    if isinstance(source, (str, Path)):
        source_path = Path(source).expanduser()
    else:
        if getattr(source, "framework", None) != "lerobot":
            msg = "The source Run must belong to the 'lerobot' framework."
            raise ValueError(msg)
        checkpoint = getattr(source, "checkpoint", None)
        if not isinstance(checkpoint, (str, Path)):
            msg = "The LeRobot Run has no native checkpoint to export."
            raise TypeError(msg)
        source_path = Path(checkpoint).expanduser()

    if source_path.is_file():
        if source_path.name not in {"config.json", "train_config.json"}:
            msg = f"Expected a LeRobot model directory, got file {source_path.name!r}."
            raise ValueError(msg)
        source_path = source_path.parent

    root = source_path.resolve(strict=True)
    if not root.is_dir():
        msg = f"LeRobot checkpoint is not a directory: {root}"
        raise ValueError(msg)

    candidates = (
        root,
        root / "pretrained_model",
        root / "checkpoints" / "last" / "pretrained_model",
    )
    native_dir = next((candidate for candidate in candidates if (candidate / "config.json").is_file()), None)
    if native_dir is None:
        msg = f"No native LeRobot config.json found under {root}."
        raise FileNotFoundError(msg)

    resolved_native_dir = native_dir.resolve(strict=True)
    if not resolved_native_dir.is_relative_to(root):
        msg = "The native LeRobot model directory escapes the supplied checkpoint directory."
        raise ValueError(msg)
    return resolved_native_dir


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
