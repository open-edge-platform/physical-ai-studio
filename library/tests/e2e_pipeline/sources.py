# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed, single-pass checkpoint source materialization."""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import stat
from pathlib import Path
from typing import NoReturn

from .config import HubSourceConfig, LocalSourceConfig, SourceConfig, TrainSourceConfig
from .report import redact_diagnostic

# ruff: noqa: TRY003, EM101  # Source validation errors cross a fail-closed report boundary.

_HUB_ALLOW_PATTERNS = ("*.safetensors", "*.json", "*.txt", "*.md")
_MAX_CONFIG_BYTES = 4 * 1024 * 1024
_SAFE_SOURCE_NAME_RE = re.compile(r"[a-zA-Z0-9._-]{1,64}\Z")


def _reject_json_constant(value: str) -> NoReturn:
    msg = f"Invalid JSON numeric constant {value}."
    raise ValueError(msg)


def _clear_target(target: Path, root: Path) -> None:
    """Remove old materialization without following a target symlink.

    Raises:
        ValueError: If the target escapes the workspace or is a symlink.
    """
    resolved_root = root.resolve(strict=True)
    resolved_target = target.resolve() if target.exists() else target.absolute()
    if not resolved_target.is_relative_to(resolved_root):
        msg = "Materialized source path escapes the workspace."
        raise ValueError(msg)
    if target.is_symlink():
        msg = "Materialized source target must not be a symbolic link."
        raise ValueError(msg)
    if target.is_dir():
        shutil.rmtree(target)
    elif target.exists():
        if not target.is_file():
            msg = "Existing materialized source target is not a regular file or directory."
            raise ValueError(msg)
        target.unlink()


def _validate_local_tree(root: Path) -> None:
    """Reject symlinks and special files before copying a local checkpoint.

    Raises:
        ValueError: If the tree contains a symlink or special file.
    """
    for current, directories, filenames in os.walk(root, followlinks=False):
        current_path = Path(current)
        for name in (*directories, *filenames):
            child = current_path / name
            if child.is_symlink():
                msg = "Local checkpoint source contains symbolic links."
                raise ValueError(msg)
            mode = child.lstat().st_mode
            if name in directories and not stat.S_ISDIR(mode):
                msg = "Local checkpoint source contains a non-directory tree entry."
                raise ValueError(msg)
            if name in filenames and not stat.S_ISREG(mode):
                msg = "Local checkpoint source contains a non-regular file."
                raise ValueError(msg)


def _safe_config_overrides(directory: Path, overrides: dict[str, object]) -> None:
    """Apply declared JSON overrides to a regular config file in a staged directory.

    Raises:
        FileNotFoundError: If config overrides need a missing config file.
        TypeError: If config.json does not contain an object.
        ValueError: If the config file contains invalid JSON values.
    """
    if not overrides:
        return
    config_path = directory / "config.json"
    if config_path.is_symlink() or not config_path.is_file():
        msg = "Checkpoint config_overrides require a regular config.json file."
        raise FileNotFoundError(msg)
    if config_path.stat().st_size > _MAX_CONFIG_BYTES:
        msg = "Checkpoint config.json exceeds the 4 MiB read limit."
        raise ValueError(msg)
    raw = json.loads(config_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    if not isinstance(raw, dict):
        msg = "Checkpoint config.json must contain a JSON object."
        raise TypeError(msg)
    raw.update(overrides)
    config_path.write_text(json.dumps(raw, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _resolve_local(
    config: LocalSourceConfig,
    *,
    base_dir: Path,
    work_root: Path,
    target: Path,
) -> tuple[Path, str]:
    raw = Path(config.path).expanduser()
    candidate = raw if raw.is_absolute() else base_dir / raw
    if candidate.is_symlink():
        msg = "Local checkpoint source root must not be a symbolic link."
        raise ValueError(msg)
    resolved = candidate.resolve(strict=True)
    if not raw.is_absolute() and not resolved.is_relative_to(base_dir.resolve(strict=True)):
        msg = "Relative local checkpoint source escapes the suite directory."
        raise ValueError(msg)
    mode = resolved.stat().st_mode
    if not stat.S_ISREG(mode) and not stat.S_ISDIR(mode):
        msg = "Local checkpoint source must be a regular file or directory."
        raise FileNotFoundError(msg)
    _clear_target(target, work_root)
    target.parent.mkdir(parents=True, exist_ok=True)
    if stat.S_ISREG(mode):
        if config.config_overrides:
            msg = "config_overrides can be applied only to a local checkpoint directory."
            raise ValueError(msg)
        target.mkdir(parents=True, exist_ok=True)
        file_target = target / resolved.name
        shutil.copy2(resolved, file_target, follow_symlinks=False)
        if file_target.is_symlink() or not file_target.is_file():
            msg = "Local checkpoint file did not materialize as a regular file."
            raise ValueError(msg)
        return file_target.resolve(strict=True), "local"
    _validate_local_tree(resolved)
    shutil.copytree(resolved, target, symlinks=False)
    _safe_config_overrides(target, config.config_overrides)
    return target.resolve(strict=True), "local"


def _validate_hub_snapshot(snapshot: Path) -> list[tuple[Path, Path]]:
    """Select allowlisted files and validate their cache targets.

    Returns:
        Relative destination names paired with resolved regular source files.

    Raises:
        ValueError: If the snapshot has unsafe directories/files or no allowlisted files.
    """
    if snapshot.is_symlink() or not snapshot.is_dir():
        msg = "Pinned Hub snapshot must be a regular directory."
        raise ValueError(msg)
    # Hub cache snapshots link files to the shared hub blob store.
    repository_root = snapshot.parent.parent if snapshot.parent.name == "snapshots" else None
    allowed_blob_roots = [snapshot.resolve(strict=True)]
    if repository_root is not None:
        allowed_blob_roots.extend((repository_root / "blobs", repository_root.parent / "blobs"))
    allowed_blob_roots = [root.resolve(strict=True) for root in allowed_blob_roots if root.exists()]
    selected: list[tuple[Path, Path]] = []
    for current, directories, filenames in os.walk(snapshot, followlinks=False):
        current_path = Path(current)
        if any((current_path / name).is_symlink() for name in directories):
            raise ValueError("Pinned Hub snapshot contains a symbolic-link directory.")
        for name in filenames:
            if not any(fnmatch.fnmatchcase(name, pattern) for pattern in _HUB_ALLOW_PATTERNS):
                continue
            child = current_path / name
            resolved = child.resolve(strict=True)
            if child.is_symlink() and not any(resolved.is_relative_to(root) for root in allowed_blob_roots):
                raise ValueError("Allowlisted Hub file links outside the Hub blob stores are not permitted.")
            if not resolved.is_file():
                raise ValueError("Allowlisted Hub files must resolve to regular files.")
            selected.append((child.relative_to(snapshot), resolved))
    if not selected:
        raise ValueError("Pinned Hub snapshot contains no allowlisted files.")
    return selected


def _resolve_hub(
    config: HubSourceConfig,
    *,
    work_root: Path,
    target: Path,
) -> tuple[Path, str]:
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    try:
        downloaded = snapshot_download(
            repo_id=config.repo_id,
            repo_type="model",
            revision=config.revision,
            allow_patterns=list(_HUB_ALLOW_PATTERNS),
        )
        snapshot = Path(downloaded).expanduser()
        selected = _validate_hub_snapshot(snapshot)
        _clear_target(target, work_root)
        target.mkdir(parents=True, exist_ok=True)
        for relative, source_path in selected:
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_path, destination)
        _safe_config_overrides(target, config.config_overrides)
    except Exception as error:  # Any Hub/materialization failure is a hard source failure.
        detail = redact_diagnostic(str(error))
        msg = f"Pinned Hub model {config.repo_id}@{config.revision} unavailable: {type(error).__name__}: {detail}"
        raise RuntimeError(msg) from error
    return target.resolve(strict=True), f"{config.repo_id}@{config.revision}"


def _resolve_lerobot_train(
    source_name: str,
    config: TrainSourceConfig,
    *,
    work_root: Path,
) -> tuple[Path, str]:
    from physicalai.engine import Engine, TrainingEngine  # noqa: PLC0415

    engine_cls = Engine.get("lerobot")
    if not issubclass(engine_cls, TrainingEngine):
        msg = "The LeRobot engine does not provide deterministic training."
        raise TypeError(msg)
    train_root = work_root / "train"
    if train_root.is_symlink():
        raise ValueError("Training workspace must not be a symbolic link.")
    train_root.mkdir(parents=True, exist_ok=True)
    run_dir = train_root / source_name
    _clear_target(run_dir, work_root)
    dataset: dict[str, object] = {
        "repo_id": config.dataset_repo_id,
        "revision": config.dataset_revision,
        "eval_split": 0.0,
    }
    if config.episodes is not None:
        dataset["episodes"] = list(config.episodes)
    settings: dict[str, object] = dict(config.extra_settings)
    settings.update(
        {
            "policy": {**config.policy_settings, "type": config.policy, "push_to_hub": False},
            "dataset": dataset,
            "steps": config.steps,
            "batch_size": config.batch_size,
            "seed": config.seed,
            "num_workers": 0,
            "persistent_workers": False,
            "env_eval_freq": 0,
            "eval_steps": 0,
            "log_freq": config.steps,
            "save_checkpoint": True,
            "save_freq": config.steps,
        },
    )
    # Re-apply source pins after optional settings so they cannot float the dataset revision.
    settings["dataset"] = dataset
    settings["policy"] = {**config.policy_settings, "type": config.policy, "push_to_hub": False}
    resolved_device = config.device.strip()
    run = engine_cls.run(settings, output_dir=run_dir, device=resolved_device)
    checkpoint = getattr(run, "checkpoint", None)
    if checkpoint is None:
        msg = f"Training source {source_name!r} did not return a checkpoint."
        raise RuntimeError(msg)
    path = Path(checkpoint).expanduser()
    if path.is_symlink() or not path.exists() or (not path.is_file() and not path.is_dir()):
        msg = f"Training source {source_name!r} returned an invalid checkpoint path."
        raise RuntimeError(msg)
    return path.resolve(strict=True), f"train:{config.dataset_repo_id}@{config.dataset_revision}"


_TRAIN_RESOLVERS = {"lerobot": _resolve_lerobot_train}


def _resolve_train(
    source_name: str,
    config: TrainSourceConfig,
    *,
    work_root: Path,
) -> tuple[Path, str]:
    resolver = _TRAIN_RESOLVERS.get(config.engine)
    if resolver is None:
        supported = ", ".join(sorted(_TRAIN_RESOLVERS))
        msg = f"No training source resolver for engine {config.engine!r}; supported engines: {supported}."
        raise ValueError(msg)
    return resolver(source_name, config, work_root=work_root)


def resolve_source(
    source_name: str,
    config: SourceConfig,
    *,
    work_root: str | Path,
    base_dir: str | Path,
) -> tuple[Path, str]:
    """Resolve one suite source exactly once.

    Returns:
        Materialized checkpoint path and a non-sensitive revision label.

    Raises:
        ValueError: If the source name or path is unsafe, or its engine is unsupported.
    """
    if _SAFE_SOURCE_NAME_RE.fullmatch(source_name) is None:
        msg = "Source name must match [a-zA-Z0-9._-]{1,64}."
        raise ValueError(msg)
    workspace = Path(work_root).expanduser().resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    base = Path(base_dir).expanduser().resolve(strict=True)
    sources_root = workspace / "sources"
    if sources_root.is_symlink():
        raise ValueError("Source workspace must not be a symbolic link.")
    sources_root.mkdir(parents=True, exist_ok=True)
    target = sources_root / source_name
    if not target.absolute().is_relative_to(sources_root.resolve(strict=True)):
        msg = "Source target escapes the workspace."
        raise ValueError(msg)
    if isinstance(config, LocalSourceConfig):
        return _resolve_local(config, base_dir=base, work_root=workspace, target=target)
    if isinstance(config, HubSourceConfig):
        return _resolve_hub(config, work_root=workspace, target=target)
    return _resolve_train(source_name, config, work_root=workspace)


__all__ = ["resolve_source"]
