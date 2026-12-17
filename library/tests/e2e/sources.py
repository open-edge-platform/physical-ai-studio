# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed checkpoint source materialization (local, pinned Hub, or train)."""

from __future__ import annotations

import fnmatch
import json
import os
import shutil
import stat
from pathlib import Path

from .config import HubSourceConfig, LocalSourceConfig, SourceConfig, TrainSourceConfig, require_safe_id
from .metrics import redact

_HUB_ALLOW_PATTERNS = ("*.safetensors", "*.json", "*.txt", "*.md")
_MAX_CONFIG_BYTES = 4 * 1024 * 1024


def _clear_target(target: Path, root: Path) -> None:
    resolved_root = root.resolve(strict=True)
    if target.is_symlink():
        raise ValueError("Materialized source target must not be a symbolic link.")
    target_abs = target.resolve() if target.exists() else target.absolute()
    if not target_abs.is_relative_to(resolved_root) or target_abs == resolved_root:
        raise ValueError("Materialized source target escapes the workspace.")
    if target.is_dir():
        shutil.rmtree(target)
    elif target.exists():
        target.unlink()


def _apply_overrides(directory: Path, overrides: dict[str, object]) -> None:
    if not overrides:
        return
    cfg = directory / "config.json"
    if cfg.is_symlink() or not cfg.is_file():
        raise FileNotFoundError("config_overrides requires a regular config.json file.")
    if cfg.stat().st_size > _MAX_CONFIG_BYTES:
        raise ValueError("config.json exceeds the 4 MiB read limit.")

    def _reject(tok: str) -> None:
        raise ValueError(f"Non-finite JSON constant {tok!r}.")

    raw = json.loads(cfg.read_text(encoding="utf-8"), parse_constant=_reject)
    if not isinstance(raw, dict):
        raise TypeError("config.json must contain a JSON object.")
    raw.update(overrides)
    cfg.write_text(json.dumps(raw, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _resolve_local(config: LocalSourceConfig, *, base_dir: Path, work_root: Path, target: Path) -> tuple[Path, str]:
    raw = Path(config.path).expanduser()
    candidate = raw if raw.is_absolute() else base_dir / raw
    if candidate.is_symlink():
        raise ValueError("Local checkpoint source root must not be a symbolic link.")
    if not raw.is_absolute() and not candidate.resolve().is_relative_to(base_dir.resolve(strict=True)):
        raise ValueError("Relative local checkpoint source escapes the suite directory.")
    resolved = candidate.resolve(strict=True)
    target_abs = target.parent.resolve() / target.name
    if resolved == target_abs or target_abs.is_relative_to(resolved) or resolved.is_relative_to(target_abs):
        raise ValueError("Local checkpoint source overlaps with its staging target.")
    mode = resolved.stat().st_mode
    if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
        raise FileNotFoundError("Local checkpoint source must be a regular file or directory.")
    _clear_target(target, work_root)
    if stat.S_ISREG(mode):
        if config.config_overrides:
            raise ValueError("config_overrides applies only to a local checkpoint directory.")
        target.mkdir(parents=True, exist_ok=True)
        dest = target / resolved.name
        shutil.copy2(resolved, dest, follow_symlinks=False)
        return dest.resolve(strict=True), "local"
    for current, dirs, files in os.walk(resolved, followlinks=False):
        here = Path(current)
        for name in (*dirs, *files):
            child = here / name
            if child.is_symlink():
                raise ValueError("Local checkpoint source contains symbolic links.")
            st = child.lstat().st_mode
            if (name in dirs and not stat.S_ISDIR(st)) or (name in files and not stat.S_ISREG(st)):
                raise ValueError("Local checkpoint source contains a special file.")
    shutil.copytree(resolved, target, symlinks=False)
    _apply_overrides(target, config.config_overrides)
    return target.resolve(strict=True), "local"


def _resolve_hub(config: HubSourceConfig, *, work_root: Path, target: Path) -> tuple[Path, str]:
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    try:
        snapshot = Path(
            snapshot_download(
                repo_id=config.repo_id,
                repo_type="model",
                revision=config.revision,
                allow_patterns=list(_HUB_ALLOW_PATTERNS),
            ),
        ).expanduser()
        if snapshot.is_symlink() or not snapshot.is_dir():
            raise ValueError("Pinned Hub snapshot must be a regular directory.")
        repo_root = snapshot.parent.parent if snapshot.parent.name == "snapshots" else None
        blob_roots = [snapshot.resolve(strict=True)]
        if repo_root is not None:
            blob_roots.extend(
                p.resolve(strict=True) for p in (repo_root / "blobs", repo_root.parent / "blobs") if p.exists()
            )
        selected: list[tuple[Path, Path]] = []
        for current, dirs, files in os.walk(snapshot, followlinks=False):
            here = Path(current)
            if any((here / d).is_symlink() for d in dirs):
                raise ValueError("Pinned Hub snapshot contains a symbolic-link directory.")
            for name in files:
                if not any(fnmatch.fnmatchcase(name, pat) for pat in _HUB_ALLOW_PATTERNS):
                    continue
                child = here / name
                res = child.resolve(strict=True)
                if child.is_symlink() and not any(res.is_relative_to(r) for r in blob_roots):
                    raise ValueError("Hub snapshot file links outside the Hub blob stores.")
                if not res.is_file():
                    raise ValueError("Hub snapshot file must resolve to a regular file.")
                selected.append((child.relative_to(snapshot), res))
        if not selected:
            raise ValueError("Pinned Hub snapshot contains no allowlisted files.")
        _clear_target(target, work_root)
        target.mkdir(parents=True, exist_ok=True)
        for rel, src in selected:
            dest = target / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
        _apply_overrides(target, config.config_overrides)
    except Exception as error:
        raise RuntimeError(
            f"Pinned Hub model {config.repo_id}@{config.revision} unavailable: {type(error).__name__}: {redact(str(error))}",
        ) from error
    return target.resolve(strict=True), f"{config.repo_id}@{config.revision}"


def _resolve_lerobot_train(source_name: str, config: TrainSourceConfig, *, work_root: Path) -> tuple[Path, str]:
    from physicalai.engine import Engine, TrainingEngine  # noqa: PLC0415

    engine_cls = Engine.get("lerobot")
    if not issubclass(engine_cls, TrainingEngine):
        raise TypeError("LeRobot engine does not implement TrainingEngine.")
    train_root = work_root / "train"
    if train_root.is_symlink():
        raise ValueError("Training workspace must not be a symbolic link.")
    train_root.mkdir(parents=True, exist_ok=True)
    run_dir = train_root / source_name
    _clear_target(run_dir, work_root)
    settings: dict[str, object] = {
        **config.extra_settings,
        "policy": {**config.policy_settings, "type": config.policy, "push_to_hub": False},
        "dataset": {
            "repo_id": config.dataset_repo_id,
            "revision": config.dataset_revision,
            "eval_split": 0.0,
            **({"episodes": list(config.episodes)} if config.episodes is not None else {}),
        },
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
    }
    run = engine_cls.run(settings, output_dir=run_dir, device=config.device.strip())
    checkpoint = getattr(run, "checkpoint", None)
    if checkpoint is None:
        raise RuntimeError(f"Training source {source_name!r} returned no checkpoint.")
    path = Path(checkpoint).expanduser()
    if path.is_symlink() or not path.exists() or not (path.is_file() or path.is_dir()):
        raise RuntimeError(f"Training source {source_name!r} returned an invalid checkpoint path.")
    return path.resolve(strict=True), f"train:{config.dataset_repo_id}@{config.dataset_revision}"


_TRAIN_RESOLVERS = {"lerobot": _resolve_lerobot_train}


def resolve_source(
    source_name: str,
    config: SourceConfig,
    *,
    work_root: str | Path,
    base_dir: str | Path,
) -> tuple[Path, str]:
    """Materialize one suite source into ``work_root/sources/<source_name>``.

    Returns:
        ``(checkpoint_path, revision_label)``.

    Raises:
        ValueError: If ``source_name``, workspace paths, or the train engine are invalid.
    """
    require_safe_id(source_name, label="Source name")
    workspace = Path(work_root).expanduser().resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    sources_root = workspace / "sources"
    if sources_root.is_symlink():
        raise ValueError("Source workspace must not be a symbolic link.")
    sources_root.mkdir(parents=True, exist_ok=True)
    target = sources_root / source_name
    if isinstance(config, LocalSourceConfig):
        return _resolve_local(
            config, base_dir=Path(base_dir).expanduser().resolve(strict=True), work_root=workspace, target=target
        )
    if isinstance(config, HubSourceConfig):
        return _resolve_hub(config, work_root=workspace, target=target)
    resolver = _TRAIN_RESOLVERS.get(config.engine)
    if resolver is None:
        raise ValueError(
            f"No training source resolver for engine {config.engine!r}; supported: {', '.join(sorted(_TRAIN_RESOLVERS))}."
        )
    return resolver(source_name, config, work_root=workspace)
