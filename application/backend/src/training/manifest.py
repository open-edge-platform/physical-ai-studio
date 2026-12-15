# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""On-disk checkpoint-oriented model layout and training manifest helpers."""

import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TRAINING_MANIFEST_NAME = "training-manifest.json"
CHECKPOINTS_DIRNAME = "checkpoints"
CHECKPOINT_NAME = "model.ckpt"
SNAPFLOW_CHECKPOINT_PREFIX = "snapflow-"
SNAPFLOW_CHECKPOINT_NAME = f"{SNAPFLOW_CHECKPOINT_PREFIX}{CHECKPOINT_NAME}"

FINAL_CHECKPOINT_ID = "final"
TEACHER_CHECKPOINT_ID = "teacher"
LEGACY_CHECKPOINT_ID = "default"

CHECKPOINT_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")

CheckpointKind = Literal["final", "teacher", "milestone"]


def validate_checkpoint_id(checkpoint_id: str) -> str:
    """Validate a checkpoint directory identifier against traversal or unsafe characters."""
    if not CHECKPOINT_ID_RE.match(checkpoint_id) or checkpoint_id in {".", ".."}:
        raise ValueError(f"Invalid checkpoint id: {checkpoint_id!r}")
    return checkpoint_id


def _resolve_within(root: Path, relative: Path) -> Path:
    """Resolve ``relative`` strictly inside ``root`` without following symlinks."""
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe path outside model directory: {relative}")
    resolved_root = root.resolve()
    current = resolved_root
    for part in relative.parts:
        candidate = current / part
        if candidate.is_symlink():
            raise ValueError(f"Symbolic links are not allowed inside model directory: {relative}")
        current = candidate
    if not current.resolve().is_relative_to(resolved_root):
        raise ValueError(f"Path escapes model directory: {relative}")
    return current


class TrainingCheckpointEntry(BaseModel):
    """Metadata for one checkpoint stored under ``<model_dir>/checkpoints/<id>/``."""

    model_config = ConfigDict(extra="ignore")

    id: str
    label: str
    kind: CheckpointKind = "milestone"
    epoch: int | None = None
    step: int | None = None
    percentage: int | None = None
    snapflow: bool = False
    created_at: datetime

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        return validate_checkpoint_id(value)


class TrainingManifest(BaseModel):
    """Run-level index stored at ``<model_dir>/training-manifest.json``."""

    model_config = ConfigDict(extra="ignore")

    schema_version: Literal[1] = 1
    default_checkpoint_id: str = FINAL_CHECKPOINT_ID
    checkpoints: list[TrainingCheckpointEntry] = Field(default_factory=list)

    @field_validator("default_checkpoint_id")
    @classmethod
    def _validate_default_id(cls, value: str) -> str:
        return validate_checkpoint_id(value)

    @model_validator(mode="after")
    def _validate_checkpoints(self) -> "TrainingManifest":
        ids = [entry.id for entry in self.checkpoints]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate checkpoint ids in training manifest")
        if self.get_checkpoint(self.default_checkpoint_id) is None:
            raise ValueError(f"Default checkpoint {self.default_checkpoint_id!r} is missing from checkpoints")
        return self

    def get_checkpoint(self, checkpoint_id: str) -> TrainingCheckpointEntry | None:
        """Return the checkpoint entry matching ``checkpoint_id``, if present."""
        return next((entry for entry in self.checkpoints if entry.id == checkpoint_id), None)


def format_final_checkpoint_label(epoch: int | None, step: int | None, *, snapflow: bool = False) -> str:
    """Build a human-readable label for a run's final checkpoint."""
    prefix = "Final (SnapFlow)" if snapflow else "Final"
    details: list[str] = []
    if epoch is not None:
        details.append(f"epoch {epoch}")
    if step is not None:
        details.append(f"step {step}")
    if not details:
        return prefix
    return f"{prefix} ({', '.join(details)})"


def load_training_manifest(model_dir: Path | str) -> TrainingManifest | None:
    """Load ``training-manifest.json`` from ``model_dir``, or return ``None`` for legacy models."""
    root = Path(model_dir)
    manifest_path = root / TRAINING_MANIFEST_NAME
    if manifest_path.is_symlink() or not manifest_path.is_file():
        return None
    try:
        resolved = _resolve_within(root, Path(TRAINING_MANIFEST_NAME))
        data = json.loads(resolved.read_text(encoding="utf-8"))
        return TrainingManifest.model_validate(data)
    except (OSError, ValueError):
        return None


def write_training_manifest(model_dir: Path | str, manifest: TrainingManifest) -> Path:
    """Atomically write ``training-manifest.json`` inside ``model_dir``."""
    root = Path(model_dir)
    root.mkdir(parents=True, exist_ok=True)
    target = root / TRAINING_MANIFEST_NAME
    payload = json.dumps(manifest.model_dump(mode="json"), indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".training-manifest-", suffix=".tmp", dir=root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return target


def resolve_checkpoint_id(model_dir: Path | str, checkpoint_id: str | None = None) -> str | None:
    """Resolve ``checkpoint_id`` against ``model_dir``'s manifest.

    Returns:
        The concrete checkpoint ID for manifest-backed models, or ``None`` for
        legacy root-layout models when no non-default checkpoint was requested.
    """
    root = Path(model_dir)
    manifest = load_training_manifest(root)
    if manifest is None:
        if checkpoint_id is not None and checkpoint_id != LEGACY_CHECKPOINT_ID:
            raise ValueError(f"Unknown checkpoint: {checkpoint_id!r}")
        return None
    target_id = validate_checkpoint_id(checkpoint_id) if checkpoint_id is not None else manifest.default_checkpoint_id
    if manifest.get_checkpoint(target_id) is None:
        raise ValueError(f"Unknown checkpoint: {target_id!r}")
    return target_id


def resolve_checkpoint_dir(model_dir: Path | str, checkpoint_id: str | None = None) -> Path:
    """Return the directory holding ``model.ckpt`` and ``exports/`` for one checkpoint.

    For manifest-backed models this is ``<model_dir>/checkpoints/<id>/``; for
    legacy models without a manifest it is ``<model_dir>`` itself.
    """
    root = Path(model_dir)
    resolved_id = resolve_checkpoint_id(root, checkpoint_id)
    if resolved_id is None:
        return root
    return _resolve_within(root, Path(CHECKPOINTS_DIRNAME) / resolved_id)


def resolve_checkpoint_file(model_dir: Path | str, checkpoint_id: str | None = None) -> Path:
    """Return the ``.ckpt`` file for a checkpoint, supporting both new and legacy layouts."""
    root = Path(model_dir)
    resolved_id = resolve_checkpoint_id(root, checkpoint_id)
    if resolved_id is not None:
        return _resolve_within(root, Path(CHECKPOINTS_DIRNAME) / resolved_id / CHECKPOINT_NAME)
    snapflow_checkpoint = root / SNAPFLOW_CHECKPOINT_NAME
    if snapflow_checkpoint.is_file():
        return snapflow_checkpoint
    return root / CHECKPOINT_NAME


def resolve_resume_checkpoint(model_dir: Path | str) -> Path:
    """Return the non-SnapFlow checkpoint suitable for resuming training."""
    root = Path(model_dir)
    manifest = load_training_manifest(root)
    if manifest is not None:
        if manifest.get_checkpoint(TEACHER_CHECKPOINT_ID) is not None:
            return _resolve_within(root, Path(CHECKPOINTS_DIRNAME) / TEACHER_CHECKPOINT_ID / CHECKPOINT_NAME)
        return _resolve_within(root, Path(CHECKPOINTS_DIRNAME) / manifest.default_checkpoint_id / CHECKPOINT_NAME)
    return root / CHECKPOINT_NAME
