# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""On-disk checkpoint-oriented model layout and training manifest helpers."""

import json
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from training.filesystem import resolve_within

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
    if not CHECKPOINT_ID_RE.fullmatch(checkpoint_id) or checkpoint_id in {".", ".."}:
        raise ValueError(f"Invalid checkpoint id: {checkpoint_id!r}")
    return checkpoint_id


def checkpoint_path(checkpoint_id: str) -> Path:
    """Return a checkpoint's model-relative directory, including for archive inventories."""
    return Path(CHECKPOINTS_DIRNAME) / validate_checkpoint_id(checkpoint_id)


@dataclass(frozen=True)
class ResolvedCheckpoint:
    """One checkpoint in a validated model layout, or the legacy root."""

    id: str | None
    directory: Path

    @property
    def weights(self) -> Path:
        """Prefer distilled weights on legacy models."""
        name = CHECKPOINT_NAME
        if self.id is None and (self.directory / SNAPFLOW_CHECKPOINT_NAME).is_file():
            name = SNAPFLOW_CHECKPOINT_NAME
        return resolve_within(self.directory, Path(name))

    @property
    def exports_dir(self) -> Path:
        """Return the directory containing this checkpoint's export packages."""
        return resolve_within(self.directory, Path("exports"))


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

    def resolve(self, root: Path) -> ResolvedCheckpoint:
        """Resolve this entry without rereading the run manifest."""
        return ResolvedCheckpoint(self.id, resolve_within(root, checkpoint_path(self.id)))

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
    try:
        path = resolve_within(root, Path(TRAINING_MANIFEST_NAME))
        return TrainingManifest.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read {TRAINING_MANIFEST_NAME}: invalid or inaccessible manifest") from exc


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


def resolve_model_checkpoint(model_dir: Path | str, checkpoint_id: str | None = None) -> ResolvedCheckpoint:
    """Resolve a registered checkpoint or the root of a legacy model."""
    root = Path(model_dir)
    manifest = load_training_manifest(root)
    if manifest is None:
        if checkpoint_id is not None and checkpoint_id != LEGACY_CHECKPOINT_ID:
            raise ValueError(f"Unknown checkpoint: {checkpoint_id!r}")
        return ResolvedCheckpoint(None, root)
    target_id = checkpoint_id if checkpoint_id is not None else manifest.default_checkpoint_id
    entry = manifest.get_checkpoint(target_id)
    if entry is None:
        raise ValueError(f"Unknown checkpoint: {target_id!r}")
    return entry.resolve(root)


def resolve_checkpoint_id(model_dir: Path | str, checkpoint_id: str | None = None) -> str | None:
    """Return the concrete ID for export jobs and runtime leases."""
    return resolve_model_checkpoint(model_dir, checkpoint_id).id


def resolve_checkpoint_dir(model_dir: Path | str, checkpoint_id: str | None = None) -> Path:
    """Return the directory holding ``model.ckpt`` and ``exports/`` for one checkpoint.

    For manifest-backed models this is ``<model_dir>/checkpoints/<id>/``; for
    legacy models without a manifest it is ``<model_dir>`` itself.
    """
    return resolve_model_checkpoint(model_dir, checkpoint_id).directory


def resolve_checkpoint_file(model_dir: Path | str, checkpoint_id: str | None = None) -> Path:
    """Return the ``.ckpt`` file for a checkpoint, supporting both new and legacy layouts."""
    return resolve_model_checkpoint(model_dir, checkpoint_id).weights


def resolve_resume_checkpoint(model_dir: Path | str) -> Path:
    """Return the non-SnapFlow checkpoint suitable for resuming training."""
    root = Path(model_dir)
    manifest = load_training_manifest(root)
    if manifest is None:
        return resolve_within(root, Path(CHECKPOINT_NAME))
    entry = manifest.get_checkpoint(TEACHER_CHECKPOINT_ID) or manifest.get_checkpoint(manifest.default_checkpoint_id)
    if entry is None or entry.snapflow:
        raise ValueError("Cannot resume a distilled model without its non-SnapFlow teacher checkpoint")
    return entry.resolve(root).weights
