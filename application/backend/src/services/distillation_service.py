# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run standalone SnapFlow against a saved training snapshot."""

import shutil
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from exceptions import DuplicateJobException, InvalidResourceError
from repositories import ModelRepository, SnapshotRepository
from schemas import Model, Snapshot
from schemas.job import DistillationSource, LocalTrainJobPayload, TrainJob
from services.job_service import JobService
from services.model_service import ModelService
from services.training_targets.local import LocalTrainingTargetHandler
from settings import get_settings
from training.job import SNAPFLOW_POLICIES
from training.manifest import (
    CHECKPOINT_NAME,
    TrainingCheckpointEntry,
    TrainingManifest,
    load_training_manifest,
    write_training_manifest,
)


def _source(model: Model, checkpoint_id: str) -> tuple[TrainingManifest, TrainingCheckpointEntry]:
    root = Path(model.path)
    manifest = load_training_manifest(root)
    if manifest is None or (entry := manifest.get_checkpoint(checkpoint_id)) is None:
        raise ValueError("Select a registered checkpoint")
    if model.policy not in SNAPFLOW_POLICIES or entry.method != "original" or not entry.resolve(root).weights.is_file():
        raise ValueError("SnapFlow requires original SmolVLA or Pi05 weights")
    return manifest, entry


async def training_snapshot(session: AsyncSession, model: Model) -> Snapshot | None:
    """Use only the immutable snapshot linked to this model, never the current dataset."""
    if model.snapshot_id is None or model.policy not in SNAPFLOW_POLICIES or model.train_job_id is None:
        return None
    snapshot = await SnapshotRepository(session).get_by_id(model.snapshot_id)
    if snapshot is None or snapshot.dataset_id != model.dataset_id or not Path(snapshot.path).is_dir():
        return None
    return snapshot


async def submit_distillation(session: AsyncSession, model_id: UUID, checkpoint_id: str, epochs: int) -> TrainJob:
    """Queue a local training job without allowing client-supplied paths or dataset overrides."""
    models = ModelService(session)
    jobs = JobService(session)
    if await models.lock_and_check_model_jobs(model_id):
        raise DuplicateJobException("Wait for this model's export or distillation job to finish")
    model = await models.get_model_by_id(model_id)
    try:
        _source(model, checkpoint_id)
    except ValueError as exc:
        raise InvalidResourceError("Model", str(exc)) from exc
    snapshot = await training_snapshot(session, model)
    if snapshot is None or model.train_job_id is None:
        raise InvalidResourceError("Model", "The original training snapshot is unavailable")
    original = await jobs.get_job_by_id(model.train_job_id)
    if not isinstance(original, TrainJob) or original.project_id != model.project_id:
        raise InvalidResourceError("Model", "The original training job is unavailable")
    settings = original.payload
    payload = LocalTrainJobPayload(
        project_id=model.project_id,
        dataset_id=snapshot.dataset_id,
        snapshot_id=snapshot.id,
        policy=model.policy,
        model_name=f"{model.name} · SnapFlow from {checkpoint_id}",
        max_epochs=epochs,
        batch_size=settings.batch_size,
        num_workers=settings.num_workers,
        val_split=settings.val_split,
        precision=settings.precision,
        augment_images=settings.augment_images,
        snapflow_enabled=True,
        snapflow_distill_epochs=epochs,
        export_backends=[],
        distillation=DistillationSource(model_id=model_id, checkpoint_id=checkpoint_id),
    )
    await LocalTrainingTargetHandler().prepare(payload)
    job = TrainJob(project_id=model.project_id, payload=payload, message="SnapFlow distillation submitted")
    await jobs.create_job(job)
    return job


async def recover_distillation(session: AsyncSession, source: DistillationSource, job_id: UUID) -> bool:
    """Recognize a published child after a crash between manifest and job status writes."""
    shutil.rmtree(get_settings().cache_dir / str(job_id), ignore_errors=True)
    model = await ModelRepository(session).get_by_id(source.model_id)
    if model is None:
        return False
    try:
        manifest = load_training_manifest(model.path)
        return manifest is not None and any(
            entry.distillation_job_id == job_id and entry.resolve(Path(model.path)).weights.is_file()
            for entry in manifest.checkpoints
        )
    except (ValueError, OSError):
        return False


def publish_distillation(model: Model, source: DistillationSource, job_id: UUID, cache_dir: Path) -> None:
    """Publish only this job's weights and metrics. Keep the original default and training history."""
    root = Path(model.path)
    manifest, parent = _source(model, source.checkpoint_id)
    if not (cache_dir / CHECKPOINT_NAME).is_file():
        raise ValueError("Distillation produced no checkpoint")
    suffix = job_id.hex[:8]
    child = TrainingCheckpointEntry(
        id=f"{parent.id}-snapflow-{suffix}",
        label=f"SnapFlow from {parent.label} ({suffix})",
        kind="derived",
        method="snapflow",
        parent_checkpoint_id=parent.id,
        distillation_job_id=job_id,
        created_at=datetime.now(UTC),
    )
    destination = child.resolve(root).directory
    if destination.exists() or manifest.get_checkpoint(child.id):
        raise FileExistsError("Distillation checkpoint already exists")
    manifest.checkpoints.append(child)
    cache_dir.rename(destination)
    try:
        write_training_manifest(root, manifest)
    except OSError:
        shutil.rmtree(destination, ignore_errors=True)
        raise
