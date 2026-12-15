# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from loguru import logger

from core.logging.utils import job_logging_ctx
from db import get_async_db_session_ctx
from schemas import Job, Model, Snapshot
from schemas.aws_auth import AwsAuthenticationIssue
from schemas.base_job import JobStatus
from schemas.job import (
    LocalTrainJobPayload,
    RemoteJobId,
    RemoteTrainJobPayload,
    TrainingTarget,
    TrainJobPayload,
    TrainJobPayloadAdapter,
    TrainJobRequestAdapter,
    remote_job_reference,
)
from schemas.model import DORA_PROPERTY, LORA_PROPERTY, SNAPFLOW_PROPERTY
from services import DatasetService, ModelService
from services.distillation_service import publish_distillation, training_snapshot
from services.event_processor import EventType
from services.job_service import JobService
from services.remote_trainer_service import RemoteTrainerService
from services.snapshot_service import SnapshotService
from services.training_backends import (
    TrainingCanceledError,
    TrainingContext,
    TrainingSuspendedError,
    get_training_backend,
)
from services.training_service import TrainingTrackingDispatcher
from services.training_targets.local import LocalTrainingTargetHandler
from settings import get_settings
from workers.base import ProcessWorker

if TYPE_CHECKING:
    import multiprocessing as mp
    from multiprocessing.synchronize import Event as EventClass


class TrainingWorker(ProcessWorker[None]):
    def __init__(self, job_id: UUID, stop_event: EventClass, cancel_event: EventClass, event_queue: mp.Queue):
        # Not a daemon: training may start processes of its own (dataloaders).
        super().__init__(name=f"TrainingWorker-{job_id}", daemon=False)
        self.job_id = job_id
        self.shutdown_event = stop_event
        self.queue = event_queue
        self.cancel_event = cancel_event

    def should_stop(self) -> bool:
        """Stop on the worker's own stop or the scheduler's shutdown."""
        return super().should_stop() or self.shutdown_event.is_set()

    async def run_loop(self, context: None = None) -> None:  # noqa: ARG002
        """Execute only the job assigned by the scheduler, then exit."""
        if self.should_stop():
            return
        async with get_async_db_session_ctx() as session:
            job = await JobService(session, RemoteTrainerService(session)).claim_pending_train_job(self.job_id)
        if job is not None:
            try:
                payload = TrainJobPayloadAdapter.validate_python(job.payload)
                if isinstance(payload, LocalTrainJobPayload):
                    if payload.distillation is None:
                        payload = TrainJobRequestAdapter.validate_python(payload.model_dump())
                    payload = await LocalTrainingTargetHandler().prepare(payload)
                elif not payload.remote_job_id:
                    # New remote work must not silently discard fields from another branch.
                    # Reattachment only observes an existing execution; it does not resubmit its configuration.
                    payload = TrainJobPayloadAdapter.validate_python(payload.model_dump(), extra="forbid")
                await self._run_training_job(job, payload)
            except Exception as error:
                logger.exception("Training job {} failed during preparation", job.id)
                async with get_async_db_session_ctx() as session:
                    failed = await JobService(session).update_job_status(
                        job.id, JobStatus.FAILED, message=f"Training preparation failed: {error}"
                    )
                self.queue.put((EventType.JOB_UPDATE, failed))

    async def _run_training_job(self, job: Job, payload: TrainJobPayload) -> None:
        """Prepare and execute one job after its execution target has been reserved."""
        with job_logging_ctx(job_id=str(job.id)):
            settings = get_settings()
            if isinstance(payload, LocalTrainJobPayload) and payload.distillation is not None:
                async with get_async_db_session_ctx() as session:
                    source = await ModelService(session).get_model_by_id(payload.distillation.model_id)
                    saved = await training_snapshot(session, source)
                if saved is None or saved.id != payload.snapshot_id or source.project_id != job.project_id:
                    raise ValueError("The original training snapshot is unavailable")
                await self._train_model(job, source, saved, payload)
                return

            model_id = uuid4()
            # Both remote kinds keep their trainer running independently of the
            # studio process, so either can carry a persisted remote_job_id to
            # reattach to across a restart; only local training never does.
            reattaching = payload.training_target is not TrainingTarget.LOCAL and bool(payload.remote_job_id)

            base_model = None
            if payload.base_model_id is not None:
                async with get_async_db_session_ctx() as session:
                    base_model = await ModelService(session).get_model_by_id(payload.base_model_id)

            model_dir = Path(str(settings.models_dir / str(model_id)))
            if reattaching:
                logger.info("Resuming in-flight remote training job (remote job {})", payload.remote_job_id)
                snapshot: Snapshot | None = None
                snapshot_id = payload.snapshot_id
            else:
                async with get_async_db_session_ctx() as session:
                    dataset = await DatasetService(session).get_dataset_by_id(payload.dataset_id)
                snapshot_dir = settings.snapshot_dir / SnapshotService.generate_snapshot_folder_name(job.id)
                async with get_async_db_session_ctx() as session:
                    snapshot = await SnapshotService(session).create_snapshot_for_dataset(
                        dataset, destination=snapshot_dir
                    )
                snapshot_id = snapshot.id
                payload.snapshot_id = snapshot_id

            model = Model(
                id=model_id,
                project_id=payload.project_id,
                dataset_id=payload.dataset_id,
                path=str(model_dir),
                name=payload.model_name,
                snapshot_id=snapshot_id,
                policy=payload.policy,
                properties={
                    LORA_PROPERTY: payload.lora_enabled,
                    DORA_PROPERTY: payload.lora_use_dora,
                    SNAPFLOW_PROPERTY: payload.snapflow_enabled,
                },
                train_job_id=job.id,
                parent_model_id=payload.base_model_id,
                version=base_model.version + 1 if base_model else 1,
                created_at=None,
            )
            await self._train_model(job, model, snapshot, payload, base_model)

    @staticmethod
    async def _update_training_progress(
        job_id: UUID, progress: int, message: str | None, extra_info: dict | None
    ) -> Job:
        async with get_async_db_session_ctx() as session:
            return await JobService(session, RemoteTrainerService(session)).update_job_status(
                job_id,
                JobStatus.RUNNING,
                message=message,
                progress=progress,
                extra_info=extra_info,
            )

    async def _train_model(
        self,
        job: Job,
        model: Model,
        snapshot: Snapshot | None,
        payload: TrainJobPayload,
        base_model: Model | None = None,
    ) -> None:
        settings = get_settings()
        async with get_async_db_session_ctx() as session:
            await JobService(session).mark_training_started(job.id, snapshot_id=payload.snapshot_id)
        dispatcher = TrainingTrackingDispatcher(
            job_id=job.id,
            event_queue=self.queue,
            update_progress=self._update_training_progress,
        )
        distillation = payload.distillation if isinstance(payload, LocalTrainJobPayload) else None
        cache_dir = settings.cache_dir / str(job.id)
        # A distillation run must never use the existing model directory as disposable job output.
        output_dir = cache_dir if distillation else Path(model.path)
        interrupted = False
        suspended = False
        error: Exception | None = None
        keep_checkpoints, training_finished = Event(), asyncio.Event()
        context = TrainingContext(
            job=job,
            model=model,
            snapshot=snapshot,
            payload=payload,
            base_model=base_model,
            output_dir=output_dir,
            cache_dir=cache_dir,
            progress=dispatcher.report,
            should_stop=self._should_interrupt,
            remote_job_id=payload.remote_job_id.id if payload.remote_job_id else None,
            on_remote_job_id=lambda remote_job_id: self._persist_remote_job_id(job, payload, remote_job_id),
            should_suspend=self.should_stop,
            should_cancel_job=lambda: self.cancel_event.is_set() or bool(getattr(payload, "cancel_requested", False)),
            on_authentication_issue=lambda issue: self._report_authentication_issue(job.id, payload, issue),
            should_keep_checkpoints=keep_checkpoints.is_set,
        )
        stop_monitor = asyncio.create_task(self._watch_keep_checkpoints(job.id, keep_checkpoints, training_finished))
        dispatcher.start()
        try:
            # A reattached remote job still needs its backend to cancel the remote execution.
            if self.cancel_event.is_set() and (
                payload.training_target is TrainingTarget.LOCAL or not payload.remote_job_id
            ):
                raise TrainingCanceledError("Training canceled during preparation")
            backend = await get_training_backend(payload)
            await backend.train(context)
            # The local backend stops cooperatively without raising; treat a
            # completed-but-interrupted run as a cancellation, not a success.
            interrupted = self._should_interrupt()
        except TrainingSuspendedError:
            # Leave the remote job running so a restart can reattach.
            suspended = True
            logger.info("Training suspended for restart; remote job left running")
        except TrainingCanceledError:
            interrupted = True
        except Exception as e:  # surface any training failure as a FAILED job
            error = e
            logger.exception(f"Training failed: {e}")
        finally:
            # Let any in-flight SQLite read close before writing terminal status.
            training_finished.set()
            await stop_monitor
            # Stop the dispatcher and let it flush queued progress BEFORE writing
            # the terminal status. Otherwise a late RUNNING progress update can
            # land after the terminal write and revert the job (stuck at 95%).
            dispatcher.request_stop()
            if dispatcher.is_alive():
                dispatcher.join(timeout=10)

        if suspended:
            # Requeue for reattachment after restart.
            async with get_async_db_session_ctx() as session:
                job = await JobService(session, RemoteTrainerService(session)).update_job_status(
                    job_id=job.id,
                    status=JobStatus.PENDING,
                    message="Reconnecting to remote training job after restart",
                )
            self.queue.put((EventType.JOB_UPDATE, job))
            return

        await self._finish_training(context, error=error, interrupted=interrupted, kept=keep_checkpoints.is_set())

    async def _finish_training(
        self, context: TrainingContext, *, error: Exception | None, interrupted: bool, kept: bool
    ) -> None:
        job, model, payload = context.job, context.model, context.payload
        cache_dir = context.cache_dir
        distillation = payload.distillation if isinstance(payload, LocalTrainJobPayload) else None
        if distillation is not None:
            interrupted = interrupted or self._should_interrupt()
            if error is None and not interrupted:
                try:
                    publish_distillation(model, distillation, job.id, cache_dir)
                except (OSError, ValueError) as exc:
                    error = exc
            if error is not None:
                shutil.rmtree(cache_dir, ignore_errors=True)

        if error is not None:
            async with get_async_db_session_ctx() as session:
                job = await JobService(session, RemoteTrainerService(session)).update_job_status(
                    job_id=job.id, status=JobStatus.FAILED, message=f"Training failed: {error}"
                )
        elif interrupted:
            self._discard_local_artifacts(payload.training_target, cache_dir, context.output_dir)
            async with get_async_db_session_ctx() as session:
                job = await JobService(session, RemoteTrainerService(session)).update_job_status(
                    job_id=job.id, status=JobStatus.CANCELED, message="Training canceled"
                )
        else:
            async with get_async_db_session_ctx() as session:
                job = await JobService(session, RemoteTrainerService(session)).update_job_status(
                    job_id=job.id,
                    status=JobStatus.COMPLETED,
                    message="Training finished; checkpoints kept" if kept else "Training finished",
                )
                if distillation is None:
                    model = await ModelService(session).create_model(model)
            self.queue.put((EventType.MODEL_UPDATE, model))

        self.queue.put((EventType.JOB_UPDATE, job))

    @staticmethod
    def _discard_local_artifacts(target: TrainingTarget, cache_dir: Path, output_dir: Path) -> None:
        if target is TrainingTarget.LOCAL:
            for path in (cache_dir, output_dir):
                shutil.rmtree(path, ignore_errors=True)

    @staticmethod
    async def _watch_keep_checkpoints(job_id: UUID, requested: Event, training_finished: asyncio.Event) -> None:
        """Relay the persisted request to training callbacks, including on reattach."""
        while not training_finished.is_set():
            try:
                async with get_async_db_session_ctx() as session:
                    if await JobService(session).keep_checkpoints_requested(job_id):
                        requested.set()
                        return
            except Exception:
                logger.exception("Could not read the stop request for training job {}", job_id)
            try:
                await asyncio.wait_for(training_finished.wait(), timeout=1)
            except TimeoutError:
                continue

    async def _persist_remote_job_id(self, job: Job, payload: TrainJobPayload, remote_job_id: RemoteJobId) -> None:
        """Persist the remote job id for restart recovery."""
        url = payload.remote_trainer_url if isinstance(payload, RemoteTrainJobPayload) else None
        payload.remote_job_id = remote_job_reference(remote_job_id, url)
        async with get_async_db_session_ctx() as session:
            service = JobService(session, RemoteTrainerService(session))
            await service.update_remote_job_state(job.id, remote_job_id=remote_job_id, snapshot_id=payload.snapshot_id)
        logger.info("Persisted remote job id {} for restart recovery", remote_job_id)

    async def _report_authentication_issue(
        self, job_id: UUID, payload: TrainJobPayload, issue: AwsAuthenticationIssue | None
    ) -> None:
        if not isinstance(payload, RemoteTrainJobPayload):
            raise ValueError("AWS authentication requires a remote training payload")
        payload.authentication_issue = issue
        async with get_async_db_session_ctx() as session:
            job = await JobService(session, RemoteTrainerService(session)).update_remote_job_state(
                job_id, authentication_issue=issue
            )
        self.queue.put((EventType.JOB_UPDATE, job))

    def _should_interrupt(self) -> bool:
        """Stop training on global shutdown or this job's cancellation event."""
        return self.should_stop() or self.cancel_event.is_set()
