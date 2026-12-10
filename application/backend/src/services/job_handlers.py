# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Per-job lifecycle policies; heavy worker imports stay inside child processes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, TypeGuard

from loguru import logger
from sqlalchemy import func, or_

from core.security import require_aws_feature_active
from db.schema import JobDB
from exceptions import InvalidJobStateError, ResourceNotFoundError
from schemas.base_job import JobStatus, JobType
from schemas.dataset_import_job import ImportStep
from schemas.job import DatasetImportJob, ModelExportJob, RemoteTrainJobPayload, TrainingTarget, TrainJobPayloadAdapter
from services.modal.training import require_modal_loopback
from services.training_targets import target_key
from training.policy_catalog import is_local_policy_available

if TYPE_CHECKING:
    import multiprocessing as mp
    from collections.abc import Callable, Mapping
    from multiprocessing.synchronize import Event as EventClass
    from uuid import UUID

    from sqlalchemy.sql.elements import ColumnElement

    from schemas import Job
    from services.job_service import JobService
    from workers.base import ProcessWorker


class JobHandler(ABC):
    """Scheduling, claim, cancellation and recovery policy for one job type.

    Workers retain business execution and result publication. Returning from a
    worker is not necessarily completion: imports can wait for review and remote
    training can requeue for reattachment.
    """

    job_type: JobType
    label: str
    supports_running_cancel = False

    def is_runnable(self, job: Job) -> bool:
        """Whether a queued job is ready to execute rather than waiting for input."""
        return job.status == JobStatus.PENDING

    @abstractmethod
    def resource_key(self, job: Job) -> str:
        """Return the exclusive resource reservation required by this job."""

    def resource_is_busy(self, resource: str, active: Mapping[str, object]) -> bool:
        """Whether another worker already holds this resource."""
        return resource in active

    @abstractmethod
    def create_worker(
        self, job_id: UUID, stop_event: EventClass, cancel_event: EventClass | None, queue: mp.Queue
    ) -> ProcessWorker:
        """Construct the worker inside its child process."""

    def claim_filters(self) -> list[ColumnElement[bool]]:
        """Additional eligibility checks evaluated atomically with the claim."""
        return []

    def cancel_filters(self) -> list[ColumnElement[bool]]:
        """Conditions under which queued cancellation needs no worker cooperation."""
        return []

    async def claim(self, job_id: UUID, service: JobService) -> Job | None:
        """Atomically claim the assigned job if it is still runnable."""
        return await service.repo.transition_pending_job(
            job_id,
            JobStatus.RUNNING,
            self.job_type,
            message=f"Preparing {self.label.lower()}",
            expressions=self.claim_filters(),
        )

    async def cancel_pending(self, job_id: UUID, service: JobService) -> Job | None:
        """Cancel unclaimed work, preserving executions that need a worker to stop."""
        if not self.supports_running_cancel:
            raise InvalidJobStateError(f"{self.label} does not support generic interruption")
        return await service.repo.transition_pending_job(
            job_id,
            JobStatus.CANCELED,
            self.job_type,
            message=f"{self.label} canceled",
            expressions=self.cancel_filters(),
        )

    async def interrupt(self, job: Job, service: JobService, signal_cancel: Callable[[UUID], None]) -> Job | None:
        """Return queued cancellations for the API to broadcast; signal already-claimed work."""
        canceled = await service.cancel_pending_job(job.id, self.job_type)
        if canceled is None:
            signal_cancel(job.id)
        return canceled

    def needs_exit_recovery(self, assigned: Job, current: Job) -> bool:  # noqa: ARG002
        """Whether persisted state still belongs to the exited worker's execution."""
        return current.status == JobStatus.RUNNING or self.is_runnable(current)

    async def recover(self, job: Job, service: JobService) -> Job:
        """Reconcile an abandoned execution or a worker that failed before claiming."""
        reason = "exited" if job.status == JobStatus.PENDING else "stopped"
        return await service.update_job_status(
            job.id, JobStatus.FAILED, message=f"{self.label} worker {reason} before completing the job"
        )


def _parse_remote_key(key: str) -> tuple[str, frozenset[tuple[str, str]] | None] | None:
    """Split a direct remote trainer's scheduling key into its trainer and the GPUs it holds.

    ``remote:<id>`` holds the whole trainer (None); ``remote:<id>:<type>:<index>``
    one device; ``remote:<id>:<type>:<i>,<j>,...`` several (see
    :meth:`RemoteTrainingTargetHandler.target_key`). Any other key is not a
    direct remote trainer key (None).

    Example:
        >>> _parse_remote_key("remote:t1:cuda:0,2")
        ('t1', frozenset({('cuda', '0'), ('cuda', '2')}))
        >>> _parse_remote_key("remote:t1")
        ('t1', None)
    """
    parts = key.split(":")
    if parts[0] != "remote" or len(parts) not in {2, 4}:
        return None
    if len(parts) == 2:
        return parts[1], None
    return parts[1], frozenset((parts[2], index) for index in parts[3].split(","))


class TrainingJobHandler(JobHandler):
    job_type = JobType.TRAINING
    label = "Training"
    supports_running_cancel = True

    def is_runnable(self, job: Job) -> bool:
        """Keep missing local policies queued without blocking other jobs or remote reattachment."""
        if not super().is_runnable(job):
            return False
        payload = TrainJobPayloadAdapter.validate_python(job.payload)
        return isinstance(payload, RemoteTrainJobPayload) or is_local_policy_available(payload.policy)

    def resource_key(self, job: Job) -> str:
        return target_key(TrainJobPayloadAdapter.validate_python(job.payload))

    def resource_is_busy(self, resource: str, active: Mapping[str, object]) -> bool:
        if super().resource_is_busy(resource, active):
            return True
        claim = _parse_remote_key(resource)
        if claim is None:
            return False
        trainer, devices = claim
        for key in active:
            other = _parse_remote_key(key)
            if (
                other is not None
                and other[0] == trainer
                and (devices is None or other[1] is None or not devices.isdisjoint(other[1]))
            ):
                return True
        return False

    def create_worker(
        self, job_id: UUID, stop_event: EventClass, cancel_event: EventClass | None, queue: mp.Queue
    ) -> ProcessWorker:
        if cancel_event is None:
            raise ValueError("Training jobs require a cancellation event")
        from workers.training_worker import TrainingWorker

        return TrainingWorker(job_id, stop_event, cancel_event, queue)

    def cancel_filters(self) -> list[ColumnElement[bool]]:
        # A persisted remote execution must be canceled by a reattached worker.
        return [
            or_(
                func.json_extract(JobDB.payload, "$.training_target").is_distinct_from(TrainingTarget.REMOTE.value),
                func.json_extract(JobDB.payload, "$.remote_job_id").is_(None),
            )
        ]

    async def interrupt(self, job: Job, service: JobService, signal_cancel: Callable[[UUID], None]) -> Job | None:
        payload = job.payload
        if check_cloud_stop_policy(payload):
            await service.update_remote_job_state(job.id, cancel_requested=True)
            if payload.remote_job_id is not None or job.status == JobStatus.RUNNING:
                signal_cancel(job.id)
                return None
        return await super().interrupt(job, service, signal_cancel)

    async def recover(self, job: Job, service: JobService) -> Job:
        from services.training_service import TrainingService

        return await TrainingService.recover_orphan_job(job, service)


def check_cloud_stop_policy(payload: object) -> TypeGuard[RemoteTrainJobPayload]:
    """Check access restrictions and identify cloud jobs that need a persisted stop request."""
    if isinstance(payload, RemoteTrainJobPayload) and (url := payload.remote_trainer_url):
        if url.startswith("aws-batch://"):
            require_aws_feature_active()
            return True
        if url.startswith("modal://"):
            require_modal_loopback()
            return True
    return False


_IMPORT_RUNNABLE_STEPS = (ImportStep.QUEUED_FOR_DETECTION, ImportStep.QUEUED_FOR_IMPORT)


class DatasetImportJobHandler(JobHandler):
    job_type = JobType.DATASET_IMPORT
    label = "Dataset import"

    def resource_key(self, job: Job) -> str:  # noqa: ARG002
        return "dataset_import"

    def is_runnable(self, job: Job) -> bool:
        return (
            super().is_runnable(job)
            and isinstance(job, DatasetImportJob)
            and job.payload.step in _IMPORT_RUNNABLE_STEPS
        )

    def claim_filters(self) -> list[ColumnElement[bool]]:
        return [func.json_extract(JobDB.payload, "$.step").in_([step.value for step in _IMPORT_RUNNABLE_STEPS])]

    def needs_exit_recovery(self, assigned: Job, current: Job) -> bool:
        if (
            current.status == JobStatus.PENDING
            and isinstance(assigned, DatasetImportJob)
            and isinstance(current, DatasetImportJob)
            and current.payload.step != assigned.payload.step
        ):
            # Review can be finalized before the detection process finishes exiting.
            return False
        return super().needs_exit_recovery(assigned, current)

    def create_worker(
        self,
        job_id: UUID,
        stop_event: EventClass,
        cancel_event: EventClass | None,  # noqa: ARG002
        queue: mp.Queue,
    ) -> ProcessWorker:
        from workers.dataset_import_worker import DatasetImportWorker

        return DatasetImportWorker(job_id, stop_event, queue)


class ModelExportJobHandler(JobHandler):
    job_type = JobType.MODEL_EXPORT
    label = "Model export"
    supports_running_cancel = True

    def resource_key(self, job: Job) -> str:  # noqa: ARG002
        return "local"

    def create_worker(
        self, job_id: UUID, stop_event: EventClass, cancel_event: EventClass | None, queue: mp.Queue
    ) -> ProcessWorker:
        if cancel_event is None:
            raise ValueError("Model export jobs require a cancellation event")
        from workers.model_export_worker import ModelExportWorker

        return ModelExportWorker(job_id, stop_event, cancel_event, queue)

    async def interrupt(self, job: Job, service: JobService, signal_cancel: Callable[[UUID], None]) -> Job | None:
        canceled = await service.cancel_pending_job(job.id, self.job_type)
        if canceled is not None:
            from services.model_export_service import ModelExportService

            await ModelExportService(service.session).cleanup(canceled)
            return canceled
        requested = await service.repo.update_job_if_status(
            job.id,
            self.job_type,
            JobStatus.RUNNING,
            {
                "payload": func.json_set(JobDB.payload, "$.cancellation_requested", func.json("true")),
                "message": "Canceling model export",
            },
        )
        if requested is None:
            current = await service.get_job_by_id(job.id)
            if current.status == JobStatus.CANCELED:
                return current
            raise InvalidJobStateError("Cannot stop a finished job")
        signal_cancel(job.id)
        # The worker owns terminal updates; an API RUNNING snapshot could arrive after them.
        return None

    async def recover(self, job: Job, service: JobService) -> Job:
        from services.model_export_service import ModelExportService

        if not isinstance(job, ModelExportJob):
            raise TypeError("Model export recovery requires a model export job")
        if job.status == JobStatus.COMPLETED:
            from services.model_service import ModelService

            try:
                model = await ModelService(service.session).get_model_by_id(job.payload.model_id)
            except ResourceNotFoundError:
                await ModelExportService(service.session).cleanup(job)
            else:
                try:
                    ModelExportService.publish(model, job.id, job.payload.backend, job.payload.target_variant)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    logger.exception("Publication failed for export job {}", job.id)
                    await ModelExportService(service.session).cleanup(job)
                    return await service.update_job_status(
                        job.id, JobStatus.FAILED, message=f"Model export publication failed: {exc}"
                    )
            return job
        await ModelExportService(service.session).cleanup(job)
        return await super().recover(job, service)

    def needs_exit_recovery(self, assigned: Job, current: Job) -> bool:
        from services.model_export_service import ModelExportService

        return super().needs_exit_recovery(assigned, current) or (
            current.status == JobStatus.COMPLETED and ModelExportService.staging(current.id).exists()
        )


_HANDLERS: dict[JobType, JobHandler] = {
    handler.job_type: handler for handler in (TrainingJobHandler(), DatasetImportJobHandler(), ModelExportJobHandler())
}


def get_job_handler(job_type: JobType) -> JobHandler:
    """Return the lifecycle policy registered for a job type."""
    try:
        return _HANDLERS[job_type]
    except KeyError:
        raise ValueError(f"Unsupported job type: {job_type}") from None
