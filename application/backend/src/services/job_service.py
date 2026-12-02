import datetime
import json
from collections.abc import Callable
from enum import Enum, auto
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from db.schema import JobDB
from exceptions import (
    DuplicateJobException,
    InvalidJobStateError,
    ResourceInUseError,
    ResourceNotFoundError,
    ResourceType,
)
from repositories import JobRepository
from schemas import Job
from schemas.aws_auth import AwsAuthenticationIssue
from schemas.base_job import JobStatus, JobType
from schemas.job import (
    JobPayload,
    RemoteJobId,
    RemoteTrainJobPayload,
    TrainJob,
    TrainJobPayload,
    TrainJobRequestAdapter,
    remote_job_reference,
)
from services.job_handlers import check_cloud_stop_policy, get_job_handler
from services.remote_trainer_service import RemoteTrainerService
from services.training_targets import get_training_target_handler


class _Unset(Enum):
    VALUE = auto()


class JobService:
    def __init__(
        self,
        session: AsyncSession,
        remote_trainer_service: RemoteTrainerService | None = None,
    ) -> None:
        self.session = session
        self.repo = JobRepository(session)
        self.remote_trainer_service = remote_trainer_service

    async def create_job(self, job: Job) -> Job:
        return await self.repo.save(job)

    async def get_job_list(self, extra_filters: dict | None = None) -> list[Job]:
        return await self.repo.get_all(extra_filters=extra_filters)

    async def get_job_by_id(self, job_id: UUID) -> Job:
        job = await self.repo.get_by_id(job_id)
        if job is None:
            raise ResourceNotFoundError(ResourceType.JOB, str(job_id))
        return job

    async def get_jobs_by_ids(self, job_ids: list[UUID]) -> list[Job]:
        """Fetch multiple jobs by id in a single query."""
        if not job_ids:
            return []

        return await self.repo.get_all(expressions=[JobDB.id.in_([str(job_id) for job_id in job_ids])])

    async def submit_train_job(self, payload: TrainJobPayload) -> Job:
        """Validate and persist a training job with its execution target pinned."""
        payload = TrainJobRequestAdapter.validate_python(payload.model_dump())
        trainer_id = payload.remote_trainer_id if isinstance(payload, RemoteTrainJobPayload) else None
        async with RemoteTrainerService.allow_job_submission(trainer_id):
            handler = get_training_target_handler(payload, self.session, self.remote_trainer_service)
            payload = await handler.prepare(payload)

            if await self.repo.is_job_duplicate(project_id=payload.project_id, payload=payload):
                raise DuplicateJobException

            try:
                job = TrainJob(
                    project_id=payload.project_id,
                    payload=payload,
                    message="Training job submitted",
                )
                return await self.repo.save(job)
            except IntegrityError:
                raise ResourceNotFoundError(resource_type=ResourceType.PROJECT, resource_id=payload.project_id)

    async def get_pending_train_job(self) -> Job | None:
        return await self.repo.get_pending_job_by_type(JobType.TRAINING)

    async def get_pending_jobs(self, job_type: JobType | None = None) -> list[Job]:
        """Return queued jobs in submission order; handlers determine runnable eligibility."""
        return await self.repo.get_pending_jobs(job_type)

    async def claim_pending_job(self, job_id: UUID, job_type: JobType) -> Job | None:
        """Claim an assigned job unless a queued cancellation won the race."""
        return await get_job_handler(job_type).claim(job_id, self)

    async def cancel_pending_job(self, job_id: UUID, job_type: JobType) -> Job | None:
        """Cancel an unclaimed job without overwriting a worker's claim."""
        return await get_job_handler(job_type).cancel_pending(job_id, self)

    async def update_remote_job_state(
        self,
        job_id: UUID,
        *,
        authentication_issue: AwsAuthenticationIssue | _Unset | None = _Unset.VALUE,
        cancel_requested: bool | None = None,
        remote_job_id: RemoteJobId | None = None,
        snapshot_id: UUID | None = None,
    ) -> Job:
        """Update worker-owned state without overwriting a concurrent cancellation request."""
        job = await self.get_job_by_id(job_id)
        if not isinstance(job.payload, RemoteTrainJobPayload):
            raise ValueError("Remote state requires a remote training job")
        values: list = []
        if authentication_issue is not _Unset.VALUE:
            values.extend(
                [
                    "$.authentication_issue",
                    func.json(authentication_issue.model_dump_json() if authentication_issue else "null"),
                ]
            )
        if cancel_requested is not None:
            values.extend(["$.cancel_requested", func.json(json.dumps(cancel_requested))])
        if remote_job_id is not None:
            reference = remote_job_reference(remote_job_id, job.payload.remote_trainer_url)
            values.extend(["$.remote_job_id", func.json(reference.model_dump_json())])
        if snapshot_id is not None:
            values.extend(["$.snapshot_id", str(snapshot_id)])
        if not values:
            return job
        await self.session.execute(
            update(JobDB).where(JobDB.id == str(job_id)).values(payload=func.json_set(JobDB.payload, *values)),
            execution_options={"synchronize_session": False},
        )
        await self.session.commit()
        self.session.expire_all()
        return await self.get_job_by_id(job_id)

    async def claim_pending_train_job(self, job_id: UUID) -> Job | None:
        """Claim a training job before preparation unless it has already been canceled."""
        return await self.claim_pending_job(job_id, JobType.TRAINING)

    async def cancel_pending_train_job(self, job_id: UUID) -> Job | None:
        """Cancel unclaimed jobs unless a persisted remote execution needs worker cancellation."""
        return await self.cancel_pending_job(job_id, JobType.TRAINING)

    async def keep_checkpoints_requested(self, job_id: UUID) -> bool:
        """Read the worker control flag, independent of streamed progress updates."""
        return bool(
            await self.session.scalar(
                select(func.json_extract(JobDB.payload, "$.keep_checkpoints_requested")).where(JobDB.id == str(job_id))
            )
        )

    async def interrupt_job(
        self, job_id: UUID, signal_cancel: Callable[[UUID], None], *, keep_checkpoints: bool = False
    ) -> Job | None:
        """Request interruption through the job's policy, never fake worker cancellation."""
        job = await self.get_job_by_id(job_id)
        if keep_checkpoints:
            check_cloud_stop_policy(job.payload)
            updated = await self.repo.update_job_if_status(
                job_id,
                JobType.TRAINING,
                JobStatus.RUNNING,
                {"payload": func.json_set(JobDB.payload, "$.keep_checkpoints_requested", func.json("true"))},
            )
            if updated is None:
                raise InvalidJobStateError("Checkpoints can only be kept when stopping a running training job")
            return updated
        if job.status == JobStatus.CANCELED:
            return job
        if job.status in {JobStatus.COMPLETED, JobStatus.FAILED}:
            raise InvalidJobStateError("Cannot stop a finished job")
        return await get_job_handler(job.type).interrupt(job, self, signal_cancel)

    async def update_job_payload(
        self,
        job_id: UUID,
        payload: JobPayload,
        *,
        status: JobStatus | None = None,
        message: str | None = None,
        progress: int | None = None,
        extra_info: dict | None = None,
    ) -> Job:
        job = await self.repo.get_by_id(job_id)
        if job is None:
            raise ResourceNotFoundError(ResourceType.JOB, resource_id=job_id)

        updates: dict = {"payload": payload.model_dump(mode="json")}
        if status is not None:
            updates["status"] = status
        if message is not None:
            updates["message"] = message
        if progress is not None:
            updates["progress"] = progress
        if extra_info is not None:
            updates["extra_info"] = extra_info
        if status in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELED}:
            updates["end_time"] = datetime.datetime.now(tz=datetime.UTC)

        return await self.repo.update(job, updates)

    async def update_job_status(
        self,
        job_id: UUID,
        status: JobStatus,
        message: str | None = None,
        progress: int | None = None,
        extra_info: dict | None = None,
    ) -> Job:
        job = await self.repo.get_by_id(job_id)
        if job is None:
            raise ResourceNotFoundError(ResourceType.JOB, resource_id=job_id)
        updates: dict = {"status": status}
        if message is not None:
            updates["message"] = message
        progress_ = 100 if status is JobStatus.COMPLETED else progress
        if progress_ is not None:
            updates["progress"] = progress_
        if extra_info is not None:
            updates["extra_info"] = extra_info
        if status in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELED}:
            updates["end_time"] = datetime.datetime.now(tz=datetime.UTC)
        await self.session.execute(
            update(JobDB).where(JobDB.id == str(job_id)).values(**updates),
            execution_options={"synchronize_session": False},
        )
        await self.session.commit()
        self.session.expire_all()
        return await self.get_job_by_id(job_id)

    async def mark_training_started(self, job_id: UUID, *, snapshot_id: UUID | None) -> None:
        """Record training startup without overwriting concurrent requests in the payload."""
        values: dict = {
            "status": JobStatus.RUNNING,
            "message": "Training started",
            "start_time": func.coalesce(JobDB.start_time, datetime.datetime.now(tz=datetime.UTC)),
        }
        if snapshot_id is not None:
            values["payload"] = func.json_set(JobDB.payload, "$.snapshot_id", str(snapshot_id))
        result = await self.session.execute(
            update(JobDB).where(JobDB.id == str(job_id)).values(**values).returning(JobDB.id)
        )
        if result.scalar_one_or_none() is None:
            raise ResourceNotFoundError(ResourceType.JOB, resource_id=job_id)
        await self.session.commit()

    async def delete_job(self, job_id: UUID) -> None:
        job: Job | None = await self.repo.get_by_id(job_id)
        if job is None:
            raise ResourceNotFoundError(ResourceType.JOB, str(job_id))

        if job.status not in {JobStatus.FAILED, JobStatus.CANCELED}:
            raise ResourceInUseError(ResourceType.JOB, str(job_id))

        await self.repo.delete_by_id(job_id)
