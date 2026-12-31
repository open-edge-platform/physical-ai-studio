import shutil
from pathlib import Path
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from db.schema import JobDB, ModelDB, SnapshotDB
from exceptions import ResourceInUseError, ResourceNotFoundError, ResourceType
from repositories import DatasetRepository
from schemas import Dataset
from schemas.base_job import JobStatus, JobType


class DatasetService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.repo = DatasetRepository(session)

    async def get_dataset_list(self) -> list[Dataset]:
        return await self.repo.get_all()

    async def get_dataset_by_id(self, dataset_id: UUID) -> Dataset:
        dataset = await self.repo.get_by_id(dataset_id)
        if dataset is None:
            raise ResourceNotFoundError(ResourceType.DATASET, str(dataset_id))
        return dataset

    async def create_dataset(self, dataset: Dataset) -> Dataset:
        return await self.repo.save(dataset)

    async def update_dataset(self, dataset_id: UUID, name: str, *, default_task: str | None = None) -> Dataset:
        dataset = await self.get_dataset_by_id(dataset_id)
        updates = {"name": name}
        if default_task is not None:
            updates["default_task"] = default_task
        return await self.repo.update(dataset, updates)

    async def delete_dataset(self, dataset_id: UUID, remove_files: bool = False) -> None:
        dataset = await self.repo.get_by_id(dataset_id)
        if dataset is None:
            raise ResourceNotFoundError(ResourceType.DATASET, str(dataset_id))

        active_training_job = await self.session.scalar(
            select(JobDB.id)
            .where(
                JobDB.type == JobType.TRAINING,
                JobDB.status.in_((JobStatus.PENDING, JobStatus.RUNNING)),
                func.json_extract(JobDB.payload, "$.dataset_id") == str(dataset_id),
            )
            .limit(1)
        )
        if active_training_job is not None:
            raise ResourceInUseError(
                ResourceType.DATASET,
                str(dataset_id),
                message=(
                    f"Dataset {dataset.name!r} is used by an active training job. "
                    "Wait for it to finish, then try again."
                ),
            )

        # Keep models and their snapshots when their source dataset is removed.
        await self.session.execute(update(ModelDB).where(ModelDB.dataset_id == str(dataset_id)).values(dataset_id=None))
        await self.session.execute(
            update(SnapshotDB).where(SnapshotDB.dataset_id == str(dataset_id)).values(dataset_id=None)
        )
        await self.repo.delete_by_id(dataset_id)

        if remove_files:
            shutil.rmtree(Path(dataset.path).expanduser(), ignore_errors=True)
