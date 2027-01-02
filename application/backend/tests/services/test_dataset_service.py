from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from db.schema import Base, DatasetDB, JobDB, ModelDB, ProjectDB, SnapshotDB
from exceptions import ResourceInUseError
from schemas.base_job import JobStatus, JobType
from schemas.dataset import Dataset
from services.dataset_service import DatasetService


def _make_dataset() -> Dataset:
    return Dataset.model_validate(
        {
            "id": uuid4(),
            "name": "Dataset 1",
            "default_task": "Task",
            "project_id": uuid4(),
        }
    )


def _service_with_dataset(dataset: Dataset) -> DatasetService:
    session = MagicMock(spec=AsyncSession)
    session.execute = AsyncMock()
    session.scalar = AsyncMock(return_value=None)
    with patch("services.dataset_service.DatasetRepository"):
        service = DatasetService(session)
    service.repo = AsyncMock()
    service.repo.get_by_id.return_value = dataset
    service.repo.delete_by_id.return_value = None
    return service


@pytest.mark.parametrize("default_task", [None, "Sort blocks", ""])
async def test_update_dataset_saves_default_task_only_when_supplied(default_task: str | None) -> None:
    dataset = _make_dataset()
    service = _service_with_dataset(dataset)
    updates = {"name": "New name"}
    if default_task is not None:
        updates["default_task"] = default_task

    await service.update_dataset(dataset.id, "New name", default_task=default_task)

    service.repo.update.assert_awaited_once_with(dataset, updates)


async def test_delete_dataset_remove_files_missing_dir_does_not_raise(tmp_path) -> None:
    dataset = _make_dataset()
    service = _service_with_dataset(dataset)

    with patch("schemas.dataset.get_settings") as mock_settings:
        mock_settings.return_value.datasets_dir = tmp_path
        assert not (tmp_path / str(dataset.id)).exists()

        await service.delete_dataset(dataset_id=dataset.id, remove_files=True)

    service.repo.delete_by_id.assert_awaited_once_with(dataset.id)


async def test_delete_dataset_remove_files_deletes_existing_dir(tmp_path) -> None:
    dataset = _make_dataset()
    service = _service_with_dataset(dataset)

    with patch("schemas.dataset.get_settings") as mock_settings:
        mock_settings.return_value.datasets_dir = tmp_path
        dataset_dir = tmp_path / str(dataset.id)

        dataset_dir.mkdir(parents=True)
        (dataset_dir / "episode_0.parquet").write_text("data")

        await service.delete_dataset(dataset_id=dataset.id, remove_files=True)

        assert not dataset_dir.exists()


@pytest.mark.anyio
async def test_delete_dataset_keeps_models_and_snapshots(tmp_path) -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_foreign_keys(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        project_id, dataset_id, snapshot_id, model_id = uuid4(), uuid4(), uuid4(), uuid4()
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            session.add(ProjectDB(id=str(project_id), name="Project"))
            await session.commit()
            session.add(
                DatasetDB(
                    id=str(dataset_id),
                    name="Dataset",
                    path=str(tmp_path / "dataset"),
                    project_id=str(project_id),
                    default_task="",
                )
            )
            session.add(SnapshotDB(id=str(snapshot_id), path=str(tmp_path / "snapshot"), dataset_id=str(dataset_id)))
            await session.commit()
            session.add(
                ModelDB(
                    id=str(model_id),
                    name="Model",
                    path=str(tmp_path / "model"),
                    policy="act",
                    properties={},
                    project_id=str(project_id),
                    dataset_id=str(dataset_id),
                    snapshot_id=str(snapshot_id),
                )
            )
            await session.commit()

            await DatasetService(session).delete_dataset(dataset_id=dataset_id, remove_files=True)
            session.expunge_all()

            assert await session.get(DatasetDB, str(dataset_id)) is None
            model = await session.get(ModelDB, str(model_id))
            assert model is not None
            assert model.dataset_id is None
            assert model.snapshot_id == str(snapshot_id)
            snapshot = await session.get(SnapshotDB, str(snapshot_id))
            assert snapshot is not None
            assert snapshot.dataset_id is None
    finally:
        await engine.dispose()


@pytest.mark.anyio
@pytest.mark.parametrize("status", [JobStatus.PENDING, JobStatus.RUNNING])
async def test_delete_dataset_rejected_while_training_job_is_active(tmp_path, status: JobStatus) -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

        project_id, dataset_id, job_id = uuid4(), uuid4(), uuid4()
        async with async_sessionmaker(engine, expire_on_commit=False)() as session:
            session.add(ProjectDB(id=str(project_id), name="Project"))
            await session.commit()
            session.add(
                DatasetDB(
                    id=str(dataset_id),
                    name="Dataset",
                    path=str(tmp_path / "dataset"),
                    project_id=str(project_id),
                    default_task="",
                )
            )
            session.add(
                JobDB(
                    id=str(job_id),
                    project_id=str(project_id),
                    type=JobType.TRAINING,
                    progress=0,
                    status=status,
                    message="Training",
                    payload={"dataset_id": str(dataset_id)},
                )
            )
            await session.commit()

            with pytest.raises(ResourceInUseError, match="active training job"):
                await DatasetService(session).delete_dataset(dataset_id=dataset_id)

            assert await session.get(DatasetDB, str(dataset_id)) is not None
    finally:
        await engine.dispose()
