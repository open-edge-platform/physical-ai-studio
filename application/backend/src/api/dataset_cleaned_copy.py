import asyncio
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from fastapi import APIRouter, HTTPException, status

from api.dependencies import DatasetServiceDep, RuntimeSessionRegistryDep
from exceptions import ResourceInUseError, ResourceType
from internal_datasets.lerobot.cleaned_copy import write_cleaned_copy
from runtime_session.dataset import editing
from schemas import Dataset
from services import DatasetService
from services.dataset_review import discard_reviews, get_kept_frame_ranges

router = APIRouter(prefix="/api/dataset", tags=["Dataset"])


async def _require_no_active_training(dataset_id: UUID, dataset_service: DatasetService) -> None:
    if await dataset_service.has_active_training_job(dataset_id):
        raise ResourceInUseError(
            ResourceType.DATASET,
            dataset_id,
            message="A training job is active for this dataset. Wait for it to finish or create a separate copy.",
        )


@router.post("/{dataset_id}/cleaned-copy", status_code=status.HTTP_201_CREATED)
async def create_cleaned_copy(
    dataset_id: UUID,
    dataset_service: DatasetServiceDep,
    registry: RuntimeSessionRegistryDep,
    replace: bool = False,
) -> Dataset:
    """Apply approved trims to a new standalone dataset, or replace the source in place."""
    if holder := registry.holder_of_dataset(dataset_id):
        raise ResourceInUseError(ResourceType.DATASET, dataset_id, message=f"Unload the dataset in {holder} first.")
    with editing(dataset_id):
        source = await dataset_service.get_dataset_by_id(dataset_id)
        if replace:
            await _require_no_active_training(dataset_id, dataset_service)
        task = asyncio.create_task(_create_cleaned_copy(source, dataset_service, replace=replace))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # Keep the guard and DB session until encoding and registration finish, even on disconnect.
            await task
            raise


async def _create_cleaned_copy(source: Dataset, dataset_service: DatasetService, *, replace: bool) -> Dataset:
    source_path = Path(source.path)
    if not (source_path / "meta/info.json").is_file():
        raise HTTPException(status.HTTP_409_CONFLICT, "The dataset has no recorded episodes.")
    copy = (
        source
        if replace
        else Dataset(
            name=f"{source.name} (cleaned)",
            default_task=source.default_task,
            project_id=source.project_id,
            environment_id=source.environment_id,
        )
    )
    destination = Path(copy.path)
    with TemporaryDirectory(dir=destination.parent) as stage:
        staged = Path(stage) / destination.name

        def build() -> None:
            write_cleaned_copy(source_path, staged, get_kept_frame_ranges(source))

        try:
            await asyncio.to_thread(build)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            raise HTTPException(
                status.HTTP_409_CONFLICT, "The dataset or its approved ranges are unavailable."
            ) from exc
        if replace:
            # Re-check right before swapping in case a training job was queued while encoding ran.
            await _require_no_active_training(source.id, dataset_service)
            backup = Path(stage) / "backup"
            source_path.rename(backup)
            try:
                staged.rename(source_path)
            except Exception:
                backup.rename(source_path)
                raise
            discard_reviews(source)
            return source
        staged.rename(destination)
        try:
            return await dataset_service.create_dataset(copy)
        except Exception:
            shutil.rmtree(destination)
            raise
