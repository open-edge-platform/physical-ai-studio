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
from services.dataset_review import get_kept_frame_ranges

router = APIRouter(prefix="/api/dataset", tags=["Dataset"])


@router.post("/{dataset_id}/cleaned-copy", status_code=status.HTTP_201_CREATED)
async def create_cleaned_copy(
    dataset_id: UUID,
    dataset_service: DatasetServiceDep,
    registry: RuntimeSessionRegistryDep,
) -> Dataset:
    """Create a standalone dataset using the source's approved trims; leave the source untouched."""
    if holder := registry.holder_of_dataset(dataset_id):
        raise ResourceInUseError(ResourceType.DATASET, dataset_id, message=f"Unload the dataset in {holder} first.")
    with editing(dataset_id):
        source = await dataset_service.get_dataset_by_id(dataset_id)
        task = asyncio.create_task(_create_cleaned_copy(source, dataset_service))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # Keep the guard and DB session until encoding and registration finish, even on disconnect.
            await task
            raise


async def _create_cleaned_copy(source: Dataset, dataset_service: DatasetService) -> Dataset:
    copy = Dataset(
        name=f"{source.name} (cleaned)",
        default_task=source.default_task,
        project_id=source.project_id,
        environment_id=source.environment_id,
    )
    destination = Path(copy.path)
    if not (Path(source.path) / "meta/info.json").is_file():
        raise HTTPException(status.HTTP_409_CONFLICT, "The dataset has no recorded episodes.")
    with TemporaryDirectory(dir=destination.parent) as stage:
        staged = Path(stage) / destination.name

        def build() -> None:
            write_cleaned_copy(Path(source.path), staged, get_kept_frame_ranges(source))

        try:
            await asyncio.to_thread(build)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            raise HTTPException(
                status.HTTP_409_CONFLICT, "The dataset or its approved ranges are unavailable."
            ) from exc
        staged.rename(destination)
        try:
            return await dataset_service.create_dataset(copy)
        except Exception:
            shutil.rmtree(destination)
            raise
