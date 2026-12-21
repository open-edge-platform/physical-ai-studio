from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert

from db.schema import DatasetRecordingEnvironmentDB
from exceptions import ResourceAlreadyExistsError
from schemas.dataset import RecordingEnvironment

if TYPE_CHECKING:
    from uuid import UUID

    from sqlalchemy.ext.asyncio import AsyncSession

    from schemas.dataset import RecordingEnvironmentCreate


class RecordingEnvironmentService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def list_for_dataset(self, dataset_id: UUID) -> list[RecordingEnvironment]:
        """List associations in creation order."""
        table = DatasetRecordingEnvironmentDB
        rows = await self.session.scalars(
            select(table).where(table.dataset_id == str(dataset_id)).order_by(table.created_at, table.id)
        )
        return [RecordingEnvironment.model_validate(row) for row in rows]

    async def create(self, dataset_id: UUID, payload: RecordingEnvironmentCreate) -> RecordingEnvironment:
        """Associate an environment, rejecting only duplicate pairs as conflicts."""
        table = DatasetRecordingEnvironmentDB
        row = await self.session.scalar(
            insert(table)
            .values(
                dataset_id=str(dataset_id),
                environment_id=str(payload.environment_id),
                mappings=payload.model_dump(mode="json", include={"camera_mappings"}),
            )
            .on_conflict_do_nothing(index_elements=[table.dataset_id, table.environment_id])
            .returning(table)
        )
        if row is None:
            raise ResourceAlreadyExistsError(
                "Recording environment", "This environment is already assigned to the dataset."
            )
        association = RecordingEnvironment.model_validate(row)
        await self.session.commit()
        return association
