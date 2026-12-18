from typing import Annotated

from fastapi import APIRouter, Query
from loguru import logger

from api.camera_catalog import RegistryDep, discover_cameras
from schemas import Camera

router = APIRouter(prefix="/api/hardware", tags=["Hardware"])


@router.get("/cameras")
async def get_cameras(
    registry: RegistryDep,
    all: Annotated[bool, Query(description="Include cameras in use by other processes")] = False,
) -> list[Camera]:
    """Get all cameras.

    When `all=true`, cameras currently in use by another process are also included.
    """
    cameras: list[Camera] = []
    for definition in registry.list_definitions():
        try:
            cameras.extend(await discover_cameras(definition, only_usable=not all))
        except Exception as error:
            # A failing SDK must not hide the cameras found by other probes.
            logger.warning("Camera discovery failed for {}: {}", definition.type, error)
    return cameras
