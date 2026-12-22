from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status

from api.dependencies import CameraClaimRegistryDep, get_camera_service
from cameras.registry import camera_payload
from exceptions import RecordingLockError
from plugins.catalog_registry import get_camera_catalog_registry
from schemas.project_camera import Camera, DynamicCamera
from services import ProjectCameraService
from services.camera_claims import CameraClaimRegistry

router = APIRouter(prefix="/api/projects/{project_id}/cameras", tags=["Project Cameras"])

ProjectID = UUID


def _validate_catalog_camera(camera: Camera) -> Camera:
    if camera.driver == "simulation":
        return camera
    definition = get_camera_catalog_registry().get_definition(camera.driver)
    if (
        definition is None
        or definition.camera_payload is None
        or (isinstance(camera, DynamicCamera) and definition.camera_builder is None)
    ):
        raise HTTPException(status_code=422, detail=f"Camera type {camera.driver!r} is unavailable")
    payload = definition.camera_payload.model_validate(camera_payload(camera))
    return (
        camera.model_copy(update={"payload": {**camera.payload, **payload.model_dump(mode="json")}})
        if isinstance(camera, DynamicCamera)
        else camera
    )


def _require_fingerprint(fingerprint: dict[str, Any] | None) -> dict[str, Any]:
    if not fingerprint:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="Camera must be reselected")
    return fingerprint


def _ensure_not_claimed(fingerprint: dict[str, Any] | None, claims: CameraClaimRegistry) -> None:
    if fingerprint is None:
        return
    holder = claims.holder_of(fingerprint)
    if holder is not None:
        raise RecordingLockError(f"Camera is in use by project {holder.project_name!r}.")


@router.get("")
async def list_project_cameras(
    project_id: ProjectID,
    camera_service: Annotated[ProjectCameraService, Depends(get_camera_service)],
) -> list[Camera]:
    """Fetch all cameras."""
    return await camera_service.get_camera_list(project_id)


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_project_camera(
    project_id: ProjectID,
    camera: Camera,
    camera_service: Annotated[ProjectCameraService, Depends(get_camera_service)],
) -> Camera:
    """Create a new camera."""
    camera = _validate_catalog_camera(camera)
    _require_fingerprint(camera.fingerprint)
    return await camera_service.create_camera(project_id, camera)


@router.get("/{camera_id}")
async def get_project_camera(
    project_id: ProjectID,
    camera_id: UUID,
    camera_service: Annotated[ProjectCameraService, Depends(get_camera_service)],
) -> Camera:
    """Get camera by id."""
    return await camera_service.get_camera_by_id(project_id, camera_id)


@router.put("/{camera_id}")
async def update_project_camera(
    project_id: ProjectID,
    camera_id: UUID,
    camera_service: Annotated[ProjectCameraService, Depends(get_camera_service)],
    camera: Camera,
    claims: CameraClaimRegistryDep,
) -> Camera:
    """Set camera."""
    camera = _validate_catalog_camera(camera)
    existing = await camera_service.get_camera_by_id(project_id, camera_id)
    _ensure_not_claimed(existing.fingerprint, claims)
    _ensure_not_claimed(_require_fingerprint(camera.fingerprint), claims)
    camera_with_id = camera.model_copy(update={"id": camera_id})

    return await camera_service.update_camera(
        project_id,
        camera_with_id,
    )


@router.delete("/{camera_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_project_camera(
    project_id: ProjectID,
    camera_id: UUID,
    camera_service: Annotated[ProjectCameraService, Depends(get_camera_service)],
    claims: CameraClaimRegistryDep,
) -> None:
    """Delete a camera."""
    existing = await camera_service.get_camera_by_id(project_id, camera_id)
    _ensure_not_claimed(existing.fingerprint, claims)
    await camera_service.delete_camera(project_id, camera_id)
