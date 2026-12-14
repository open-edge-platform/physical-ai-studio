"""Schema-driven camera forms, backed by Studio's internal catalog."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException
from physicalai_studio_plugin import CameraCatalogDefinition
from pydantic import BaseModel

from cameras.registry import CameraCatalogRegistry, get_camera_catalog_registry
from schemas.camera import Camera, CameraProfile, SupportedCameraFormat

router = APIRouter(prefix="/api/cameras/catalog", tags=["Camera Catalog"])
RegistryDep = Annotated[CameraCatalogRegistry, Depends(get_camera_catalog_registry)]


class CameraCatalogEntry(BaseModel):
    type: str
    display_name: str
    configurable: bool
    discoverable: bool


def _definition(registry: CameraCatalogRegistry, camera_type: str) -> CameraCatalogDefinition[Any]:
    definition = registry.get_definition(camera_type)
    if definition is None:
        raise HTTPException(status_code=404, detail=f"Camera type {camera_type!r} is unavailable")
    return definition


@router.get("")
async def list_catalog(registry: RegistryDep) -> list[CameraCatalogEntry]:
    """List supported and unavailable camera definitions without opening hardware."""
    return [
        CameraCatalogEntry(
            type=d.type,
            display_name=d.display_name,
            configurable=d.camera_builder is not None and d.camera_payload is not None,
            discoverable=d.probe is not None,
        )
        for d in registry.list_definitions()
    ]


@router.get("/{camera_type}/schema")
async def get_schema(camera_type: str, registry: RegistryDep) -> dict[str, Any]:
    """Return the payload's authoritative Pydantic JSON schema."""
    payload = _definition(registry, camera_type).camera_payload
    if payload is None:
        raise HTTPException(status_code=404, detail="Camera type has no payload schema")
    return payload.model_json_schema()


@router.get("/{camera_type}/discover")
async def discover(camera_type: str, registry: RegistryDep, all: bool = False) -> list[Camera]:
    """Discover only the selected driver, without probing unrelated SDKs."""
    definition = _definition(registry, camera_type)
    if definition.probe is None:
        return []
    return [
        Camera(
            name=device.hardware_name,
            fingerprint=device.fingerprint,
            driver=camera_type,
            default_stream_profile=CameraProfile(width=640, height=480, fps=30),
        )
        for device in await definition.probe.discover(only_usable=not all)
    ]


@router.get("/{camera_type}/formats")
async def formats(camera_type: str, fingerprint: str, registry: RegistryDep) -> list[SupportedCameraFormat]:
    """Group probe profiles into the existing width/height/FPS response."""
    import json

    definition = _definition(registry, camera_type)
    try:
        identity = json.loads(fingerprint)
    except ValueError as error:
        raise HTTPException(status_code=422, detail="Camera fingerprint must be valid JSON") from error
    if not isinstance(identity, dict) or not identity:
        raise HTTPException(status_code=422, detail="Camera fingerprint must be a non-empty JSON object")
    if definition.probe is None:
        return []
    grouped: dict[tuple[int, int], set[int]] = {}
    for profile in await definition.probe.query_formats(identity):
        grouped.setdefault((profile.width, profile.height), set()).add(profile.fps)
    return [
        SupportedCameraFormat(width=width, height=height, fps=sorted(rates))
        for (width, height), rates in sorted(grouped.items())
    ]
