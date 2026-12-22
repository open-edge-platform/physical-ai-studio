"""Schema-driven camera forms, backed by installed camera catalog plugins."""

import json
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException
from physicalai_studio_plugin import CameraCatalogDefinition
from pydantic import BaseModel

from cameras.registry import CameraCatalogRegistry
from plugins.catalog_registry import get_camera_catalog_registry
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
    definitions = sorted(
        registry.list_definitions(),
        key=lambda definition: (definition.probe is None, definition.display_name.lower(), definition.type),
    )
    return [
        CameraCatalogEntry(
            type=d.type,
            display_name=d.display_name,
            configurable=d.camera_builder is not None and d.camera_payload is not None,
            discoverable=d.probe is not None,
        )
        for d in definitions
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
    return await discover_cameras(_definition(registry, camera_type), only_usable=not all)


async def discover_cameras(definition: CameraCatalogDefinition[Any], *, only_usable: bool) -> list[Camera]:
    """Convert a catalog probe's devices into Studio hardware camera models."""
    if definition.probe is None:
        return []
    return [
        Camera(
            name=device.hardware_name,
            fingerprint=device.fingerprint,
            driver=definition.type,
            default_stream_profile=CameraProfile(width=640, height=480, fps=30),
        )
        for device in await definition.probe.discover(only_usable=only_usable)
        if device.fingerprint
    ]


@router.get("/{camera_type}/formats")
async def formats(camera_type: str, fingerprint: str, registry: RegistryDep) -> list[SupportedCameraFormat]:
    """Group probe profiles into the existing width/height/FPS response."""
    return await query_camera_formats(registry, camera_type, fingerprint)


async def query_camera_formats(
    registry: CameraCatalogRegistry, camera_type: str, fingerprint: str
) -> list[SupportedCameraFormat]:
    """Validate the device fingerprint and return the camera probe's formats."""
    try:
        identity = json.loads(fingerprint)
    except ValueError as error:
        raise HTTPException(status_code=422, detail="Camera fingerprint must be valid JSON") from error
    if not isinstance(identity, dict) or not identity:
        raise HTTPException(status_code=422, detail="Camera fingerprint must be a non-empty JSON object")
    definition = _definition(registry, camera_type)
    if definition.probe is None:
        return []
    try:
        profiles = await definition.probe.query_formats(identity)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    grouped: dict[tuple[int, int], set[int]] = {}
    for profile in profiles:
        grouped.setdefault((profile.width, profile.height), set()).add(profile.fps)
    return [
        SupportedCameraFormat(width=width, height=height, fps=sorted(rates))
        for (width, height), rates in sorted(grouped.items())
    ]
