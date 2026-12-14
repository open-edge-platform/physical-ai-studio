"""Keep the existing GenICam schema without advertising a nonexistent builder."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from cameras.catalog import HARDWARE_CAMERA_UI, CameraCatalogDefinition, CatalogRegistry


class GenicamCameraPayload(BaseModel):
    """Configuration for GenicamCapture."""

    model_config = ConfigDict(
        json_schema_extra={
            "x-physicalai-ui": [
                HARDWARE_CAMERA_UI[0],
                {"kind": "stream_profile", "fps_fallback": "first", "resolution_optional": True},
            ],
            "x-physicalai-form-defaults": {"fps": 30},
        }
    )

    serial_number: str | None = Field(None, description="Camera serial number")
    cti_files: list[str] = Field(default_factory=list, description="GenTL producer files")
    exposure: float | None = Field(None, ge=1, le=1000000, description="Exposure time in microseconds")
    gain: float | None = Field(None, ge=0, le=40, description="Camera gain in decibels")
    width: int | None = Field(None, ge=1, le=10000, description="Frame width in pixels")
    height: int | None = Field(None, ge=1, le=10000, description="Frame height in pixels")
    fps: int = Field(30, ge=1, le=240, description="Frames per second")
    x: int | None = Field(None, ge=0, description="Horizontal offset in pixels")
    y: int | None = Field(None, ge=0, description="Vertical offset in pixels")


def register_physicalai_studio_plugin(registry: CatalogRegistry) -> None:
    """Register schema metadata only; do not introduce GenICam hardware support."""
    registry.register_camera(
        CameraCatalogDefinition(
            type="genicam",
            display_name="GenICam Camera",
            camera_payload=GenicamCameraPayload,
        )
    )
