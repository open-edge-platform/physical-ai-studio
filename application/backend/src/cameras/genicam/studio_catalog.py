"""Keep the existing GenICam schema without advertising a nonexistent builder."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from physicalai_studio_plugin import CameraCatalogDefinition, camera_payload_ui
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from physicalai_studio_plugin import CameraCatalogRegistry
    from pydantic import JsonValue


class GenicamCameraPayload(BaseModel):
    """Configuration for GenicamCapture."""

    model_config = ConfigDict(
        json_schema_extra=cast(
            "dict[str, JsonValue]",
            camera_payload_ui(
                [
                    {"kind": "camera_device"},
                    {
                        "kind": "stream_profile",
                        "bind": {"width": "width", "height": "height", "fps": "fps"},
                        "fps_fallback": "first",
                        "resolution_optional": True,
                    },
                ],
                form_defaults={"fps": 30},
            ),
        )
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


def register_physicalai_studio_plugin(registry: CameraCatalogRegistry) -> None:
    """Register schema metadata only; do not introduce GenICam hardware support."""
    registry.register_camera(
        CameraCatalogDefinition(
            type="genicam",
            display_name="GenICam Camera",
            camera_payload=GenicamCameraPayload,
        )
    )
