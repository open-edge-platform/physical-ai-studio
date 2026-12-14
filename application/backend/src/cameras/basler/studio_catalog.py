"""Studio catalog for Runtime's Basler camera."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from physicalai_studio_plugin import CameraCatalogDefinition, camera_payload_ui
from pydantic import BaseModel, ConfigDict, Field

from cameras._capture_probe import CaptureProbe, serial_from_fingerprint

if TYPE_CHECKING:
    from physicalai.capture import Camera
    from physicalai_studio_plugin import CameraCatalogRegistry, CatalogCamera
    from pydantic import JsonValue


class BaslerCameraPayload(BaseModel):
    """Configuration for BaslerCapture."""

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
                    },
                ],
                form_defaults={"fps": 30},
            ),
        )
    )

    serial_number: str | None = Field(None, description="Camera serial number")
    exposure: float | None = Field(None, ge=1, le=1000000, description="Exposure time in microseconds")
    gain: float | None = Field(None, ge=0, le=40, description="Camera gain in decibels")
    width: int | None = Field(None, ge=1, le=10000, description="Frame width in pixels")
    height: int | None = Field(None, ge=1, le=10000, description="Frame height in pixels")
    fps: int = Field(30, ge=1, le=1000, description="Frames per second")
    is_mono: bool = Field(False, description="Camera outputs monochrome (grayscale) images")


def build_camera(camera: CatalogCamera[BaslerCameraPayload]) -> Camera:
    """Build an unconnected Basler camera using its discovered serial."""
    from physicalai.capture import BaslerCamera

    payload = camera.payload
    return BaslerCamera(
        serial_number=serial_from_fingerprint(camera.fingerprint),
        width=payload.width,
        height=payload.height,
        fps=payload.fps,
    )


def register_physicalai_studio_plugin(registry: CameraCatalogRegistry) -> None:
    """Register Basler, preserving the legacy profile choices until Runtime can query them."""
    registry.register_camera(
        CameraCatalogDefinition(
            type="basler",
            display_name="Basler",
            camera_payload=BaslerCameraPayload,
            camera_builder=build_camera,
            probe=CaptureProbe("BaslerCamera", formats=((640, 480, 30), (768, 480, 30), (1920, 1200, 30))),
        )
    )
