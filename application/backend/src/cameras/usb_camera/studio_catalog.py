"""Studio catalog for Runtime's UVC camera; registration does not load its SDK."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from physicalai_studio_plugin import CameraCatalogDefinition, camera_payload_ui
from pydantic import BaseModel, ConfigDict, Field

from cameras._capture_probe import CaptureProbe

if TYPE_CHECKING:
    from physicalai.capture import Camera
    from physicalai_studio_plugin import CameraCatalogRegistry, CatalogCamera
    from pydantic import JsonValue


class USBCameraPayload(BaseModel):
    """Configuration for WebcamCaptureNokhwa."""

    model_config = ConfigDict(
        json_schema_extra=cast(
            "dict[str, JsonValue]",
            camera_payload_ui(
                [
                    {"kind": "camera_device"},
                    {"kind": "stream_profile", "bind": {"width": "width", "height": "height", "fps": "fps"}},
                ]
            ),
        )
    )

    width: int = Field(..., ge=160, le=4096, description="Frame width in pixels")
    height: int = Field(..., ge=120, le=2160, description="Frame height in pixels")
    fps: int = Field(..., ge=1, le=120, description="Frames per second")
    exposure: int | None = Field(None, ge=-13, le=-1, description="Manual exposure value (-13 to -1)")
    gain: int | None = Field(None, ge=0, le=255, description="Camera gain (0-255)")


def build_camera(camera: CatalogCamera[USBCameraPayload]) -> Camera:
    """Build an unconnected UVC camera with the existing capture settings."""
    from physicalai.capture import UVCCamera

    payload = camera.payload
    # Runtime UVC discovery emits flat string/integer fingerprints.
    fingerprint = cast("dict[str, int | str]", camera.fingerprint)
    return UVCCamera(device=fingerprint, width=payload.width, height=payload.height, fps=payload.fps)


def register_physicalai_studio_plugin(registry: CameraCatalogRegistry) -> None:
    """Register the persisted USB camera type."""
    registry.register_camera(
        CameraCatalogDefinition(
            type="usb_camera",
            display_name="USB Camera",
            camera_payload=USBCameraPayload,
            camera_builder=build_camera,
            probe=CaptureProbe("UVCCamera"),
        )
    )
