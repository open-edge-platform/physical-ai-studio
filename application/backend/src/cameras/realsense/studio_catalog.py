"""Studio catalog for Runtime's RealSense camera."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast

from physicalai_studio_plugin import CameraCatalogDefinition, camera_payload_ui
from pydantic import BaseModel, ConfigDict, Field

from cameras._capture_probe import CaptureProbe, serial_from_fingerprint

if TYPE_CHECKING:
    from physicalai.capture import Camera
    from physicalai_studio_plugin import CameraCatalogRegistry, CatalogCamera
    from pydantic import JsonValue


class RealsenseCameraPayload(BaseModel):
    """Configuration for RealsenseCapture."""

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

    width: int = Field(640, ge=424, le=1920, description="Frame width in pixels")
    height: int = Field(480, ge=240, le=1080, description="Frame height in pixels")
    fps: int = Field(30, ge=6, le=90, description="Frames per second")
    depth_range_min: float = Field(0.3, ge=0.1, le=5.0, description="Minimum depth detection range in meters")
    depth_range_max: float = Field(3.0, ge=1.0, le=10.0, description="Maximum depth detection range in meters")
    output_type: Literal["color", "depth", "both"] = Field("color", description="Type of output frames")


def build_camera(camera: CatalogCamera[RealsenseCameraPayload]) -> Camera:
    """Build an unconnected RealSense camera using its discovered serial."""
    from physicalai.capture import RealSenseCamera

    payload = camera.payload
    return RealSenseCamera(
        serial_number=serial_from_fingerprint(camera.fingerprint),
        width=payload.width,
        height=payload.height,
        fps=payload.fps,
        enable_depth=payload.output_type in {"depth", "both"},
    )


def register_physicalai_studio_plugin(registry: CameraCatalogRegistry) -> None:
    """Register the existing RealSense type."""
    registry.register_camera(
        CameraCatalogDefinition(
            type="realsense",
            display_name="Realsense",
            camera_payload=RealsenseCameraPayload,
            camera_builder=build_camera,
            probe=CaptureProbe("RealSenseCamera"),
        )
    )
