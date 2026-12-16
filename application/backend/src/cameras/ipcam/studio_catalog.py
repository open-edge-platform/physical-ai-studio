"""Studio catalog for manually configured Runtime IP streams."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from physicalai_studio_plugin import CameraCatalogDefinition, camera_payload_ui
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from physicalai.capture import Camera
    from physicalai_studio_plugin import CameraCatalogRegistry, CatalogCamera
    from pydantic import JsonValue


class IPCameraPayload(BaseModel):
    """Configuration for IPCameraCapture."""

    model_config = ConfigDict(
        json_schema_extra=cast(
            "dict[str, JsonValue]",
            camera_payload_ui(
                [{"kind": "field", "name": "url", "fingerprint_key": "url"}],
                form_defaults={"width": 640, "height": 480, "fps": 30, "url": ""},
            ),
        )
    )

    url: str = Field(..., title="Stream URL", description="RTSP or HTTP stream URL")
    width: int | None = Field(None, ge=160, le=4096, description="Frame width in pixels (if supported)")
    height: int | None = Field(None, ge=120, le=2160, description="Frame height in pixels (if supported)")
    fps: int = Field(25, ge=1, le=60, description="Expected frame rate")


def build_camera(camera: CatalogCamera[IPCameraPayload]) -> Camera:
    """Build an unconnected IP stream, including resolved simulation cameras."""
    from physicalai.capture import IPCamera

    payload = camera.payload
    return IPCamera(url=payload.url, width=payload.width, height=payload.height, fps=payload.fps)


def register_physicalai_studio_plugin(registry: CameraCatalogRegistry) -> None:
    """Register manual streams, including resolved simulation streams."""
    registry.register_camera(
        CameraCatalogDefinition(
            type="ipcam",
            display_name="IP Camera",
            camera_payload=IPCameraPayload,
            camera_builder=build_camera,
        )
    )
