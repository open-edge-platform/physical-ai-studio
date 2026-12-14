"""Studio catalog for manually configured Runtime IP streams."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from cameras.catalog import CameraCatalogDefinition, CatalogCamera, CatalogRegistry

if TYPE_CHECKING:
    from physicalai.capture import Camera


class IPCameraPayload(BaseModel):
    """Configuration for IPCameraCapture."""

    model_config = ConfigDict(
        json_schema_extra={
            "x-physicalai-ui": [{"kind": "field", "name": "url", "fingerprint_key": "url"}],
            "x-physicalai-form-defaults": {"width": 640, "height": 480, "fps": 30, "url": ""},
        }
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


def register_physicalai_studio_plugin(registry: CatalogRegistry) -> None:
    """Register manual streams, including resolved simulation streams."""
    registry.register_camera(
        CameraCatalogDefinition(
            type="ipcam",
            display_name="IP Camera",
            camera_payload=IPCameraPayload,
            camera_builder=build_camera,
        )
    )
