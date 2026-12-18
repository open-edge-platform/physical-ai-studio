from abc import ABC
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, TypeAdapter

from cameras.basler.studio_catalog import BaslerCameraPayload
from cameras.genicam.studio_catalog import GenicamCameraPayload
from cameras.ipcam.studio_catalog import IPCameraPayload
from cameras.realsense.studio_catalog import RealsenseCameraPayload
from cameras.usb_camera.studio_catalog import USBCameraPayload
from schemas.base import BaseIDModel, UTCDatetime

SupportedCameraDriver = Literal[
    "usb_camera",
    "ipcam",
    "basler",
    "realsense",
    "genicam",
    "simulation",
]


class BaseCamera(BaseIDModel, ABC):
    driver: str

    created_at: UTCDatetime | None = Field(None)
    updated_at: UTCDatetime | None = Field(None)

    name: str = Field(..., description="Human-readable camera name")
    fingerprint: dict[str, Any] | None = Field(
        ...,
        description="Backend-specific camera identity from hardware discovery, or null when reselection is required",
    )
    hardware_name: str | None = Field(..., description="Camera hardware name from discovery")


# ============================================================================
# Payload Models (Configuration Only)
# ============================================================================


class SimulationCameraPayload(BaseModel):
    """A camera of a simulated robot's simulation.

    Its stream URL, size and frame rate are not stored: the simulation reports them while it runs, on
    an address that changes with every start.
    """

    robot_id: UUID = Field(..., description="The simulated robot whose simulation renders the camera")
    camera: str = Field(..., min_length=1, description="The camera's name in the simulation")


# ============================================================================
# Camera Models (Metadata + Payload)
# ============================================================================


class USBCamera(BaseCamera):
    """USB Camera using WebcamCaptureNokhwa (omni_camera backend)."""

    driver: Literal["usb_camera"] = "usb_camera"  # type: ignore[assignment]
    payload: USBCameraPayload

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "front_camera",
                "driver": "usb_camera",
                "fingerprint": {"serial": "12345678AB"},
                "hardware_name": "Logitech C920 HD Pro Webcam",
                "payload": {
                    "width": 1920,
                    "height": 1080,
                    "fps": 30,
                },
            }
        }
    )


class IPCamera(BaseCamera):
    """IP Camera using IPCameraCapture (RTSP/HTTP streams)."""

    driver: Literal["ipcam"] = "ipcam"  # type: ignore[assignment]
    payload: IPCameraPayload

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "security_camera",
                "driver": "ipcam",
                "fingerprint": {"url": "rtsp://192.168.1.100:554/stream1"},
                "hardware_name": None,
                "payload": {
                    "url": "rtsp://192.168.1.100:554/stream1",
                },
            }
        }
    )


class SimulationCamera(BaseCamera):
    """A camera of a simulated robot's simulation; it streams while the simulation runs."""

    driver: Literal["simulation"] = "simulation"  # type: ignore[assignment]
    payload: SimulationCameraPayload

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "Sim arm wrist",
                "driver": "simulation",
                "fingerprint": {"robot_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6", "camera": "wrist"},
                "hardware_name": "wrist",
                "payload": {"robot_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6", "camera": "wrist"},
            }
        }
    )


class BaslerCamera(BaseCamera):
    """Basler industrial camera using BaslerCapture (pypylon)."""

    driver: Literal["basler"] = "basler"  # type: ignore[assignment]
    payload: BaslerCameraPayload

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "inspection_camera",
                "driver": "basler",
                "fingerprint": {"serial": "40123456"},
                "hardware_name": "Basler acA1920-40gm",
                "payload": {
                    "serial_number": "40123456",
                    "exposure": 10000,
                    "gain": 0.0,
                },
            }
        }
    )


class RealsenseCamera(BaseCamera):
    """Intel RealSense depth camera using RealsenseCapture."""

    driver: Literal["realsense"] = "realsense"  # type: ignore[assignment]
    payload: RealsenseCameraPayload

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "depth_camera",
                "driver": "realsense",
                "fingerprint": {"serial": "123456789"},
                "hardware_name": "Intel RealSense D435",
                "payload": {
                    "width": 640,
                    "height": 480,
                    "fps": 30,
                },
            }
        }
    )


class GenicamCamera(BaseCamera):
    """GenICam compliant camera using GenicamCapture (Harvesters)."""

    driver: Literal["genicam"] = "genicam"  # type: ignore[assignment]
    payload: GenicamCameraPayload

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "name": "genicam_camera",
                "driver": "genicam",
                "fingerprint": {"serial": "GC123456"},
                "hardware_name": "Genicam camera",
                "payload": {
                    "serial_number": "GC123456",
                    "exposure": 10000,
                },
            }
        }
    )


class DynamicCamera(BaseCamera):
    """A registered camera type whose payload schema is supplied by the catalog."""

    driver: str
    payload: dict[str, Any]


def _validate_known_camera(value: Any) -> Any:
    # A generic fallback must not accept an invalid payload for a known type.
    if isinstance(value, dict):
        models = {
            "usb_camera": USBCamera,
            "ipcam": IPCamera,
            "basler": BaslerCamera,
            "realsense": RealsenseCamera,
            "genicam": GenicamCamera,
            "simulation": SimulationCamera,
        }
        driver = value.get("driver")
        model = models.get(driver) if isinstance(driver, str) else None
        if model is not None:
            return model.model_validate(value)
    return value


Camera = Annotated[
    USBCamera | IPCamera | BaslerCamera | RealsenseCamera | GenicamCamera | SimulationCamera | DynamicCamera,
    BeforeValidator(_validate_known_camera),
]

CameraAdapter: TypeAdapter[Camera] = TypeAdapter(Camera)

StreamedCamera = USBCamera | IPCamera | BaslerCamera | RealsenseCamera | GenicamCamera | DynamicCamera
"""A camera Studio streams from itself; a simulation camera streams from its simulation."""


def streamed_camera(camera: Camera) -> StreamedCamera:
    """Return *camera*, which must not be a simulation camera: resolve one to its stream first."""
    if isinstance(camera, SimulationCamera):
        raise ValueError(
            f"Camera {camera.name!r} streams from its simulation; load it through an environment to use it."
        )
    return camera
