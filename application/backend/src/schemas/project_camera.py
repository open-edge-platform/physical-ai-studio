from abc import ABC
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, TypeAdapter

from schemas.base import BaseIDModel, UTCDatetime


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


class DynamicCamera(BaseCamera):
    """A registered camera type whose payload schema is supplied by the catalog."""

    driver: str
    payload: dict[str, Any]


def _validate_known_camera(value: Any) -> Any:
    # A generic fallback must not accept an invalid payload for a known type.
    if isinstance(value, dict) and value.get("driver") == "simulation":
        return SimulationCamera.model_validate(value)
    return value


Camera = Annotated[
    SimulationCamera | DynamicCamera,
    BeforeValidator(_validate_known_camera),
]

CameraAdapter: TypeAdapter[Camera] = TypeAdapter(Camera)

StreamedCamera = DynamicCamera
"""A camera Studio streams from itself; a simulation camera streams from its simulation."""


def streamed_camera(camera: Camera) -> StreamedCamera:
    """Return *camera*, which must not be a simulation camera: resolve one to its stream first."""
    if isinstance(camera, SimulationCamera):
        raise ValueError(
            f"Camera {camera.name!r} streams from its simulation; load it through an environment to use it."
        )
    return camera
