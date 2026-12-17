from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, status

from api.dependencies import (
    CameraClaimRegistryDep,
    ProjectCameraServiceDep,
    RuntimeSessionRegistryDep,
    SimulationManagerDep,
    get_robot_service,
)
from exceptions import RecordingLockError
from schemas.project_camera import SimulationCamera
from schemas.robot import (
    ReadableRobot,
    Robot,
    RobotWithConnectionState,
    UnavailableRobot,
    UnavailableRobotWithConnectionState,
)
from services import RobotService

router = APIRouter(prefix="/api/projects/{project_id}/robots", tags=["Project Robots"])

ProjectID = UUID


@router.get("")
async def list_project_robots(
    project_id: ProjectID,
    robot_service: Annotated[RobotService, Depends(get_robot_service)],
) -> list[ReadableRobot]:
    """Fetch all robots."""
    return await robot_service.get_robot_list(project_id)


@router.get("/online")
async def list_online_project_robots(
    project_id: ProjectID,
    robot_service: Annotated[RobotService, Depends(get_robot_service)],
) -> list[RobotWithConnectionState | UnavailableRobotWithConnectionState]:
    """Fetch all robots."""
    return await robot_service.find_online_robots(project_id)


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_project_robot(
    project_id: ProjectID,
    robot: Robot,
    robot_service: Annotated[RobotService, Depends(get_robot_service)],
) -> Robot:
    """Create a new robot."""
    return await robot_service.create_robot(project_id, robot)


@router.get("/{robot_id}")
async def get_project_robot(
    project_id: ProjectID,
    robot_id: UUID,
    robot_service: Annotated[RobotService, Depends(get_robot_service)],
) -> Robot | UnavailableRobot:
    """Get robot by id."""
    return await robot_service.get_robot_by_id(project_id, robot_id)


@router.put("/{robot_id}")
async def update_project_robot(
    project_id: ProjectID,
    robot_id: UUID,
    robot_service: Annotated[RobotService, Depends(get_robot_service)],
    simulations: SimulationManagerDep,
    robot: Robot,
    registry: RuntimeSessionRegistryDep,
) -> Robot:
    """Set robot.

    While Studio starts, runs or stops the robot's simulation, the robot keeps the simulation's
    address (``payload.http_url``) Studio stored and the one in the request is ignored: a form
    opened before the simulation started still carries the old one.
    """
    robot_with_id = robot.model_copy(update={"id": robot_id})

    async with simulations.updating_robot(project_id, robot_id) as simulated_by_studio:
        if simulated_by_studio and "http_url" in type(robot.payload).model_fields:
            stored = await robot_service.get_robot_by_id(project_id, robot_id)
            stored_url = getattr(stored.payload, "http_url", None)
            if isinstance(stored_url, str):
                payload = robot.payload.model_copy(update={"http_url": stored_url})
                robot_with_id = robot_with_id.model_copy(update={"payload": payload})
        saved = await robot_service.update_robot(project_id, robot_with_id)
    # A session using the robot takes the new settings, or tells its socket that it needs a reload.
    if (holder := registry.holder_of_robot(robot_id)) is not None:
        await holder.apply_saved_robot(saved)
    return saved


@router.delete("/{robot_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_project_robot(
    project_id: ProjectID,
    robot_id: UUID,
    robot_service: Annotated[RobotService, Depends(get_robot_service)],
    camera_service: ProjectCameraServiceDep,
    registry: RuntimeSessionRegistryDep,
    claims: CameraClaimRegistryDep,
) -> None:
    """Delete a robot, with its simulation cameras."""
    robot = await robot_service.get_robot_by_id(project_id, robot_id)
    registry.require_robot_free(robot.id, robot.name)
    for camera in await camera_service.get_camera_list(project_id):
        if not isinstance(camera, SimulationCamera) or camera.payload.robot_id != robot_id:
            continue
        holder = claims.holder_of(camera.fingerprint) if camera.fingerprint else None
        if holder is not None:
            raise RecordingLockError(f"Camera {camera.name!r} is in use by project {holder.project_name!r}.")
    await robot_service.delete_robot(project_id, robot_id)
