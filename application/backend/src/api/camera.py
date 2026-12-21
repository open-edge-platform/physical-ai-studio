import asyncio
import json
from typing import Annotated

import anyio
from fastapi import APIRouter, Depends, Query, WebSocket, status
from fastapi.responses import Response
from fastapi.websockets import WebSocketDisconnect

from api.camera_catalog import RegistryDep, query_camera_formats
from api.dependencies import CameraClaimRegistryDep
from cameras.registry import camera_payload
from exceptions import DeviceInUseError
from schemas.camera import SupportedCameraFormat
from schemas.project_camera import Camera as ProjectCamera
from schemas.project_camera import CameraAdapter, streamed_camera
from schemas.robot_stream import ErrorEvent
from utils.camera_factory import build_shared_camera
from workers.rate import Rate

router = APIRouter(prefix="/api/cameras", tags=["Cameras"])


@router.get("/supported_formats/{driver}")
async def get_supported_formats(
    driver: str,
    fingerprint: str,
    registry: RegistryDep,
) -> list[SupportedCameraFormat]:
    """Returns the supported camera resolution and fps associated to the camera."""
    return await query_camera_formats(registry, driver, fingerprint)


def get_camera_from_query(websocket: WebSocket) -> ProjectCamera:
    """Parse camera from query parameters."""
    camera_param = websocket.query_params.get("camera")
    if not camera_param:
        raise ValueError("Missing 'camera' query parameter")

    try:
        camera_data = json.loads(camera_param)
        return CameraAdapter.validate_python(camera_data)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in camera parameter: {e}")
    except Exception as e:
        raise ValueError(f"Invalid camera configuration: {e}")


@router.get("/ws", tags=["WebSocket"], summary="Camera streaming (WebSocket)", status_code=426)
async def camera_websocket_openapi(
    camera: Annotated[str | None, Query(description="JSON-serialized ProjectCamera configuration")] = None,  # noqa: ARG001
) -> Response:
    """This endpoint requires a WebSocket connection. Use `wss://` to connect."""
    return Response(status_code=426)


@router.websocket("/ws")
async def camera_websocket(
    websocket: WebSocket,
    claims: CameraClaimRegistryDep,
    camera: Annotated[ProjectCamera, Depends(get_camera_from_query)],
) -> None:
    """
    WebSocket endpoint for camera streaming.

    Query Parameters:
        camera: JSON serialized ProjectCamera

    Protocol:
        Client sends JSON message on connect:
            camera: JSON serialized ProjectCamera

        Server sends jpeg encoded bytes, or one JSON error before closing:
            {"event": "error", "message": str, "error_code": str}
    """
    from utils.jpeg import encode_jpeg_rgb

    await websocket.accept()

    try:
        camera = streamed_camera(camera)
        if camera.fingerprint is None:
            raise ValueError("Camera must be reselected")
        if (claim := claims.holder_of(camera.fingerprint)) is not None:
            raise DeviceInUseError(
                device=f"Camera {camera.name!r}", holder=f"a runtime session in project {claim.project_name!r}"
            )
        # SharedCamera already captures in its own publisher process; a preview needs no worker.
        shared_camera = build_shared_camera(config=camera, validate_on_connect=False, overwrite_settings=True)
        await asyncio.to_thread(shared_camera.connect)
        try:
            rate = Rate(camera_payload(camera).get("fps") or 30, name=f"camera-preview-{camera.name}")
            while True:
                frame = await asyncio.to_thread(shared_camera.read)
                await websocket.send_bytes(await asyncio.to_thread(encode_jpeg_rgb, frame.data))
                await rate.sleep()
        finally:
            # Shielded: a cancelled socket task must still detach from the publisher.
            with anyio.CancelScope(shield=True):
                await asyncio.to_thread(shared_camera.disconnect)
    except WebSocketDisconnect:
        pass
    except DeviceInUseError as error:
        await websocket.send_json(ErrorEvent(message=error.message, error_code=error.error_code).model_dump())
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
