"""Factory for building camera instances from backend camera configs.

Maps backend driver names to physicalai.capture Config recipes and
filters per-driver kwargs so that only constructor-safe parameters reach the camera.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from loguru import logger
from physicalai.capture import CameraType, ColorMode, SharedCamera
from physicalai.config import Config

from schemas.project_camera import DEPTH_MAX_SIDE, depth_frame_size
from utils.v4l2_frame_interval import fix_zero_frame_intervals

if TYPE_CHECKING:
    from schemas.project_camera import Camera

MIGRATED_DRIVERS: frozenset[str] = frozenset({"usb_camera", "realsense", "basler", "ipcam"})

DRIVER_KEY_MAP: dict[str, str] = {
    "uvc": "usb_camera",
    "realsense": "realsense",
    "basler": "basler",
    "ipcam": "ipcam",
}

_DRIVER_TO_CAMERA_TYPE: dict[str, CameraType] = {
    "usb_camera": CameraType.UVC,
    "realsense": CameraType.REALSENSE,
    "basler": CameraType.BASLER,
    "ipcam": CameraType.IP,
}

_DRIVER_TO_CLASS_PATH: dict[str, str] = {
    "usb_camera": "physicalai.capture.UVCCamera",
    "realsense": "physicalai.capture.RealSenseCamera",
    "basler": "physicalai.capture.BaslerCamera",
    "ipcam": "physicalai.capture.IPCamera",
}

# Per-driver kwargs that are safe to pass through to the nested camera recipe.
_ALLOWED_KWARGS: dict[str, frozenset[str]] = {
    "usb_camera": frozenset({"width", "height", "fps"}),
    "realsense": frozenset({"width", "height", "fps"}),
    "basler": frozenset({"width", "height", "fps"}),
    "ipcam": frozenset({"width", "height", "fps", "url"}),
}


# Depth stream modes of D400-series RealSense cameras over USB 3, largest first, with their frame rates.
_REALSENSE_DEPTH_MODES: tuple[tuple[int, int, frozenset[int]], ...] = (
    (1280, 720, frozenset({6, 15, 30})),
    (848, 480, frozenset({6, 15, 30, 60, 90})),
    (640, 480, frozenset({6, 15, 30, 60, 90})),
    (640, 360, frozenset({6, 15, 30, 60, 90})),
    (480, 270, frozenset({6, 15, 30, 60, 90})),
    (424, 240, frozenset({6, 15, 30, 60, 90})),
)

_ASPECT_TOLERANCE = 0.02


def realsense_depth_resolution(width: int, height: int, fps: int) -> tuple[int, int]:
    """The depth stream resolution to capture for a RealSense color stream of ``width`` x ``height`` at ``fps``.

    Depth is aligned to the color image and then recorded at most ``DEPTH_MAX_SIDE`` (640) px wide, so
    this only picks the sensor mode it is computed from: among the modes that run at ``fps`` and have the
    color image's aspect ratio, the smallest one at least as wide as the recorded depth (the color width,
    capped at 640 px; larger modes cost USB bandwidth and alignment time for detail the recording throws
    away), else the largest one. Without a mode of that aspect ratio, the largest mode that runs at
    ``fps``; without one at ``fps`` either, the largest mode.
    """
    at_fps = [(w, h) for w, h, rates in _REALSENSE_DEPTH_MODES if fps in rates]
    aspect = width / height
    same_aspect = [(w, h) for w, h in at_fps if abs(w / h - aspect) <= _ASPECT_TOLERANCE * aspect]
    if same_aspect:
        recorded_width = min(width, DEPTH_MAX_SIDE)
        wide_enough = [mode for mode in same_aspect if mode[0] >= recorded_width]
        return wide_enough[-1] if wide_enough else same_aspect[0]
    if at_fps:
        return at_fps[0]
    return _REALSENSE_DEPTH_MODES[0][0], _REALSENSE_DEPTH_MODES[0][1]


def build_camera_config(config: Camera) -> Config:
    """Build a camera configuration from a config schema."""
    class_path = _DRIVER_TO_CLASS_PATH[config.driver]
    allowed = _ALLOWED_KWARGS.get(config.driver, frozenset())

    payload = config.payload.model_dump()
    init_args: dict[str, Any] = {k: v for k, v in payload.items() if k in allowed and v is not None}
    if config.driver == "realsense":
        init_args["enable_depth"] = payload["output_type"] in {"depth", "both"}
        if init_args["enable_depth"]:
            init_args["depth_width"], init_args["depth_height"] = realsense_depth_resolution(
                payload["width"], payload["height"], payload["fps"]
            )
            init_args["aligned_depth_width"], init_args["aligned_depth_height"] = depth_frame_size(
                payload["width"], payload["height"]
            )

    fingerprint = config.fingerprint
    if not fingerprint:
        raise ValueError("Camera must be reselected")

    if config.driver == "usb_camera":
        init_args["device"] = fingerprint
    elif config.driver != "ipcam":
        serial = fingerprint.get("serial")
        if not isinstance(serial, str) or not serial:
            raise ValueError(f"Camera fingerprint for {config.driver!r} must include a non-empty 'serial'")
        init_args["serial_number"] = serial

    return Config(class_path, init_args)


def is_migrated(driver: str) -> bool:
    """Return True if *driver* is supported by physicalai.capture."""
    return driver in MIGRATED_DRIVERS


def driver_to_camera_type(driver: str) -> CameraType:
    """Convert a backend driver name to a CameraType enum value."""
    try:
        return _DRIVER_TO_CAMERA_TYPE[driver]
    except KeyError:
        msg = f"unsupported driver {driver!r}; expected one of {sorted(MIGRATED_DRIVERS)}"
        raise ValueError(msg) from None


def build_shared_camera(
    config: Camera,
    *,
    validate_on_connect: bool = False,
    overwrite_settings: bool = False,
    idle_timeout: float = 5.0,
) -> SharedCamera:
    """Build a SharedCamera from a backend Camera schema.

    Args:
        config: Backend camera configuration (discriminated union).
        validate_on_connect: If ``True``, :meth:`~SharedCamera.connect` raises
            :class:`~physicalai.capture.errors.CaptureError` when an
            existing publisher's resolution does not match the requested
            ``width``/``height``. Use ``False`` for preview streams
            (tolerates mismatch) and ``True`` for recording / inference
            when the initial attachment must match the requested config.
        overwrite_settings: If ``True``, attempt to reconfigure the publisher
            to match requested settings when a config mismatch is detected.
            Requires a publisher that supports the control channel (v2+).
        idle_timeout: Seconds with zero subscribers before the publisher
            self-exits.  Preview-class callers should use a short value
            (e.g. 0.5) for fast turnover on resolution changes;
            record-class callers should use a longer value (e.g. 5.0).

    Returns:
        A configured (but not yet connected) SharedCamera instance.
    """
    if config.driver not in _DRIVER_TO_CLASS_PATH:
        msg = f"unsupported driver {config.driver!r}; expected one of {sorted(MIGRATED_DRIVERS)}"
        raise ValueError(msg)

    if config.driver == "usb_camera":
        # A replugged UVC camera may report a 1/0 frame interval, which fails the open.
        fix_zero_frame_intervals()

    camera_config = build_camera_config(config)
    logger.debug(f"camera config for {config.name}: {camera_config}")

    return SharedCamera(
        camera=camera_config,
        color_mode=ColorMode.RGB,
        validate_on_connect=validate_on_connect,
        overwrite_settings=overwrite_settings,
        idle_timeout=idle_timeout,
    )
