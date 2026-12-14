"""Factory for building camera instances from backend camera configs.

Uses registered camera builders for Runtime Config recipes and keeps Studio's
shared-camera connection options separate from driver construction.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger
from physicalai.capture import ColorMode, SharedCamera

from cameras.registry import get_camera_catalog_registry
from utils.v4l2_frame_interval import fix_zero_frame_intervals

if TYPE_CHECKING:
    from physicalai.config import Config

    from schemas.project_camera import Camera

DRIVER_KEY_MAP: dict[str, str] = {
    "uvc": "usb_camera",
    "realsense": "realsense",
    "basler": "basler",
    "ipcam": "ipcam",
}


def build_camera_config(config: Camera) -> Config:
    """Build a camera configuration from a config schema."""
    return get_camera_catalog_registry().build_camera_config(config)


def is_migrated(driver: str) -> bool:
    """Return True if *driver* is supported by physicalai.capture."""
    return get_camera_catalog_registry().supports(driver)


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
