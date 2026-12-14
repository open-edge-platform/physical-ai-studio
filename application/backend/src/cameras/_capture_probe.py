"""Shared adaptation of Runtime capture discovery to the Studio catalog."""

from __future__ import annotations

import asyncio
import json
from functools import cache
from importlib import import_module
from typing import TYPE_CHECKING, Any

from physicalai_studio_plugin import CameraDeviceInfo, CameraFormat

if TYPE_CHECKING:
    from pydantic import BaseModel


class CaptureProbe:
    """Lazy native SDK access for registered, first-party Runtime camera classes."""

    def __init__(self, camera_class: str, *, formats: tuple[tuple[int, int, int], ...] | None = None) -> None:
        self.camera_class = camera_class
        self.formats = formats

    async def discover(self, *, only_usable: bool = True) -> list[CameraDeviceInfo]:
        def discover() -> list[CameraDeviceInfo]:
            camera = getattr(import_module("physicalai.capture"), self.camera_class)
            if self.camera_class == "UVCCamera":
                from utils.v4l2_frame_interval import fix_zero_frame_intervals

                fix_zero_frame_intervals()
                devices = camera.discover(only_usable=only_usable)
            else:
                devices = camera.discover()
            return [
                CameraDeviceInfo(device.hardware_payload, device.name) for device in devices if device.hardware_payload
            ]

        return await asyncio.to_thread(discover)

    async def query_formats(self, fingerprint: dict[str, Any], payload: BaseModel | None = None) -> list[CameraFormat]:
        """Query cached profiles or preserve the supplied legacy profile choices."""
        _ = payload
        if self.formats is not None:
            return [CameraFormat(*profile) for profile in self.formats]
        key = json.dumps(fingerprint, sort_keys=True, separators=(",", ":"))
        return await asyncio.to_thread(_query_formats, self.camera_class, key)

    async def is_online(self, fingerprint: dict[str, Any], payload: BaseModel) -> bool:
        """Check discovery without excluding sources already in use."""
        _ = payload
        return any(device.fingerprint == fingerprint for device in await self.discover(only_usable=False))


@cache
def _query_formats(camera_class: str, fingerprint: str) -> list[CameraFormat]:
    # Repeated SDK format queries can block active previews on macOS.
    camera = getattr(import_module("physicalai.capture"), camera_class)
    return [CameraFormat(*profile) for profile in camera.query_formats(json.loads(fingerprint))]


def serial_from_fingerprint(fingerprint: dict[str, Any]) -> str:
    """Require the stable serial identity expected by serial-addressed cameras."""
    serial = fingerprint.get("serial")
    if not isinstance(serial, str) or not serial:
        raise ValueError("Camera fingerprint must include a non-empty 'serial'")
    return serial
