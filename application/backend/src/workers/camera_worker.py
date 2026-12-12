import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext

import cv2
import numpy as np
from loguru import logger
from physicalai.capture import SharedCamera

from runtime_session.bus import Bus, publish_status
from runtime_session.store import ImageSpec, Store
from schemas.project_camera import DEPTH_MAX_SIDE, Camera, camera_stream_keys, streamed_camera
from schemas.runtime_session import ComponentState
from utils.camera_factory import build_shared_camera
from workers.base import ThreadWorker
from workers.rate import Rate


def camera_image_spec(config: Camera) -> ImageSpec:
    """The frame shape a camera's color store slot has."""
    # TODO explicitly add width, height to ip camera
    payload = streamed_camera(config).payload
    return ImageSpec(height=payload.height or 480, width=payload.width or 640)


def depth_image_spec(color: ImageSpec) -> ImageSpec:
    """The depth slot for a camera whose color image is ``color``: the same view, at most 640 px on its longest side."""
    scale = min(1.0, DEPTH_MAX_SIDE / max(color.width, color.height))
    return ImageSpec.depth(height=max(1, round(color.height * scale)), width=max(1, round(color.width * scale)))


def camera_image_specs(key: str, config: Camera) -> dict[str, ImageSpec]:
    """The store slots a camera recorded as ``key`` writes: its color image, its depth image or both.

    Depth is aligned to the color image, so it shows the same view, at most 640 px on its longest side.
    """
    color = camera_image_spec(config)
    color_key, depth_key = camera_stream_keys(key, config)
    specs: dict[str, ImageSpec] = {}
    if color_key is not None:
        specs[color_key] = color
    if depth_key is not None:
        specs[depth_key] = depth_image_spec(color)
    return specs


class DepthUnavailableError(RuntimeError):
    """The camera's publisher sends no depth although the camera is set to record it."""


class CameraWorker(ThreadWorker[SharedCamera]):
    """Read one camera into its store slot at the camera's fps.

    A thread: ``SharedCamera`` already runs the capture in a publisher process.

    A RealSense camera set to record depth also writes the aligned depth image,
    from the same capture as the color image, into its ``<key>_depth`` slot.

    A camera that drops off USB is reopened: its publisher exits once the device
    stops answering, after which ``read_latest`` keeps returning the last frame.
    So a camera that sends nothing new for :attr:`stale_after_s` is released,
    reported as ``starting`` and reopened every :attr:`reconnect_interval_s`
    until it is back, without writing the frozen frame in the meantime.
    """

    stale_after_s: float = 0.5
    """How long a camera may go without a new frame before it counts as gone."""

    reconnect_interval_s: float = 1.0
    """How long to wait between attempts to reopen a camera that is gone."""

    depth_wait_s: float = 8.0
    """How long opening waits for the first depth frame.

    A preview of the camera started before it was set to record depth runs a publisher without depth.
    Opening reconfigures that publisher to stream depth (restarting the RealSense pipeline takes a few
    seconds), unless the camera's settings are locked.
    """

    depth_poll_s: float = 0.05
    """How often opening checks for the first depth frame."""

    def __init__(
        self,
        config: Camera,
        store: Store,
        key: str,
        is_locked: bool = False,
        *,
        session_id: str | None = None,
        component: str | None = None,
    ) -> None:
        """Pass ``session_id`` and ``component`` to report a failure on that session's bus."""
        super().__init__(name=f"CameraWorker-{config.name}")
        self.config = streamed_camera(config)
        self.session_id = session_id
        self.component = component
        self._bus: Bus | None = None
        self._camera: SharedCamera | None = None
        self.store = store
        self.key = key
        self.is_locked = is_locked
        self._image = camera_image_spec(config)
        self._depth_image = depth_image_spec(self._image)
        self.color_key, self.depth_key = camera_stream_keys(key, config)
        self.keys = tuple(k for k in (self.color_key, self.depth_key) if k is not None)
        """The store slots this worker writes."""

    @asynccontextmanager
    async def lifecycle(self) -> AsyncIterator[SharedCamera]:
        camera = self._open()
        self._camera = camera
        try:
            with Bus.join(self.session_id) if self.session_id else nullcontext() as self._bus:
                yield camera
        finally:
            logger.info("Camera run loop stopped. Disconnecting")
            # Whichever camera is open now: a reconnect replaces the one yielded.
            if self._camera is not None and self._camera.is_connected:
                self._camera.disconnect()

    def _open(self) -> SharedCamera:
        """Connect the camera; one set to record depth is returned once its first depth frame has arrived.

        Connecting switches a publisher that streams without depth to depth (``overwrite_settings``). The
        wait stays subscribed, so the publisher cannot exit underneath it, and ends early on a stop request.

        Raises:
            DepthUnavailableError: No depth frame arrived within :attr:`depth_wait_s`.
        """
        camera = build_shared_camera(
            config=self.config,
            validate_on_connect=False,
            overwrite_settings=not self.is_locked,
        )
        camera.connect()
        if self.depth_key is None:
            return camera
        deadline = time.monotonic() + self.depth_wait_s
        while camera.read_latest_rgbd()[1] is None and not self.should_stop():
            if time.monotonic() >= deadline:
                camera.disconnect()
                raise DepthUnavailableError(
                    f"Camera {self.config.name!r} is set to record depth, but it is streaming without depth. "
                    "Close other views of this camera and try again."
                )
            time.sleep(self.depth_poll_s)
        return camera

    def _invalidate(self) -> None:
        for key in self.keys:
            self.store.invalidate_observation(key)

    async def run_loop(self, context: SharedCamera) -> None:
        try:
            await self._capture(context)
        except Exception as error:
            self._invalidate()
            self._publish("failed", str(error))
            raise

    async def _capture(self, context: SharedCamera) -> None:
        rate = Rate(self.config.payload.fps, name=self.name)
        size = (self._image.width, self._image.height)
        depth_size = (self._depth_image.width, self._depth_image.height)
        camera: SharedCamera | None = context
        previous = None
        reconnecting = False
        last_new_frame = time.monotonic()
        while camera is not None and not self.should_stop():
            frame, depth = camera.read_latest_rgbd() if self.depth_key is not None else (camera.read_latest(), None)
            if frame is not previous:
                previous, last_new_frame = frame, time.monotonic()
                if self.depth_key is not None:
                    if depth is None:
                        raise DepthUnavailableError(f"Camera {self.config.name!r} stopped sending depth")
                    self.store.write_observation(
                        self.depth_key, self._fit(depth.data, depth_size), timestamp=frame.timestamp
                    )
                if self.color_key is not None:
                    self.store.write_observation(self.color_key, self._fit(frame.data, size), timestamp=frame.timestamp)
                if reconnecting:
                    self._publish("running")
                    reconnecting = False
            elif time.monotonic() - last_new_frame > self.stale_after_s:
                reconnecting = True
                camera = await self._reconnect(camera)
                previous, last_new_frame = None, time.monotonic()
                continue
            await rate.sleep()

    def _fit(self, data: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """``data`` at the store slot's size; depth is resized without interpolating between distances."""
        if data.shape[1::-1] == size:
            return data
        if data.dtype == np.uint16:
            target_w, target_h = size
            height, width = data.shape[:2]
            if height >= target_h and width >= target_w and height % target_h == 0 and width % target_w == 0:
                return data[:: height // target_h, :: width // target_w]
            return cv2.resize(data, size, interpolation=cv2.INTER_NEAREST)
        return cv2.resize(data, size, interpolation=cv2.INTER_LINEAR)

    async def _reconnect(self, lost: SharedCamera) -> SharedCamera | None:
        """Release a camera that stopped sending frames and reopen it until it is back.

        Returns:
            The reopened camera, or ``None`` if the worker was asked to stop first.
        """
        logger.warning("Camera {!r} sent no frame for {:.1f}s; reconnecting", self.config.name, self.stale_after_s)
        self._invalidate()
        self._publish("starting", f"no frames for {self.stale_after_s:.1f}s; reconnecting")
        self._camera = None
        try:
            lost.disconnect()
        except Exception:
            logger.exception("Disconnecting the lost camera {!r} failed", self.config.name)
        attempts = 0
        while not self.should_stop():
            await self.sleep(self.reconnect_interval_s)
            if self.should_stop():
                break
            attempts += 1
            try:
                camera = await asyncio.to_thread(self._open)
            except Exception as error:
                logger.debug("Camera {!r} not back yet (attempt {}): {}", self.config.name, attempts, error)
                continue
            self._camera = camera
            logger.info("Camera {!r} reconnected after {} attempt(s)", self.config.name, attempts)
            return camera
        return None

    def _publish(self, state: ComponentState, error: str | None = None) -> None:
        if self._bus is not None and self.component is not None:
            publish_status(self._bus, self.component, state, error)
