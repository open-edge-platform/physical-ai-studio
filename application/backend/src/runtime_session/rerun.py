"""Best-effort Rerun visualization, independent of robot and inference loops.

Each model run owns a recording and a thread that dispatches events to Runtime's
RerunCallback. Actions are targets, not the robot worker's interpolated commands;
images are the latest store frames, not necessarily those used by an inference.
Vision maps come from the inference's own frames, laid over the latest ones.
"""

from __future__ import annotations

import socket
import threading
import time
from collections import deque
from contextlib import ExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any
from urllib.parse import urlencode, urlsplit

from physicalai.capture.frame import Frame
from physicalai.runtime import RerunCallback
from physicalai.runtime.events import InferenceEvent, LifecycleEvent, MetricsEvent, TickEvent

from settings import RerunSettings, get_settings
from workers.base import ThreadWorker

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

    from rerun import RecordingStream

    from runtime_session.store import Store
    from schemas.runtime_session import AttentionSnapshot, ErrorMessage, StateMessage

_SPAWN_LOCK = threading.RLock()
_BACKGROUND_SERVERS: dict[int, _BackgroundServer] = {}


@dataclass
class _BackgroundServer:
    recording: RecordingStream
    users: int = 0


def _listening(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.1):
            return True
    except OSError:
        return False


@contextmanager
def _background_server(port: int, *, spawn: bool = True) -> Iterator[None]:
    """Lease a Studio-owned server, optionally starting one; never own external servers."""
    import rerun as rr

    with _SPAWN_LOCK:
        server = _BACKGROUND_SERVERS.get(port)
        if server is None and spawn and not _listening(port):
            # A dedicated stream owns the server so individual runs can disconnect
            # without shutting it down while other recordings still use it.
            recording = rr.RecordingStream("physicalai-studio-server")
            try:
                recording.set_sinks(
                    rr.GrpcServerSink(get_settings().rerun_bind_host, port, server_memory_limit="256MiB")
                )
                deadline = time.monotonic() + 10
                while not _listening(port):
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"Rerun background server could not start on port {port}")
                    time.sleep(0.05)
            except BaseException:
                recording.disconnect()
                raise
            server = _BackgroundServer(recording)
            _BACKGROUND_SERVERS[port] = server
        if server is not None:
            server.users += 1
    try:
        yield
    finally:
        with _SPAWN_LOCK:
            if server is not None:
                server.users -= 1
                if server.users == 0:
                    server.recording.disconnect()
                    del _BACKGROUND_SERVERS[port]


@dataclass(frozen=True)
class _Prediction:
    event: InferenceEvent
    step: int


@dataclass(frozen=True)
class _Attention:
    snapshot: AttentionSnapshot | None
    step: int
    timestamp: float


@dataclass
class _ModelEvents:
    observer: RerunObserver
    hz: float
    ready_at: float
    step: int = 0

    def emit_inference(self, event: InferenceEvent) -> None:
        # Executors have already consumed the offset; plot only the remaining actions.
        chunk = event.chunk[event.offset :]
        # Only the intentional grace period adds steps. Slow inference does not
        # advance the control loop, so elapsed wall time cannot supply its step.
        delay_steps = max(0, round((self.ready_at - event.timestamp) * self.hz) - 1)
        timestamp = max(event.timestamp + 1 / self.hz, self.ready_at)
        self.observer._events.append(
            _Prediction(
                replace(event, chunk=chunk.copy(), offset=0, timestamp=timestamp),
                self.step + delay_steps,
            )
        )

    def emit_metrics(self, event: MetricsEvent) -> None:
        self.observer._events.append(event)

    def emit_attention(self, snapshot: AttentionSnapshot | None) -> None:
        self.observer._events.append(_Attention(snapshot, self.step, time.time()))

    def emit_tick(self, event: TickEvent) -> None:
        self.step = event.step + 1
        self.observer._events.append(event)


class _SessionRerunCallback(RerunCallback):
    """Use Runtime's plots without its process-global recording initialization.

    The observer owns the connection and binds its RecordingStream to its thread.
    Initialization and prediction timing adapt to Studio; all rendering stays in RerunCallback.
    """

    _last_step: int

    def _init_rerun(self, session_id: str, metadata: dict[str, Any]) -> None:  # noqa: ARG002
        self._fps = metadata["fps"]
        self._multiplier = 1
        self._joint_names = metadata["joint_names"]
        self._camera_names = metadata["camera_names"]
        self._initialized = True
        self._send_series_styles()
        self._send_default_blueprint()

    def on_prediction(self, prediction: _Prediction) -> None:
        """Align predictions with the delayed targets without duplicating their rendering."""
        last_step = self._last_step
        self._last_step = prediction.step - 1
        try:
            super().on_inference(prediction.event)
        finally:
            self._last_step = last_step


class RerunObserver(ThreadWorker[None]):
    """Dispatch control events to RerunCallback off the control and API loops."""

    def __init__(self, session_id: str, *, settings: RerunSettings | None = None, hz: float = 30) -> None:
        super().__init__(name=f"RerunObserver-{session_id}")
        self.session_id = session_id
        self.settings = settings or RerunSettings()
        self._hz = hz
        self._lock = threading.Lock()
        self._store: Store | None = None
        self._next_images = 0.0
        self._events: deque[_Prediction | _Attention | MetricsEvent | TickEvent | StateMessage | ErrorMessage] = deque(
            maxlen=64
        )
        self._logged_vision_cameras: set[str] = set()
        self._recording: RecordingStream
        self._callback: _SessionRerunCallback

    @property
    def viewer_url(self) -> str:
        """Return the matching hosted viewer URL using this session's startup settings."""
        import rerun as rr

        stream_url = (
            self.settings.connect_url
            if self.settings.mode == "connect"
            else f"rerun+http://127.0.0.1:{self.settings.spawn_port}/proxy"
        )
        return f"https://app.rerun.io/version/{rr.__version__}/?{urlencode({'url': stream_url})}"

    def set_store(self, store: Store | None) -> None:
        """Detach before the session unlinks a store; only copying samples holds the lock."""
        with self._lock:
            self._store = store

    def control_events(self, hz: float, grace_s: float) -> _ModelEvents:
        """Return a nonblocking sink for PolicySource's existing execution events."""
        return _ModelEvents(self, hz, time.time() + grace_s)

    def emit_session(self, event: StateMessage | ErrorMessage) -> None:
        """Log session changes without doing visualization work on the API loop."""
        self._events.append(event)

    @asynccontextmanager
    async def lifecycle(self) -> AsyncIterator[None]:
        import rerun as rr

        self._recording = rr.RecordingStream("physicalai-studio", recording_id=self.session_id)
        with ExitStack() as stack:
            try:
                if self.settings.mode == "connect":
                    address = urlsplit(self.settings.connect_url)
                    port = address.port
                    if (
                        address.scheme == "rerun+http"
                        and address.hostname in {"127.0.0.1", "localhost"}
                        and port is not None
                    ):
                        stack.enter_context(_background_server(port, spawn=False))
                    self._recording.connect_grpc(self.settings.connect_url)
                elif self.settings.open_viewer:
                    # The SDK reuses a viewer already listening on this port.
                    with _SPAWN_LOCK:
                        stack.enter_context(_background_server(self.settings.spawn_port, spawn=False))
                        rr.spawn(port=self.settings.spawn_port, recording=self._recording)
                else:
                    stack.enter_context(_background_server(self.settings.spawn_port))
                    self._recording.connect_grpc(f"rerun+http://127.0.0.1:{self.settings.spawn_port}/proxy")
                self._callback = _SessionRerunCallback(image_decimation=1, image_jpeg_quality=80)
                try:
                    # Module-level rr.log calls in RerunCallback resolve to this thread's
                    # recording, never a global shared with another runtime session.
                    with self._recording:
                        self._callback.on_lifecycle(
                            LifecycleEvent(self.session_id, time.time(), "start", self._metadata())
                        )
                        try:
                            yield
                        finally:
                            try:
                                self._drain_events()
                            finally:
                                self._callback.on_lifecycle(LifecycleEvent(self.session_id, time.time(), "stop", {}))
                finally:
                    self._callback.close()
            finally:
                self._recording.disconnect()

    async def run_loop(self, context: None) -> None:  # noqa: ARG002
        while not self.should_stop():
            self._drain_events()
            await self.sleep(1 / 30)

    def _metadata(self) -> dict[str, Any]:
        with self._lock:
            store = self._store
            return {
                "fps": self._hz,
                "joint_names": list(store.spec.joint_names) if store is not None else [],
                "camera_names": list(store.spec.observations) if store is not None else [],
            }

    def _camera_frames(self) -> dict[str, Frame]:
        now = time.monotonic()
        if now < self._next_images:
            return {}
        self._next_images = now + 0.1
        # Store.read_observation copies the pixels before releasing this lock.
        # Compression and plotting never hold a shared-memory view.
        with self._lock:
            store = self._store
            if store is None:
                return {}
            return {
                key: Frame(sample.value, sample.timestamp, 0)
                for key in store.spec.observations
                if (sample := store.read_observation(key)) is not None
            }

    def _drain_events(self) -> None:
        import rerun as rr

        # Bounded even when producers are faster than the sampler.
        for _ in range(64):
            try:
                event = self._events.popleft()
            except IndexError:
                break
            if isinstance(event, TickEvent):
                self._callback.on_tick(replace(event, camera_frames=self._camera_frames()))
            elif isinstance(event, MetricsEvent):
                self._callback.on_metrics(event)
            elif isinstance(event, _Prediction):
                self._callback.on_prediction(event)
            elif isinstance(event, _Attention):
                self._log_attention(event)
            else:
                rr.log("runtime/session", rr.TextLog(event.model_dump_json()))

    def _log_attention(self, event: _Attention) -> None:
        """Log camera heatmaps (Turbo colormap) and modality attention scalars, or clear them when disabled."""
        import cv2
        import numpy as np
        import rerun as rr

        rr.set_time("step", sequence=event.step)
        rr.set_time("wall", timestamp=event.timestamp)
        if event.snapshot is None:
            for camera in sorted(self._logged_vision_cameras):
                rr.log(f"camera/{camera}/vision_map", rr.Clear.flat())
            self._logged_vision_cameras.clear()
            return
        with self._lock:
            cameras = dict(self._store.spec.observations) if self._store is not None else {}
        for camera, grid in event.snapshot.vision_maps.items():
            if (spec := cameras.get(camera)) is None:
                continue
            arr = np.asarray(grid, dtype=np.float32)
            if arr.ndim != 2 or arr.size == 0:
                continue
            heat = cv2.resize(arr, (spec.width, spec.height), interpolation=cv2.INTER_CUBIC)
            colored = cv2.applyColorMap(np.clip(heat * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            _, jpeg = cv2.imencode(".jpg", colored, [cv2.IMWRITE_JPEG_QUALITY, 80])
            rr.log(
                f"camera/{camera}/vision_map",
                rr.EncodedImage(contents=jpeg.tobytes(), media_type="image/jpeg", opacity=0.55, draw_order=1.0),
            )
            self._logged_vision_cameras.add(camera)
        for name, share in event.snapshot.modality_shares.items():
            path = name.replace(":", "/")
            rr.log(f"attention/modality/{path}", rr.Scalars(share))
