"""Run a model's inference in the model worker's own process.

The worker loads one of a model's exports and serves ``rpc/model/infer``: the
request carries the state and the task, the worker adds each camera's latest
frame from the store (or copies the request's selected history), and replies
with the whole action chunk. What to do with
the chunk (queueing, smoothing, when to ask again) is up to the executor in the
session's ``ModelControl``, which keeps writing ``action`` itself.

An export made with RTC (real-time chunking) inputs also takes the unplayed
tail of the previous chunk and the guidance settings. Only RTC execution sends
them, so such an export runs only with RTC, and an export without them only
with sync or async execution. The session refuses a mismatch before it starts
a control; the worker refuses one too rather than fill in values.

Its own process, because preprocessing and the runtimes' Python side hold the
GIL for long stretches, which would stall the API process's event loop.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from multiprocessing import shared_memory
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from physicalai.inference.preprocessors.observation_history import ObservationWindow
from physicalai.runtime.execution.base import RTC_INPUTS, check_export_mode
from pydantic import BaseModel

from runtime_session.bus import Bus
from runtime_session.store import FeatureSpec, Store
from schemas.runtime_session import CommandDone
from workers.base import ProcessWorker

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping, Sequence
    from pathlib import Path

    from physicalai.inference.manifest import ObservationHistorySpec

INFER = "rpc/model/infer"
RESET = "rpc/model/reset"
READY = "rpc/model/ready"

# The model input names physicalai.inference expects.
STATE = "state"
TASK = "task"
PREV_CHUNK_LEFT_OVER, INFERENCE_DELAY, MAX_GUIDANCE_WEIGHT, EXECUTION_HORIZON = RTC_INPUTS
RTC_DTYPES = {
    PREV_CHUNK_LEFT_OVER: "float32",
    INFERENCE_DELAY: "int64",
    MAX_GUIDANCE_WEIGHT: "float32",
    EXECUTION_HORIZON: "int64",
}


class Empty(BaseModel):
    pass


class RtcInputs(BaseModel):
    """What ``RTCExecution`` adds to an observation, as ``physicalai.runtime`` names them."""

    prev_chunk_left_over: list[list[float]]
    """``(chunk_size, action_dim)``: the queued actions not yet played, padded with zeros."""
    inference_delay: int
    max_guidance_weight: float
    execution_horizon: int


class InferRequest(BaseModel):
    state: list[float] | list[list[float]]
    task: str | None = None
    rtc: RtcInputs | None = None
    history_images: str | None = None


def history_image_layout(
    spec: FeatureSpec, images: Mapping[str, str], steps: int
) -> tuple[dict[str, tuple[tuple[int, ...], int]], int]:
    """Derive uint8 window shapes and offsets from trusted worker configuration."""
    layout: dict[str, tuple[tuple[int, ...], int]] = {}
    size = 0
    for name, camera in sorted(images.items()):
        shape = (steps, 1, *spec.observations[camera].shape)
        layout[name] = (shape, size)
        size += int(np.prod(shape))
    return layout, size


class ActionChunk(BaseModel):
    actions: list[list[float]]
    """``(chunk_size, action_dim)``."""


class Predictor(Protocol):
    """What the worker needs of a loaded model; ``physicalai.inference.InferenceModel`` is one."""

    def predict_action_chunk(self, observation: dict[str, Any]) -> np.ndarray: ...
    def reset(self) -> None: ...


@dataclass
class Inference:
    """The worker's loaded model; only touched on the worker's event loop."""

    model: Predictor
    store: Store
    images: Mapping[str, str]
    """Model input name to the store camera it reads, such as ``images.gripper`` to ``gripper``."""
    rtc_chunk: tuple[int, int] | None = None
    """``prev_chunk_left_over``'s shape when the export takes RTC inputs."""
    rtc_dtypes: Mapping[str, str] = field(default_factory=lambda: dict(RTC_DTYPES))
    """Each RTC input's dtype, as the export declares it."""
    observation_history: ObservationHistorySpec | None = None
    history_prefix: str = ""
    state_size: int | None = None

    def infer(self, request: InferRequest) -> ActionChunk:
        rtc = self._rtc_inputs(request.rtc)
        if self.observation_history is not None:
            observation = self._history_input(request)
        else:
            observation = self._latest_input(request)
        observation.update(rtc)
        return ActionChunk(actions=np.asarray(self.model.predict_action_chunk(observation)).tolist())

    def _latest_input(self, request: InferRequest) -> dict[str, Any]:
        if request.history_images is not None or np.asarray(request.state).ndim != 1:
            raise ValueError("Unexpected observation history request")
        observation: dict[str, Any] = {}
        if self.state_size != 0:
            observation[STATE] = np.array([request.state], dtype=np.float32)
        for name, camera in self.images.items():
            frame = self.store.read_observation(camera)
            if frame is None:
                raise RuntimeError(f"Camera {camera!r} has no frame yet")
            observation[name] = frame.value[np.newaxis]
        if request.task is not None:
            observation[TASK] = [request.task]
        return observation

    def _history_state(self, request: InferRequest, steps: int) -> dict[str, Any]:
        state = np.asarray(request.state, dtype=np.float32)
        expected_state_size = len(self.store.spec.joint_names) if self.state_size is None else self.state_size
        if not expected_state_size:
            if state.size:
                raise ValueError("Unexpected observation history state")
            return {}
        if state.shape != (steps, expected_state_size):
            raise ValueError("Invalid observation history state shape")
        return {STATE: ObservationWindow(row[np.newaxis] for row in state)}

    def _history_input(self, request: InferRequest) -> dict[str, Any]:
        history = self.observation_history
        if history is None:
            raise ValueError("Observation history is not enabled")
        steps = history.n_obs_steps
        observation = self._history_state(request, steps)
        layout, size = history_image_layout(self.store.spec, self.images, steps)
        if size:
            name = request.history_images
            suffix = name.removeprefix(self.history_prefix) if name is not None else ""
            if (
                not self.history_prefix
                or name is None
                or not name.startswith(self.history_prefix)
                or len(suffix) != 8
                or any(char not in "0123456789abcdef" for char in suffix)
            ):
                raise ValueError("Invalid observation history shared memory namespace")
            block = shared_memory.SharedMemory(name=name, track=False)
            try:
                if block.size != size:
                    raise ValueError("Invalid observation history shared memory size")
                for key, (shape, offset) in layout.items():
                    # No shared views survive attachment: inference owns the selected window.
                    owned: np.ndarray = np.ndarray(shape, np.uint8, block.buf, offset).copy()
                    observation[key] = ObservationWindow(owned)
            finally:
                block.close()
        elif request.history_images is not None:
            raise ValueError("Unexpected observation history images")
        for window in observation.values():
            for frame in window:
                frame.setflags(write=False)
        if request.task is not None:
            observation[TASK] = [request.task]
        return observation

    def reset(self, _request: Empty) -> CommandDone:
        self.model.reset()
        return CommandDone()

    def _rtc_inputs(self, rtc: RtcInputs | None) -> dict[str, Any]:
        if self.rtc_chunk is None:
            if rtc is not None:
                raise ValueError("Model was exported without RTC inputs")
            return {}
        if rtc is None:
            raise ValueError("Model requires RTC inputs")
        left_over = np.asarray(rtc.prev_chunk_left_over, dtype=self.rtc_dtypes[PREV_CHUNK_LEFT_OVER])
        if left_over.shape != self.rtc_chunk:
            raise ValueError(f"prev_chunk_left_over is {left_over.shape}; expected {self.rtc_chunk}")
        # Rank-0 arrays rather than NumPy scalars (ONNX Runtime / ExecuTorch requirement).
        return {
            PREV_CHUNK_LEFT_OVER: left_over[np.newaxis],
            INFERENCE_DELAY: np.array(rtc.inference_delay, dtype=self.rtc_dtypes[INFERENCE_DELAY]),
            MAX_GUIDANCE_WEIGHT: np.array(rtc.max_guidance_weight, dtype=self.rtc_dtypes[MAX_GUIDANCE_WEIGHT]),
            EXECUTION_HORIZON: np.array(rtc.execution_horizon, dtype=self.rtc_dtypes[EXECUTION_HORIZON]),
        }


@dataclass(frozen=True)
class InputFeature:
    """Minimal manifest feature stub for ``check_export_mode``."""

    name: str


def check_graph(model: Predictor, feature_names: Sequence[str]) -> None:
    """Verify the loaded graph's RTC inputs match its manifest before serving.

    Raises:
        ExecutionModeError: The graph disagrees with the manifest, or the manifest lists only some RTC inputs.
    """
    if not feature_names:
        return
    view = SimpleNamespace(
        input_features=[InputFeature(name) for name in feature_names],
        adapter=getattr(model, "adapter", None),
    )
    check_export_mode(view, "Studio", rtc=any(name in RTC_INPUTS for name in feature_names))


class ModelWorker(ProcessWorker[Inference]):
    ready_timeout_s = 300.0
    """Loading compiles or moves the model onto its device, which can take minutes."""

    def __init__(  # noqa: PLR0913 - one flat option per thing the child needs, as it is pickled across
        self,
        export_dir: Path,
        *,
        backend: str,
        device: str,
        session_id: str,
        store_name: str,
        spec: FeatureSpec,
        images: Mapping[str, str],
        rtc_chunk: tuple[int, int] | None = None,
        rtc_dtypes: Mapping[str, str] | None = None,
        feature_names: Sequence[str] = (),
        observation_history: ObservationHistorySpec | None = None,
        history_prefix: str = "",
        state_size: int | None = None,
    ) -> None:
        identity = (
            f"{export_dir.parents[3].name}-{export_dir.name}"
            if export_dir.parent.name == "variants"
            else export_dir.parent.parent.name
        )
        super().__init__(name=f"ModelWorker-{identity}")
        self.export_dir = export_dir
        self.backend = backend
        self.device = device
        self.session_id = session_id
        self.store_name = store_name
        self.spec = spec
        self.images = dict(images)
        self.rtc_chunk = rtc_chunk
        self.rtc_dtypes = dict(rtc_dtypes or RTC_DTYPES)
        self.feature_names = tuple(feature_names)
        self.observation_history = observation_history
        self.history_prefix = history_prefix
        self.state_size = state_size

    def open_model(self) -> Predictor:
        """Runs in the child. Tests replace this to infer without a real export."""
        from physicalai.inference import InferenceModel

        return InferenceModel(self.export_dir, backend=self.backend, device=self.device)

    @asynccontextmanager
    async def lifecycle(self) -> AsyncIterator[Inference]:
        store = Store.attach(self.spec, self.store_name)
        try:
            with Bus.join(self.session_id) as bus:
                model = self.open_model()
                # The manifest decides whether the export takes the RTC inputs, as in physicalai.runtime. One whose
                # graph disagrees would be refused in every mode, so it never serves inference or reports ready.
                check_graph(model, self.feature_names)
                inference = Inference(
                    model,
                    store,
                    self.images,
                    rtc_chunk=self.rtc_chunk,
                    rtc_dtypes=self.rtc_dtypes,
                    observation_history=self.observation_history,
                    history_prefix=self.history_prefix,
                    state_size=self.state_size,
                )
                bus.serve(INFER, InferRequest, inference.infer)
                bus.serve(RESET, Empty, inference.reset)
                bus.serve(READY, Empty, lambda _request: CommandDone())
                yield inference
        finally:
            store.close()

    async def run_loop(self, context: Inference) -> None:  # noqa: ARG002
        # Requests are served on this loop; nothing else to do between them.
        while not self.should_stop():
            await self.sleep(0.1)
