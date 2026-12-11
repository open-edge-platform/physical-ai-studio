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
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from physicalai.inference.preprocessors.observation_history import ObservationWindow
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
PREV_CHUNK_LEFT_OVER = "prev_chunk_left_over"
INFERENCE_DELAY = "inference_delay"
MAX_GUIDANCE_WEIGHT = "max_guidance_weight"
EXECUTION_HORIZON = "execution_horizon"
RTC_INPUTS = (PREV_CHUNK_LEFT_OVER, INFERENCE_DELAY, MAX_GUIDANCE_WEIGHT, EXECUTION_HORIZON)
"""The inputs an RTC export takes besides the observation."""
RTC_DTYPES = {
    PREV_CHUNK_LEFT_OVER: "float32",
    INFERENCE_DELAY: "int64",
    MAX_GUIDANCE_WEIGHT: "float32",
    EXECUTION_HORIZON: "int64",
}
"""Each RTC input's dtype where the manifest does not say, as RTC exports take them."""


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
        observation: dict[str, Any] = {STATE: np.array([request.state], dtype=np.float32)}
        for name, camera in self.images.items():
            frame = self.store.read_observation(camera)
            if frame is None:
                raise RuntimeError(f"Camera {camera!r} has no frame yet")
            observation[name] = frame.value[np.newaxis]
        if request.task is not None:
            observation[TASK] = [request.task]
        return observation

    def _history_input(self, request: InferRequest) -> dict[str, Any]:
        history = self.observation_history
        if history is None:
            raise ValueError("Observation history is not enabled")
        steps = history.n_obs_steps
        state = np.asarray(request.state, dtype=np.float32)
        if state.shape != (steps, len(self.store.spec.joint_names)):
            raise ValueError("Invalid observation history state shape")
        observation: dict[str, Any] = {STATE: ObservationWindow(row[np.newaxis] for row in state)}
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
                # The export would drop them without a word and run unguided.
                raise ValueError(
                    "This model was exported without real-time chunking (RTC), so it cannot run with RTC: export it "
                    "with RTC enabled, or run it with sync or async execution"
                )
            return {}
        if rtc is None:
            raise ValueError(
                "This model was exported with real-time chunking (RTC), so it runs only with RTC execution: run it "
                "with RTC, or export it without RTC to use sync or async execution"
            )
        left_over = np.asarray(rtc.prev_chunk_left_over, dtype=self.rtc_dtypes[PREV_CHUNK_LEFT_OVER])
        if left_over.shape != self.rtc_chunk:
            raise ValueError(f"prev_chunk_left_over is {left_over.shape}; the export takes {self.rtc_chunk}")
        # Rank-0 arrays, not NumPy scalars: ONNX Runtime refuses scalars, and ExecuTorch hands inputs to from_numpy.
        return {
            PREV_CHUNK_LEFT_OVER: left_over[np.newaxis],
            INFERENCE_DELAY: np.array(rtc.inference_delay, dtype=self.rtc_dtypes[INFERENCE_DELAY]),
            MAX_GUIDANCE_WEIGHT: np.array(rtc.max_guidance_weight, dtype=self.rtc_dtypes[MAX_GUIDANCE_WEIGHT]),
            EXECUTION_HORIZON: np.array(rtc.execution_horizon, dtype=self.rtc_dtypes[EXECUTION_HORIZON]),
        }


@dataclass(frozen=True)
class InputFeature:
    """One of the manifest's input features, by name: what the runtime's mode check reads of it."""

    name: str


@dataclass(frozen=True)
class _ManifestAndGraph:
    """What ``check_export_mode`` reads of a model: the manifest's input features and the graph's adapter."""

    input_features: list[InputFeature]
    adapter: object


def check_graph(model: Predictor, feature_names: Sequence[str]) -> None:
    """Refuse an export whose graph takes other RTC inputs than its manifest lists, before it serves inference.

    The runtime refuses such an export in every mode (openvinotoolkit/physicalai#497); this is its own check, asked
    with the mode the manifest names, so only a broken export (or a manifest that lists some RTC inputs) fails it.
    Where the adapter names no inputs (torch) the manifest decides, and nothing is refused here.

    Raises:
        ExecutionModeError: The graph disagrees with the manifest, or the manifest lists only some RTC inputs.
    """
    from physicalai.runtime.execution.base import check_export_mode

    view = _ManifestAndGraph([InputFeature(name) for name in feature_names], getattr(model, "adapter", None))
    if feature_names:
        check_export_mode(view, "Studio", rtc=any(name in RTC_INPUTS for name in feature_names))


def graph_inputs(model: Predictor) -> list[str] | None:
    """The input names the loaded graph takes, as its adapter reports them; ``None`` where it names none (torch)."""
    names = getattr(getattr(model, "adapter", None), "input_names", None)
    return [str(name) for name in names] if isinstance(names, list | tuple) and names else None


class ModelReady(CommandDone):
    """The worker's answer once its model is loaded."""

    graph_inputs: list[str] | None = None
    """The loaded graph's input names, ``None`` when its adapter names none (torch). ``physicalai.runtime``'s mode
    check compares them with the manifest's RTC inputs, so the parent reports them to it as the adapter would."""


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
                )
                bus.serve(INFER, InferRequest, inference.infer)
                bus.serve(RESET, Empty, inference.reset)
                ready = ModelReady(graph_inputs=graph_inputs(model))
                bus.serve(READY, Empty, lambda _request: ready)
                yield inference
        finally:
            store.close()

    async def run_loop(self, context: Inference) -> None:  # noqa: ARG002
        # Requests are served on this loop; nothing else to do between them.
        while not self.should_stop():
            await self.sleep(0.1)
