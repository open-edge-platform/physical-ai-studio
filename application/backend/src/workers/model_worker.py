"""Run a model's inference in the model worker's own process.

The worker loads one of a model's exports and serves ``rpc/model/infer``: the
request carries the state and the task, the worker adds each camera's latest
frame from the store, and replies with the whole action chunk. What to do with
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
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from pydantic import BaseModel

from runtime_session.bus import Bus
from runtime_session.store import FeatureSpec, Store
from schemas.runtime_session import CommandDone
from workers.base import ProcessWorker

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping
    from pathlib import Path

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
    state: list[float]
    task: str | None = None
    rtc: RtcInputs | None = None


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
    rtc_required: bool = True
    """The graph is known to take the RTC inputs. ``False`` when only the manifest says so (an adapter that names
    no inputs, such as torch): the RTC inputs are fed when sent, and nothing is refused when they are not."""

    def infer(self, request: InferRequest) -> ActionChunk:
        observation: dict[str, Any] = {STATE: np.array([request.state], dtype=np.float32)}
        observation.update(self._rtc_inputs(request.rtc))
        for name, camera in self.images.items():
            frame = self.store.read_observation(camera)
            if frame is None:
                raise RuntimeError(f"Camera {camera!r} has no frame yet")
            observation[name] = frame.value[np.newaxis]
        if request.task is not None:
            observation[TASK] = [request.task]
        return ActionChunk(actions=np.asarray(self.model.predict_action_chunk(observation)).tolist())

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
            if not self.rtc_required:
                return {}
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


def check_graph(model: Predictor, rtc_chunk: tuple[int, int] | None) -> bool:
    """Whether the loaded graph takes RTC's inputs, where its adapter says; else what the manifest says.

    A graph with none of them runs as a plain export even under a stale manifest that lists them.

    Raises:
        ValueError: The graph takes some RTC inputs but not all, which nothing can feed.
    """
    names = getattr(getattr(model, "adapter", None), "input_names", None)
    if not names:
        return rtc_chunk is not None
    takes = [name for name in RTC_INPUTS if name in names]
    if takes and len(takes) < len(RTC_INPUTS):
        missing = [name for name in RTC_INPUTS if name not in names]
        raise ValueError(
            f"The export's graph takes some RTC inputs but does not take {', '.join(missing)}: "
            "re-export the policy with RTC enabled, or without RTC"
        )
    return bool(takes) and rtc_chunk is not None


class ModelReady(CommandDone):
    """The worker's answer once its model is loaded."""

    rtc: bool = False
    """The worker feeds RTC's inputs when sent. ``False`` for a plain graph, even under a manifest that lists them."""
    rtc_verified: bool = True
    """``rtc`` comes from the graph. ``False`` when only the manifest says the export takes RTC inputs, because the
    adapter names no inputs (torch): whether the policy uses them could not be checked."""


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
                rtc_chunk = self.rtc_chunk if check_graph(model, self.rtc_chunk) else None
                # Without graph input names, an RTC manifest sizes the RTC inputs but proves nothing.
                verified = rtc_chunk is None or bool(getattr(getattr(model, "adapter", None), "input_names", None))
                inference = Inference(model, store, self.images, rtc_chunk, self.rtc_dtypes, rtc_required=verified)
                bus.serve(INFER, InferRequest, inference.infer)
                bus.serve(RESET, Empty, inference.reset)
                ready = ModelReady(rtc=rtc_chunk is not None, rtc_verified=verified)
                bus.serve(READY, Empty, lambda _request: ready)
                yield inference
        finally:
            store.close()

    async def run_loop(self, context: Inference) -> None:  # noqa: ARG002
        # Requests are served on this loop; nothing else to do between them.
        while not self.should_stop():
            await self.sleep(0.1)
