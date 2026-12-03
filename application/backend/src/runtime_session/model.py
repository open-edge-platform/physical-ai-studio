"""A model loaded into a session: inference in its own process, called like a local model.

A :class:`ProcessModel` starts a ``ModelWorker`` that loads one of the model's
exports, and reports as ``model`` on the session's bus. To ``ModelControl``'s
executor it is the model itself: ``predict_action_chunk`` sends the state and
the task to the worker, which adds the frames from the store unless the request
already carries a selected observation-history window, and returns the
whole chunk. Queueing it, smoothing and deciding when to ask again stays with
the executor, as ``physicalai.runtime`` runs it.
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
from contextlib import AsyncExitStack
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from physicalai.inference.manifest import ObservationHistorySpec

from runtime_session.bus import Bus, publish_status, until_serving
from schemas.model_export import VariantId
from schemas.runtime_session import (
    AttentionSnapshot,
    CommandDone,
    IntrospectionCapabilities,
    SessionModel,
    VisionMapOptions,
)
from services.model_service import ModelService
from workers import model_worker as model_rpc
from workers.model_worker import ActionChunk, InferRequest, ModelWorker

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from runtime_session.store import FeatureSpec, Store
    from schemas.model import Model

COMPONENT = "model"
"""What a loaded model reports as."""

_READY_S = 10.0
"""How long a loaded model's worker has to answer on the bus."""

_INFER_S = 30.0
"""A backstop for one inference; a slow first one compiles."""

_CONFIGURE_VISION_S = 300.0
"""Static backends (e.g. OpenVINO) recompile the full graph when vision taps change."""

_IMAGES = "images"


@dataclass(frozen=True)
class ModelInputs:
    """What an export takes, from its manifest: the state's size, the cameras it reads and the tasks it knows."""

    state_size: int
    images: dict[str, str]
    """Model input name to the store camera it reads."""
    tasks: tuple[str, ...] = ()
    """The only tasks a policy trained on a fixed set takes, such as a multi-task ACT; empty if any text goes."""
    observation_history: ObservationHistorySpec | None = None


def model_inputs(export_dir: Path, spec: FeatureSpec) -> ModelInputs:
    """What the export at ``export_dir`` reads from a store with ``spec``.

    Raises:
        ValueError: The export needs joints or cameras ``spec`` lacks.
    """
    manifest = json.loads((export_dir / "manifest.json").read_text())
    features = [feature["init_args"] for feature in manifest["model"]["input_features"]]
    reasons: list[str] = []
    state_size = 0
    images: dict[str, str] = {}
    for feature in features:
        name: str = feature["name"]
        if feature["ftype"] == "STATE":
            state_size = int(feature["shape"][0])
            if state_size != len(spec.joint_names):
                reasons.append(f"it takes {state_size} joints, the follower has {len(spec.joint_names)}")
        elif feature["ftype"] == "VISUAL":
            camera = name.removeprefix(f"{_IMAGES}.") if name != _IMAGES else next(iter(spec.observations), "")
            # shortcut: checks the camera is there, not its resolution; the export may resize. Compare once manifests
            # say what they resize from.
            if camera not in spec.observations:
                reasons.append(f"it reads camera {camera or name!r}, which the environment lacks")
            images[name] = camera
    if reasons:
        raise ValueError("The model does not fit this environment: " + "; ".join(reasons))
    tasks = next(
        (spec["tasks"] for spec in manifest["model"].get("preprocessors", []) if spec["type"] == "task_index"), ()
    )
    history = manifest["model"].get("observation_history")
    return ModelInputs(
        state_size,
        images,
        tuple(tasks),
        ObservationHistorySpec.model_validate(history) if history is not None else None,
    )


class ProcessModel:
    """A model's export loaded in a ``ModelWorker``.

    ``async with`` starts the worker, waits until the model is loaded and answers,
    and reports ``running``; leaving stops it and reports ``stopped``. A worker
    that dies is reported ``failed``.
    """

    def __init__(
        self, model: Model, session_id: str, store: Store, *, backend: str, device: str, variant: VariantId = "original"
    ) -> None:
        if backend not in model.available_backends:
            raise ValueError(f"Model {model.name!r} has no {backend} export; it has {model.available_backends}")
        export_dir = ModelService.resolve_export(model, backend, variant)
        self.export_dir = export_dir
        self.variant = variant
        self.model = model
        self.backend = backend
        self.device = device
        self.inputs = model_inputs(export_dir, store.spec)
        self._spec = store.spec
        self._history_prefix = f"pai-{os.getpid()}-{secrets.token_hex(4)}-"
        self._worker = ModelWorker(
            export_dir,
            backend=backend,
            device=device,
            session_id=session_id,
            store_name=store.name,
            spec=store.spec,
            images=self.inputs.images,
            policy_name=model.policy,
            observation_history=self.inputs.observation_history,
            history_prefix=self._history_prefix,
        )
        self.introspection = IntrospectionCapabilities()
        self.on_attention: Callable[[AttentionSnapshot], None] | None = None
        self.vision_map_options: VisionMapOptions | None = None
        self._session_id = session_id
        self._bus: Bus | None = None
        self._stack: AsyncExitStack | None = None
        self._started = False

    def state(self) -> SessionModel:
        return SessionModel(
            model_id=self.model.id,
            name=self.model.name,
            backend=self.backend,
            device=self.device,
            tasks=list(self.inputs.tasks),
            variant=self.variant,
            introspection=self.introspection,
            vision_maps=self.vision_map_options,
        )

    @property
    def observation_history(self) -> ObservationHistorySpec | None:
        """Read by ``PolicySource`` to collect history windows."""
        return self.inputs.observation_history

    async def __aenter__(self) -> Self:
        """Start the worker and wait until the model is loaded.

        Raises:
            WorkerStartupError: The model could not be loaded.
        """
        async with AsyncExitStack() as stack:
            bus = stack.enter_context(Bus.join(self._session_id))
            publish_status(bus, COMPONENT, "starting")
            stack.callback(self._report_stopped, bus)
            try:
                await stack.enter_async_context(self._worker)
                await until_serving(bus, model_rpc.READY, model_rpc.Empty(), CommandDone, within=_READY_S)
                self.introspection = await bus.request(
                    model_rpc.CAPABILITIES, model_rpc.Empty(), IntrospectionCapabilities, timeout=_READY_S
                )
            except Exception as error:
                publish_status(bus, COMPONENT, "failed", str(error))
                raise
            watch = asyncio.create_task(self._report_death(bus))
            stack.callback(watch.cancel)
            publish_status(bus, COMPONENT, "running")
            self._started = True
            self._bus = bus
            self._stack = stack.pop_all()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        stack, self._stack, self._bus = self._stack, None, None
        if stack is not None:
            await stack.aclose()

    # What an executor calls, from its own thread.

    def predict_action_chunk(self, observation: dict[str, Any]) -> np.ndarray:
        """Infer from the selected history, or state/task with the store's latest frames.

        Raises:
            BusRequestError: The model failed on it.
            NoResponderError: The model is no longer loaded.
        """
        task = observation.get(model_rpc.TASK)
        if self.inputs.observation_history is not None:
            return self._predict_history(observation, task[0] if task else None)
        request = InferRequest(
            state=np.asarray(observation[model_rpc.STATE])[0].tolist(),
            task=task[0] if task else None,
            vision_maps=self.vision_map_options,
        )
        chunk = self._loaded_bus().request_sync(model_rpc.INFER, request, ActionChunk, timeout=_INFER_S)
        if chunk.attention is not None and (sink := self.on_attention) is not None:
            sink(chunk.attention)
        return np.asarray(chunk.actions, dtype=np.float32)

    def _predict_history(self, observation: dict[str, Any], task: str | None) -> np.ndarray:
        history = self.inputs.observation_history
        if history is None:
            raise ValueError("Observation history is not enabled")
        steps = history.n_obs_steps
        state = observation[model_rpc.STATE]
        if (
            not isinstance(state, tuple)
            or len(state) != steps
            or any(frame.shape != (1, self.inputs.state_size) for frame in state)
        ):
            raise ValueError("Invalid observation history state selection")
        request = InferRequest(
            state=[frame[0].tolist() for frame in state],
            task=task,
            vision_maps=self.vision_map_options,
        )
        layout, size = model_rpc.history_image_layout(self._spec, self.inputs.images, steps)
        block = None
        try:
            if size:
                block = shared_memory.SharedMemory(
                    name=self._history_prefix + secrets.token_hex(4), create=True, size=size
                )
                request.history_images = block.name
                for name, (shape, offset) in layout.items():
                    camera = self.inputs.images[name]
                    # Runtime collapses a single selected camera to plain "images".
                    key = _IMAGES if len(set(self.inputs.images.values())) == 1 else f"{_IMAGES}.{camera}"
                    window = observation.get(key)
                    if (
                        not isinstance(window, tuple)
                        or len(window) != steps
                        or any(frame.shape != shape[1:] or frame.dtype != np.uint8 for frame in window)
                    ):
                        raise ValueError(f"Invalid observation history image selection for {camera!r}")
                    np.ndarray(shape, np.uint8, block.buf, offset)[...] = window
            chunk = self._loaded_bus().request_sync(model_rpc.INFER, request, ActionChunk, timeout=_INFER_S)
            if chunk.attention is not None and (sink := self.on_attention) is not None:
                sink(chunk.attention)
            return np.asarray(chunk.actions, dtype=np.float32)
        finally:
            if block is not None:
                try:
                    block.close()
                finally:
                    block.unlink()

    async def configure_vision(self, options: VisionMapOptions | None) -> None:
        """Install or tear down vision taps in the worker before playback (may recompile on OpenVINO)."""
        await self._loaded_bus().request(
            model_rpc.SET_VISION,
            model_rpc.VisionRequest(vision_maps=options),
            CommandDone,
            timeout=_CONFIGURE_VISION_S,
        )

    def reset(self) -> None:
        self._loaded_bus().request_sync(model_rpc.RESET, model_rpc.Empty(), CommandDone, timeout=_INFER_S)

    def _loaded_bus(self) -> Bus:
        if self._bus is None:
            raise RuntimeError(f"Model {self.model.name!r} is not loaded")
        return self._bus

    async def _report_death(self, bus: Bus) -> None:
        await self._worker.wait_stopped()
        publish_status(bus, COMPONENT, "failed", self._worker.failure or "stopped unexpectedly")

    def _report_stopped(self, bus: Bus) -> None:
        # A worker that failed stays reported failed.
        if self._started and self._worker.failure is None:
            publish_status(bus, COMPONENT, "stopped")
