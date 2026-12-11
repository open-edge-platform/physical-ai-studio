"""Run a model's inference in the model worker's own process.

The worker loads one of a model's exports and serves ``rpc/model/infer``: the
request carries the state and the task, the worker adds each camera's latest
frame from the store (or copies the request's selected history), and replies
with the whole action chunk. What to do with
the chunk (queueing, smoothing, when to ask again) is up to the executor in the
session's ``ModelControl``, which keeps writing ``action`` itself.

Its own process, because preprocessing and the runtimes' Python side hold the
GIL for long stretches, which would stall the API process's event loop.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from multiprocessing import shared_memory
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from loguru import logger
from physicalai.inference.preprocessors.observation_history import ObservationWindow
from pydantic import BaseModel

from runtime_session.bus import Bus
from runtime_session.store import FeatureSpec, Store
from schemas.runtime_session import AttentionSnapshot, CommandDone, IntrospectionCapabilities, VisionMapOptions
from workers.base import ProcessWorker

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping
    from pathlib import Path

    from physicalai.inference.manifest import ObservationHistorySpec
    from physicalai.introspection import VisionMaps

INFER = "rpc/model/infer"
RESET = "rpc/model/reset"
READY = "rpc/model/ready"
CAPABILITIES = "rpc/model/capabilities"

# The model input names physicalai.inference expects.
STATE = "state"
TASK = "task"


class Empty(BaseModel):
    pass


def _torch_policy(model: Any) -> Any:
    """Return the loaded PyTorch ``Policy`` when ``model`` wraps a :class:`TorchAdapter`, else ``None``."""
    from physicalai.inference.adapters.pytorch import TorchAdapter

    adapter = getattr(model, "adapter", None)
    return adapter.policy if isinstance(adapter, TorchAdapter) else None


class InferRequest(BaseModel):
    state: list[float] | list[list[float]]
    task: str | None = None
    history_images: str | None = None
    vision_maps: VisionMapOptions | None = None
    """How to make the vision maps for this inference; ``None`` for none."""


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
    attention: AttentionSnapshot | None = None
    """Per-chunk introspection snapshot (heatmaps, modality shares, prompt words), if requested."""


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
    observation_history: ObservationHistorySpec | None = None
    history_prefix: str = ""
    policy_name: str = ""
    backend: str = "torch"
    vision: VisionMaps | None = field(default=None, init=False)
    _hook_mode: tuple[bool, bool] | None = field(default=None, init=False)
    """``(enabled, attention_hooked)`` currently installed on ``model``; avoids re-hooking on layer/head tweaks."""
    _capture_failed: bool = field(default=False, init=False)

    def capabilities(self, _request: Empty | None = None) -> IntrospectionCapabilities:
        from physicalai.introspection import capabilities_of

        policy = _torch_policy(self.model)
        if policy is None:
            return IntrospectionCapabilities()
        caps = capabilities_of(policy, policy_name=self.policy_name, has_images=bool(self.images))
        return IntrospectionCapabilities.model_validate(caps.model_dump())

    def set_vision_options(self, options: VisionMapOptions | None) -> None:
        """Install Torch hooks only when enable/source mode changes; layer/head edits never re-hook."""
        from physicalai.introspection import attach

        desired: tuple[bool, bool] | None = (True, options.source == "attention") if options is not None else None
        if desired == self._hook_mode:
            return
        if self.vision is not None:
            self.vision.close()
            self.vision = None
        self._hook_mode = desired
        self._capture_failed = False
        if desired is not None and (policy := _torch_policy(self.model)) is not None:
            self.vision = attach(policy, attention=desired[1], policy_name=self.policy_name)

    def infer(self, request: InferRequest) -> ActionChunk:
        from physicalai.introspection import VisionMapOptions as LibVisionMapOptions

        if self.observation_history is not None:
            observation: dict[str, Any] = self._history_input(request)
        else:
            if request.history_images is not None or np.asarray(request.state).ndim != 1:
                raise ValueError("Unexpected observation history request")
            observation = {STATE: np.array([request.state], dtype=np.float32)}
            for name, camera in self.images.items():
                frame = self.store.read_observation(camera)
                if frame is None:
                    raise RuntimeError(f"Camera {camera!r} has no frame yet")
                observation[name] = frame.value[np.newaxis]
            if request.task is not None:
                observation[TASK] = [request.task]
        self.set_vision_options(request.vision_maps)
        try:
            actions = np.asarray(self.model.predict_action_chunk(observation)).tolist()
        except Exception:
            if self.vision is not None:
                self.vision.data.clear()
            raise
        if self.vision is None or self._capture_failed or request.vision_maps is None:
            return ActionChunk(actions=actions)
        try:
            cameras = {camera: self.store.spec.observations[camera] for camera in self.images.values()}
            lib_options = LibVisionMapOptions.model_validate(request.vision_maps.model_dump())
            snapshot = self.vision.drain(cameras, lib_options)
            has_data = bool(snapshot.vision_maps or snapshot.modality_shares or snapshot.token_attention)
            return ActionChunk(
                actions=actions,
                attention=AttentionSnapshot.model_validate(snapshot.model_dump()) if has_data else None,
            )
        except Exception:
            logger.exception("Could not render vision maps; disabling capture until toggled")
            self.vision.close()
            self.vision = None
            self._capture_failed = True
            return ActionChunk(actions=actions)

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


class ModelWorker(ProcessWorker[Inference]):
    ready_timeout_s = 300.0
    """Loading compiles or moves the model onto its device, which can take minutes."""

    def __init__(  # noqa: PLR0913
        self,
        export_dir: Path,
        *,
        backend: str,
        device: str,
        session_id: str,
        store_name: str,
        spec: FeatureSpec,
        images: Mapping[str, str],
        policy_name: str = "",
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
        self.policy_name = policy_name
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
                inference = Inference(
                    self.open_model(),
                    store,
                    self.images,
                    self.observation_history,
                    self.history_prefix,
                    policy_name=self.policy_name,
                    backend=self.backend,
                )
                bus.serve(INFER, InferRequest, inference.infer)
                bus.serve(RESET, Empty, inference.reset)
                bus.serve(READY, Empty, lambda _request: CommandDone())
                bus.serve(CAPABILITIES, Empty, inference.capabilities)
                try:
                    yield inference
                finally:
                    inference.set_vision_options(None)
        finally:
            store.close()

    async def run_loop(self, context: Inference) -> None:  # noqa: ARG002
        # Requests are served on this loop; nothing else to do between them.
        while not self.should_stop():
            await self.sleep(0.1)
