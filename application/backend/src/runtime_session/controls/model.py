from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from physicalai.capture.frame import Frame
from physicalai.runtime import AsyncExecution, ChunkedActionQueue, LerpSmoother, PolicySource, SyncExecution
from physicalai.runtime.events import TickEvent

from runtime_session.controls.base import Control
from runtime_session.store import ACTION, STATE

if TYPE_CHECKING:
    import numpy as np

    from runtime_session.model import ProcessModel
    from runtime_session.rerun import RerunObserver, _ModelEvents
    from runtime_session.store import Store
    from schemas.runtime_session import AttentionSnapshot, ModelControlConfig, VisionMapOptions


@dataclass
class _Observation:
    """The follower's state as ``PolicySource`` takes it; selected cameras are passed separately."""

    joint_positions: np.ndarray
    timestamp: float
    sensor_data: dict[str, np.ndarray] | None = None
    images: dict[str, Any] | None = field(default=None)

    @property
    def state(self) -> np.ndarray:
        return self.joint_positions


class ModelControl(Control):
    """Command whatever the loaded model's executor gives for the follower's state, at ``hz``.

    ``physicalai.runtime``'s ``PolicySource`` decides when to ask the model for a
    chunk, queues and smooths it, as an exported runtime does; only the model
    runs in its own process. With ``async`` execution the chunk is requested on the executor's
    own thread while the queue keeps playing.

    A model can command a pose far from where the follower is (its rest pose,
    say), so for the first ``grace_s`` each action is stamped due at the end of
    it: the robot worker closes the gap over that time rather than jumping. The
    model keeps running on the measured state meanwhile.
    """

    def __init__(
        self, store: Store, model: ProcessModel, config: ModelControlConfig, *, observer: RerunObserver | None = None
    ) -> None:
        if model.inputs.state_size != len(store.spec.joint_names):
            raise ValueError("The loaded model does not fit the follower")
        if model.inputs.tasks and config.task not in model.inputs.tasks:
            raise ValueError(f"Pick one of the model's tasks: {', '.join(model.inputs.tasks)}")
        if config.vision_maps is not None and config.vision_maps.source not in model.introspection.sources:
            raise ValueError("The loaded model does not support the requested vision map")
        super().__init__(store, config, name="ModelControl", hz=config.hz)
        execution = (
            AsyncExecution(request_threshold=config.execution.request_threshold)
            if config.execution.mode == "async"
            else SyncExecution(request_threshold=config.execution.request_threshold)
        )
        self.source = PolicySource(
            cast("Any", model), execution, ChunkedActionQueue(smoother=LerpSmoother()), task=config.task or None
        )
        self._cameras = tuple(dict.fromkeys(model.inputs.images.values())) if model.inputs.observation_history else ()
        self.step = 0
        self.grace_s = config.grace_s
        self.started_at = 0.0
        self._model = model
        self._initial_vision_options = config.vision_maps
        self.attention: AttentionSnapshot | None = None
        self._observer = observer
        self._events: _ModelEvents | None = None

    def on_start(self) -> None:
        self.started_at = time.monotonic()
        self._events = self._observer.control_events(self.hz, self.grace_s) if self._observer is not None else None
        session_id = self._observer.session_id if self._observer is not None else ""
        self._model.vision_map_options = self._initial_vision_options
        self._model.on_attention = self._publish_attention
        self.source.connect(bus=cast("Any", self._events), session_id=session_id)

    def on_stop(self) -> None:
        self.source.disconnect()
        self._model.on_attention = None
        self.attention = None

    def set_vision_maps(self, options: VisionMapOptions | None) -> None:
        """Update introspection options live without interrupting playback."""
        self._model.vision_map_options = options
        if options is None:
            self.attention = None
            if self._events is not None:
                self._events.emit_attention(None)

    def _publish_attention(self, snapshot: AttentionSnapshot) -> None:
        if self._model.vision_map_options is None:
            return
        self.attention = snapshot
        if self._events is not None:
            self._events.emit_attention(snapshot)

    def on_tick(self) -> None:
        started = time.monotonic()
        state = self.store.read(STATE)
        if state is None:
            return  # nothing to infer from until the follower is measured
        observation = _Observation(state.value, state.timestamp)
        frames = {}
        for camera in self._cameras:
            sample = self.store.read_observation(camera)
            if sample is None:
                raise RuntimeError(f"Camera {camera!r} has no frame yet")
            frames[camera] = Frame(sample.value, sample.timestamp, self.step)
        if self._events is not None:
            self._events.step = self.step
        action = self.source.update(observation, frames, self.step)
        due = max(time.monotonic() + 1 / self.hz, self.started_at + self.grace_s)
        self.store.write(ACTION, action, timestamp=due)
        if self._events is not None:
            duration = time.monotonic() - started
            self._events.emit_tick(
                TickEvent(
                    session_id=self._events.observer.session_id,
                    step=self.step,
                    timestamp=time.time(),
                    robot_state=cast("Any", observation),
                    camera_frames={},  # The observer copies the latest frames off the control thread.
                    action_sent=action.copy(),  # A target; the robot worker owns interpolation.
                    loop_duration_s=duration,
                    sleep_time_s=max(0.0, 1 / self.hz - duration),
                    stale_obs=started - state.timestamp > 2 / self.hz,
                )
            )
        self.step += 1
