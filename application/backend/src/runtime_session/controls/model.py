from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from physicalai.capture.frame import Frame
from physicalai.runtime import (
    AsyncExecution,
    ChunkedActionQueue,
    ExecutionModeError,
    LerpSmoother,
    PolicySource,
    RTCActionQueue,
    RTCExecution,
    SyncExecution,
)
from physicalai.runtime.events import TickEvent
from physicalai.runtime.execution.base import check_export_mode

from runtime_session.controls.base import Control
from runtime_session.store import ACTION, STATE
from schemas.runtime_session import RTCExecutionConfig

if TYPE_CHECKING:
    import numpy as np
    from physicalai.runtime.execution.base import Execution
    from physicalai.runtime.execution.queue import ActionQueue

    from runtime_session.model import ProcessModel
    from runtime_session.rerun import RerunObserver, _ModelEvents
    from runtime_session.store import Store
    from schemas.runtime_session import ModelControlConfig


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
    own thread while the queue keeps playing. ``rtc`` does too, and guides each new chunk to
    continue the actions still queued. An export with RTC inputs runs only with ``rtc``, and one
    without them only with ``sync`` or ``async``.

    A model can command a pose far from where the follower is (its rest pose,
    say), so for the first ``grace_s`` each action is stamped due at the end of
    it: the robot worker closes the gap over that time rather than jumping. The
    model keeps running on the measured state meanwhile.
    """

    def __init__(
        self, store: Store, model: ProcessModel, config: ModelControlConfig, *, observer: RerunObserver | None = None
    ) -> None:
        if model.inputs.state_size and model.inputs.state_size != len(store.spec.joint_names):
            raise ValueError("The loaded model does not fit the follower")
        if model.inputs.tasks and config.task not in model.inputs.tasks:
            raise ValueError(f"Pick one of the model's tasks: {', '.join(model.inputs.tasks)}")
        super().__init__(store, config, name="ModelControl", hz=config.hz)
        self.model = model
        execution, queue = _execution(model, config)
        self._rtc = isinstance(execution, RTCExecution)
        self._queue = queue
        self.source = PolicySource(cast("Any", model), execution, queue, task=config.task or None)
        self._cameras = tuple(dict.fromkeys(model.inputs.images.values())) if model.inputs.observation_history else ()
        self.step = 0
        self.grace_s = config.grace_s
        self.started_at = 0.0
        self._observer = observer
        self._events: _ModelEvents | None = None

    def on_start(self) -> None:
        self.started_at = time.monotonic()
        self._events = self._observer.control_events(self.hz, self.grace_s) if self._observer is not None else None
        if self._events is not None and isinstance(self._queue, _RTCQueue):
            self._events.dropped_from = self._queue.dropped_from
        session_id = self._observer.session_id if self._observer is not None else ""
        self.source.connect(bus=cast("Any", self._events), session_id=session_id)

    def on_stop(self) -> None:
        self.source.disconnect()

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
        try:
            action = self.source.update(observation, frames, self.step)
        except Exception as error:
            # RTC runs the model on its own thread and fails with its own summary; say what the model said.
            # Sync and Async report the model's error themselves, so theirs is left as it is.
            if self._rtc and (cause := self.model.last_error) is not None and cause is not error:
                raise cause from error
            raise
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


_DEFAULT_HORIZON = 25


class _RTCQueue(RTCActionQueue):
    """``RTCActionQueue`` that tracks how many leading actions its last merge dropped for Rerun plots.

    ``RTCExecution`` emits every chunk with offset 0; trimming the dropped prefix avoids plotting
    already-played actions as future predictions (approximate in step alignment until Runtime reports
    the merge step directly).
    """

    def __init__(self) -> None:
        super().__init__()
        self._last: tuple[np.ndarray, int] | None = None

    def merge(self, raw: np.ndarray, processed: np.ndarray, action_index_before_inference: int | None = None) -> None:
        super().merge(raw, processed, action_index_before_inference)
        with self._lock:
            installed = 0 if self._processed is None else len(self._processed)
        self._last = (processed, len(processed) - installed)

    def dropped_from(self, chunk: np.ndarray) -> int | None:
        last = self._last
        return last[1] if last is not None and last[0] is chunk else None


_EXECUTIONS = {"sync": "SyncExecution", "async": "AsyncExecution", "rtc": "RTCExecution"}


def check_execution(model: ProcessModel, config: ModelControlConfig) -> None:
    """Validate that ``config``'s execution mode and RTC horizon fit ``model``.

    Raises:
        ValueError: Mode does not match the export, or the RTC horizon exceeds half the chunk.
    """
    settings = config.execution
    try:
        check_export_mode(model, _EXECUTIONS[settings.mode], rtc=settings.mode == "rtc")
    except ExecutionModeError as refusal:
        raise ValueError(str(refusal)) from refusal
    if not isinstance(settings, RTCExecutionConfig):
        return
    if model.inputs.rtc_chunk is None:
        raise ValueError(
            "This model's manifest lists no input features, so RTCExecution cannot size the RTC inputs for it. Export "
            "it again with RTC enabled."
        )
    max_horizon = model.inputs.rtc_chunk[0] // 2
    if settings.execution_horizon is not None and settings.execution_horizon > max_horizon:
        raise ValueError(f"The RTC horizon is at most half the chunk: {settings.execution_horizon} > {max_horizon}")


def _execution(model: ProcessModel, config: ModelControlConfig) -> tuple[Execution, ActionQueue]:
    """Build the executor and action queue for ``config``."""
    check_execution(model, config)
    settings = config.execution
    if not isinstance(settings, RTCExecutionConfig):
        cls = AsyncExecution if settings.mode == "async" else SyncExecution
        return cls(request_threshold=settings.request_threshold), ChunkedActionQueue(smoother=LerpSmoother())
    chunk_size = cast("tuple[int, int]", model.inputs.rtc_chunk)[0]
    execution = RTCExecution(
        chunk_size=chunk_size,
        execution_horizon=settings.execution_horizon or min(_DEFAULT_HORIZON, chunk_size // 2),
        fps=config.hz,
        max_guidance_weight=settings.max_guidance_weight,
        queue_threshold=None,
    )
    return execution, _RTCQueue()
