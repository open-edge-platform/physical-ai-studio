from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from physicalai.runtime import (
    AsyncExecution,
    ChunkedActionQueue,
    LerpSmoother,
    PolicySource,
    RTCActionQueue,
    RTCExecution,
    SyncExecution,
)
from physicalai.runtime.events import TickEvent

from runtime_session.controls.base import Control
from runtime_session.store import ACTION, STATE
from workers.model_worker import RTC_INPUTS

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
    """The follower's state as ``PolicySource`` takes it; the model worker adds the frames from the store."""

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
        if model.inputs.state_size != len(store.spec.joint_names):
            raise ValueError("The loaded model does not fit the follower")
        if model.inputs.tasks and config.task not in model.inputs.tasks:
            raise ValueError(f"Pick one of the model's tasks: {', '.join(model.inputs.tasks)}")
        super().__init__(store, config, name="ModelControl", hz=config.hz)
        self.model = model
        execution, queue = _execution(model, config)
        self._rtc = isinstance(execution, RTCExecution)
        self._queue = queue
        self.source = PolicySource(cast("Any", model), execution, queue, task=config.task or None)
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
        if self._events is not None:
            self._events.step = self.step
        try:
            action = self.source.update(observation, {}, self.step)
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
    """``RTCActionQueue`` that remembers how many actions of its last chunk it dropped on the merge.

    ``RTCExecution`` reports every chunk with offset 0, though the merge drops the actions played while it was
    inferred; Rerun would plot those as still to come. RTC's prediction plots are approximate in time: they are
    placed at the control step when RTC reports the chunk, not when the merge or the first pop happened, so they
    can sit early or late by an unbounded number of ticks. Exact steps need the Runtime to report the merge itself
    (a follow-up to openvinotoolkit/physicalai#482).
    """

    def __init__(self) -> None:
        super().__init__()
        self._last: tuple[np.ndarray, int] | None = None

    def merge(self, raw: np.ndarray, processed: np.ndarray, action_index_before_inference: int | None = None) -> None:
        super().merge(raw, processed, action_index_before_inference)
        # Only RTC's thread merges, and a pop moves the cursor, not the installed chunk.
        with self._lock:
            installed = 0 if self._processed is None else len(self._processed)
        self._last = (processed, len(processed) - installed)

    def dropped_from(self, chunk: np.ndarray) -> int | None:
        """How many leading actions of ``chunk`` the last merge dropped, if ``chunk`` is the one it merged."""
        last = self._last
        return last[1] if last is not None and last[0] is chunk else None


_EXECUTIONS = {"sync": "SyncExecution", "async": "AsyncExecution", "rtc": "RTCExecution"}


def mode_mismatch(model: ProcessModel, mode: str) -> str | None:
    """Why the loaded ``model`` cannot run in ``mode``, or ``None`` if it can.

    The verdict and the text are those of ``physicalai.runtime``'s ``check_export_mode``, which every execution's
    ``start()`` raises as ``ExecutionModeError`` (openvinotoolkit/physicalai#497), so the UI reads the same whichever
    of the two refuses first. The manifest's input features decide; a graph whose adapter names its inputs must take
    the same RTC inputs, or the export is broken and runs in no mode. Where the manifest lists no input features the
    runtime only warns, and so nothing is refused here.
    """
    execution = _EXECUTIONS[mode]
    names = {feature.name for feature in model.input_features}
    if not names:
        return None
    rtc_inputs = [name for name in RTC_INPUTS if name in names]
    if graph := model.adapter.input_names:  # empty (torch): the manifest decides
        graph_rtc_inputs = [name for name in RTC_INPUTS if name in graph]
        if graph_rtc_inputs != rtc_inputs:
            return (
                f"This model's export is broken, so {execution} cannot run it: its manifest lists"
                f" {_rtc_listing(rtc_inputs)} in its input features, but its graph takes"
                f" {_rtc_listing(graph_rtc_inputs)}. Export the model again."
            )
    if rtc_inputs and len(rtc_inputs) < len(RTC_INPUTS):
        return (
            f"This model's manifest lists only some of the real-time chunking (RTC) inputs ({', '.join(rtc_inputs)})"
            f" in its input features, so {execution} cannot run it: an RTC export lists all of"
            f" {', '.join(RTC_INPUTS)}, and an export without RTC lists none. Export the model again."
        )
    if mode == "rtc" and not rtc_inputs:
        return (
            "This model was exported without real-time chunking (RTC), so RTCExecution cannot run it: its manifest"
            f" lists none of the RTC inputs ({', '.join(RTC_INPUTS)}). Export it with RTC enabled, or run it with"
            " SyncExecution or AsyncExecution."
        )
    if mode != "rtc" and rtc_inputs:
        return (
            f"This model was exported with real-time chunking (RTC), so {execution} cannot run it: its manifest lists"
            f" the RTC inputs ({', '.join(rtc_inputs)}). Run it with RTCExecution, or export it without RTC to use"
            " SyncExecution or AsyncExecution."
        )
    return None


def _rtc_listing(names: list[str]) -> str:
    return f"the RTC inputs {', '.join(names)}" if names else "none of the RTC inputs"


def check_execution(model: ProcessModel, config: ModelControlConfig) -> None:
    """Refuse an execution mode the loaded export cannot run, before anything is stopped for it.

    An RTC export runs only with ``rtc``, an export without RTC inputs only with ``sync`` or ``async``, and an export
    whose graph does not take the RTC inputs its manifest lists in no mode.

    Raises:
        ValueError: The mode does not match the export (see ``mode_mismatch``), or the RTC horizon is more than
            the export's chunk has room for.
    """
    settings = config.execution
    if (mismatch := mode_mismatch(model, settings.mode)) is not None:
        raise ValueError(mismatch)
    if settings.mode != "rtc":
        return
    if model.inputs.rtc_chunk is None:  # a manifest without input features, which the runtime would only warn about
        raise ValueError(
            "This model's manifest lists no input features, so RTCExecution cannot size the RTC inputs for it. Export "
            "it again with RTC enabled."
        )
    chunk_size = model.inputs.rtc_chunk[0]
    if settings.execution_horizon is not None and settings.execution_horizon > chunk_size // 2:
        raise ValueError(f"The RTC horizon is at most half the chunk: {settings.execution_horizon} > {chunk_size // 2}")


def rtc_horizon(model: ProcessModel, config: ModelControlConfig) -> int:
    """The RTC horizon ``config`` asks for, or 25 (the reBot trials'), capped at half the export's chunk."""
    chunk_size = cast("tuple[int, int]", model.inputs.rtc_chunk)[0]
    return config.execution.execution_horizon or min(_DEFAULT_HORIZON, chunk_size // 2)


def _execution(model: ProcessModel, config: ModelControlConfig) -> tuple[Execution, ActionQueue]:
    """The executor and queue for ``config``'s mode.

    Raises:
        ValueError: See ``check_execution``.
    """
    check_execution(model, config)
    settings = config.execution
    if settings.mode != "rtc":
        cls = AsyncExecution if settings.mode == "async" else SyncExecution
        return cls(request_threshold=settings.request_threshold), ChunkedActionQueue(smoother=LerpSmoother())
    rtc_chunk = cast("tuple[int, int]", model.inputs.rtc_chunk)  # check_execution refused an export without it
    execution = RTCExecution(
        chunk_size=rtc_chunk[0],
        execution_horizon=rtc_horizon(model, config),
        fps=config.hz,
        max_guidance_weight=settings.max_guidance_weight,
        # The horizon plus the delay RTC measures itself, from each observation to its chunk's delivery.
        queue_threshold=None,
    )
    return execution, _RTCQueue()
