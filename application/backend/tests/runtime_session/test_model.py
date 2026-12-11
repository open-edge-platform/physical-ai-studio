from __future__ import annotations

import asyncio
import itertools
import json
import os
import signal
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pytest
from loguru import logger
from physicalai.inference.manifest import ObservationHistorySpec
from physicalai.inference.preprocessors.observation_history import StackObservationHistory

from exceptions import ResourceInUseError, ResourceNotFoundError, RuntimeSessionCommandError
from runtime_session.bus import command_key
from runtime_session.controls.model import ModelControl, mode_mismatch
from runtime_session.model import GraphInputs, InputFeature, ModelInputs, ProcessModel, model_inputs
from runtime_session.session import RuntimeSession
from runtime_session.store import ACTION, STATE, FeatureSpec, ImageSpec, Store
from schemas.dataset import Dataset
from schemas.model import Model
from schemas.runtime_session import ExecutionConfig, ModelControlConfig, StartEpisodeCommand, TeleopControlConfig
from tests.workers.fake_dataset import FakeDatasetWorker
from tests.workers.fake_model import CHUNK, NO_FRAME, FakeModelWorker
from workers.base import WorkerStartupError
from workers.dataset_worker import RecordingStatus
from workers.model_worker import RTC_INPUTS

from .fixtures import make_environment, next_status, subscribe_statuses

if TYPE_CHECKING:
    from collections.abc import Iterator

SPEC = FeatureSpec(("shoulder_pan.pos", "gripper.pos"), {"cam 0": ImageSpec(120, 160, 3)})


def _export(
    path: Path,
    *,
    joints: int = 2,
    cameras: tuple[str, ...] = ("images.cam 0",),
    tasks: list[str] | None = None,
    rtc_chunk: int | None = None,
    history: dict | None = None,
) -> Path:
    features = [{"init_args": {"ftype": "STATE", "shape": [joints], "name": "state"}}]
    features += [{"init_args": {"ftype": "VISUAL", "shape": [3, 120, 160], "name": name}} for name in cameras]
    features.append({"init_args": {"ftype": "LANGUAGE", "shape": [48], "name": "task"}})
    if rtc_chunk is not None:  # as a pi05 export made with rtc_enabled lists them
        features.append(
            {"init_args": {"ftype": "COMMON", "shape": [rtc_chunk, joints], "name": "prev_chunk_left_over"}}
        )
        features += [
            {"init_args": {"ftype": "COMMON", "shape": [], "name": name}}
            for name in ("inference_delay", "max_guidance_weight", "execution_horizon")
        ]
    path.mkdir(parents=True)
    (path / "model.pt").write_bytes(b"fake")
    manifest: dict = {
        "model": {
            "artifacts": {"torch": "model.pt"},
            "input_features": features,
            "preprocessors": [{"type": "to_float_tensor"}],
        }
    }
    if tasks is not None:
        manifest["model"]["preprocessors"].append({"type": "task_index", "tasks": tasks})
    if history is not None:
        manifest["model"]["observation_history"] = history
        manifest["model"]["preprocessors"].insert(0, {"type": "stack_observation_history"})
    (path / "manifest.json").write_text(json.dumps(manifest))
    return path


def _model(tmp_path: Path, **export: object) -> Model:
    root = tmp_path / uuid4().hex
    _export(root / "exports" / "torch", **export)  # type: ignore[arg-type]
    return Model(id=uuid4(), name="Picker", path=str(root), policy="act", properties={}, project_id=uuid4())


@pytest.fixture
def fake_model_worker():
    with patch("runtime_session.model.ModelWorker", FakeModelWorker):
        yield


async def _until(condition, within: float = 10.0) -> None:
    deadline = time.monotonic() + within
    while not condition():
        assert time.monotonic() < deadline, "condition never held"
        await asyncio.sleep(0.02)


def test_an_export_reads_its_cameras_from_the_store(tmp_path: Path) -> None:
    assert model_inputs(_export(tmp_path / "a"), SPEC).images == {"images.cam 0": "cam 0"}
    # A single-camera export takes its one camera as plain "images".
    assert model_inputs(_export(tmp_path / "b", cameras=("images",)), SPEC).images == {"images": "cam 0"}


def test_an_export_trained_on_a_fixed_set_of_tasks_lists_them(tmp_path: Path) -> None:
    assert model_inputs(_export(tmp_path / "a"), SPEC).tasks == ()
    assert model_inputs(_export(tmp_path / "b", tasks=["pick", "place"]), SPEC).tasks == ("pick", "place")


def test_a_multi_task_model_only_runs_one_of_its_tasks() -> None:
    store = Store.create(FeatureSpec(("shoulder_pan.pos", "gripper.pos")), uuid4().hex)
    try:
        model = _FarModel()
        model.inputs = ModelInputs(state_size=2, images={}, tasks=("pick", "place"))
        with pytest.raises(ValueError, match="pick, place"):
            ModelControl(store, model, ModelControlConfig(task="dance"))  # type: ignore[arg-type]
        ModelControl(store, model, ModelControlConfig(task="place"))  # type: ignore[arg-type]
    finally:
        store.unlink()


def test_an_export_for_other_joints_or_cameras_does_not_fit(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="3 joints"):
        model_inputs(_export(tmp_path / "a", joints=3), SPEC)
    with pytest.raises(ValueError, match="camera 'wrist'"):
        model_inputs(_export(tmp_path / "b", cameras=("images.wrist",)), SPEC)


def test_an_export_with_rtc_inputs_says_its_chunk(tmp_path: Path) -> None:
    assert model_inputs(_export(tmp_path / "a", rtc_chunk=50), SPEC).rtc_chunk == (50, 2)
    assert model_inputs(_export(tmp_path / "b"), SPEC).rtc_chunk is None


def _rtc_export(path: Path, features: list[dict]) -> Path:
    """An export whose RTC features are ``features``, after a 2-joint state and one camera."""
    base = [
        {"init_args": {"ftype": "STATE", "shape": [2], "name": "state"}},
        {"init_args": {"ftype": "VISUAL", "shape": [3, 120, 160], "name": "images.cam 0"}},
    ]
    path.mkdir(parents=True)
    (path / "manifest.json").write_text(json.dumps({"model": {"input_features": base + features}}))
    return path


def _rtc_features(tail: list, scalar: Any = (), *, drop: str | None = None) -> list[dict]:
    features = [{"init_args": {"ftype": "COMMON", "shape": tail, "name": "prev_chunk_left_over"}}]
    features += [
        {"init_args": {"ftype": "COMMON", "shape": [] if scalar == () else scalar, "name": name}}
        for name in ("inference_delay", "max_guidance_weight", "execution_horizon")
    ]
    return [feature for feature in features if feature["init_args"]["name"] != drop]


@pytest.mark.parametrize(
    ("features", "message"),
    [
        (_rtc_features([50]), "prev_chunk_left_over.*\\(chunk_size, action_dim\\)"),
        (_rtc_features([50, 7]), "7 actions per step.*follower has 2 joints"),
        (_rtc_features([1, 2]), "chunk of 1"),
        (_rtc_features([50, 2], [1]), "inference_delay.*a scalar"),
        (_rtc_features([50, 2], drop="execution_horizon"), "missing execution_horizon"),
        (_rtc_features([50.9, 2]), "prev_chunk_left_over.*\\(chunk_size, action_dim\\)"),
        (_rtc_features([True, 2]), "prev_chunk_left_over.*\\(chunk_size, action_dim\\)"),
        (_rtc_features([50, 2], False), "inference_delay.*a scalar"),
        (
            [{"init_args": {"ftype": "COMMON", "name": "prev_chunk_left_over"}}, *_rtc_features([50, 2])[1:]],
            "prev_chunk_left_over.*\\(chunk_size, action_dim\\)",
        ),
    ],
)
def test_an_export_with_broken_rtc_inputs_is_refused_with_a_reason(
    tmp_path: Path, features: list[dict], message: str
) -> None:
    with pytest.raises(ValueError, match=message) as refused:
        model_inputs(_rtc_export(tmp_path / "a", features), SPEC)
    assert "re-export" in str(refused.value)


def test_an_rtc_export_says_the_dtypes_of_its_rtc_inputs(tmp_path: Path) -> None:
    features = _rtc_features([50, 2])
    for feature in features:
        feature["init_args"]["dtype"] = {"inference_delay": "int32", "max_guidance_weight": "float16"}.get(
            feature["init_args"]["name"],
            "float32" if feature["init_args"]["name"] == "prev_chunk_left_over" else "int64",
        )
    inputs = model_inputs(_rtc_export(tmp_path / "a", features), SPEC)
    assert inputs.rtc_dtypes["inference_delay"] == "int32"
    assert inputs.rtc_dtypes["max_guidance_weight"] == "float16"
    features[1]["init_args"]["dtype"] = "float32"  # a delay that is not a whole number
    with pytest.raises(ValueError, match=r"inference_delay as 'float32'.*re-export"):
        model_inputs(_rtc_export(tmp_path / "b", features), SPEC)


@pytest.mark.parametrize(("mode", "rtc_export"), [("sync", False), ("async", False), ("rtc", True)])
@pytest.mark.parametrize("history", [None, {"n_obs_steps": 1}, {"n_obs_steps": 3, "stride": 2}])
async def test_the_model_drives_the_follower(
    new_session, fake_cameras, fake_model_worker, tmp_path, mode, rtc_export, history
) -> None:
    session: RuntimeSession = await new_session()
    await session.load_environment(make_environment())
    # The oracle's chunk is 10 actions; an RTC export of it guides at most 5.
    model = _model(tmp_path, rtc_chunk=CHUNK if rtc_export else None, history=history)
    await session.load_model(model, "torch", "cpu")
    assert session.state().model.name == "Picker"
    assert session.state().model.rtc is rtc_export
    assert session.state().model.rtc_max_horizon == (CHUNK // 2 if rtc_export else None)

    start = session.store.read(STATE).value.copy()
    execution = ExecutionConfig(mode=mode, execution_horizon=5)
    config = ModelControlConfig(task="pick", hz=50, execution=execution, grace_s=0)
    await session.set_control(config)
    assert session.state().control == config
    # The oracle commands state + 1 and up, so a follower it drives keeps climbing.
    await _until(lambda: session.store.read(STATE).value[0] > start[0] + 3)

    await session.unload_model()
    assert session.state().model is None
    assert session.state().control is None


@pytest.mark.parametrize(("rtc_chunk", "modes"), [(None, ("sync", "async", "sync")), (CHUNK, ("rtc", "rtc"))])
async def test_switching_modes_keeps_driving_the_follower(
    new_session, fake_cameras, fake_model_worker, tmp_path, rtc_chunk, modes
) -> None:
    session: RuntimeSession = await new_session()
    await session.load_environment(make_environment())
    await session.load_model(_model(tmp_path, rtc_chunk=rtc_chunk), "torch", "cpu")
    for mode in modes:
        start = session.store.read(STATE).value.copy()
        execution = ExecutionConfig(mode=mode, execution_horizon=5)
        await session.set_control(ModelControlConfig(task="pick", hz=50, execution=execution, grace_s=0))
        await _until(lambda start=start: session.store.read(STATE).value[0] > start[0] + 3)
    await session.set_control(None)
    assert session.state().control is None


def _received(export: Path) -> list[dict]:
    path = export / "received.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


async def _gate(export: Path, n: int) -> None:
    """Wait until the oracle holds inference ``n`` at its gate."""
    await _until(lambda: (export / f"entered_{n}").exists())


def _rows_of(received: list[dict], n: int) -> np.ndarray:
    return np.asarray(next(row["chunk"] for row in received if row["n"] == n), dtype=np.float32)


def _played(action: np.ndarray, chunk: np.ndarray) -> bool:
    return bool(np.any(np.all(np.isclose(chunk, action, atol=1e-5), axis=1)))


async def test_rtc_sends_the_guided_tail_and_settings_across_to_the_model(
    new_session, fake_cameras, fake_model_worker, tmp_path
) -> None:
    session: RuntimeSession = await new_session()
    await session.load_environment(make_environment())
    model = _model(tmp_path, rtc_chunk=CHUNK)
    export = Path(model.path) / "exports" / "torch"
    (export / "record").touch()
    await session.load_model(model, "torch", "cpu")
    execution = ExecutionConfig(mode="rtc", execution_horizon=4, max_guidance_weight=3.5)
    await session.set_control(ModelControlConfig(task="pick", hz=50, execution=execution, grace_s=0))
    await _until(lambda: len(_received(export)) >= 5)
    await session.set_control(None)
    received = _received(export)

    first = received[0]["rtc"]  # warmup: RTC's neutral first-chunk inputs, no tail
    assert (first["inference_delay"], first["execution_horizon"]) == (0, 1)
    assert first["max_guidance_weight"] == pytest.approx(1e-8)
    assert not np.any(first["prev_chunk_left_over"])
    for previous, row in itertools.pairwise(received):
        rtc = row["rtc"]
        tail = np.asarray(rtc["prev_chunk_left_over"], dtype=np.float32)
        assert tail.shape == (CHUNK, 2)
        left = int(np.count_nonzero(np.any(tail != 0, axis=1)))
        assert left >= 1
        # The unplayed end of the chunk the model returned last, then zeros.
        np.testing.assert_allclose(tail[:left], _rows_of(received, previous["n"])[-left:], atol=1e-6)
        assert not np.any(tail[left:])
        assert rtc["max_guidance_weight"] == pytest.approx(3.5)
        assert rtc["execution_horizon"] == min(4, left)
        assert 0 <= rtc["inference_delay"] <= rtc["execution_horizon"]


class RtcClock:
    """Stands in for the ``time`` module of ``physicalai.runtime``'s RTC execution: ``perf_counter`` moves only when a
    fake model says it took time, so the delay RTC measures is the latency the model claims, however loaded the host.
    Everything else is the real ``time``."""

    def __init__(self) -> None:
        self.now = 0.0

    def perf_counter(self) -> float:
        return self.now

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


@contextmanager
def rtc_clock() -> Iterator[RtcClock]:
    clock = RtcClock()
    with patch("physicalai.runtime.execution.rtc.time", clock):
        yield clock


class HandRtcModel:
    """An in-process RTC export of ``CHUNK``-action chunks for a control ticked by hand.

    Each inference takes ``latency_s`` on ``clock``; inference ``gate`` waits at a gate until ``release`` is set.
    Chunk ``n`` holds ``n + i`` at row ``i``, so a test can tell which rows of which chunk it is shown.
    """

    inputs = ModelInputs(state_size=2, images={}, rtc_chunk=(CHUNK, 2))
    # An RTC export whose adapter names no inputs, as ProcessModel shows it to the runtime.
    input_features = [InputFeature(name) for name in ("state", *RTC_INPUTS)]
    adapter = GraphInputs()
    backend = "fake"
    last_error = None

    def __init__(self, clock: RtcClock, latency_s: float = 0.0, gate: int | None = None) -> None:
        self.clock = clock
        self.latency_s = latency_s
        self.gate = gate
        self.calls = 0
        self.delays: list[int] = []
        """The ``inference_delay`` RTC sent with each refill (not the warmup)."""
        self.entered = threading.Event()
        self.release = threading.Event()

    @staticmethod
    def chunk(n: int) -> np.ndarray:
        return np.full((CHUNK, 2), float(n), dtype=np.float32) + np.arange(CHUNK, dtype=np.float32)[:, None]

    def __call__(self, inputs: dict) -> dict:
        self.calls += 1
        if self.calls == self.gate:
            self.entered.set()
            self.release.wait(10)
        self.clock.now += self.latency_s
        if self.calls > 1:
            self.delays.append(int(inputs["inference_delay"]))
        return {"action": self.chunk(self.calls)}

    def predict_action_chunk(self, observation: dict) -> np.ndarray:
        return self(observation)["action"]

    def reset(self) -> None:
        pass


async def tick_rtc(control: ModelControl) -> bool:
    """Play one action of a warmed-up RTC control; if that tick asked for a refill, wait until it is merged.

    Whether it asks is known before the tick: the queue is below RTC's threshold, which only a merge changes.

    Returns:
        Whether the tick asked for a refill.
    """
    execution, queue = control.source._execution, control._queue
    asks = queue.remaining < execution.queue_threshold
    merged = execution.inference_count
    control.on_tick()
    if asks:
        async with asyncio.timeout(5):
            while execution.inference_count == merged:  # noqa: ASYNC110
                await asyncio.sleep(0.005)
    return asks


async def _delays_sent(latency_s: float) -> list[int]:
    """The ``inference_delay`` RTC sends with the first three refills when each inference takes ``latency_s``."""
    store = Store.create(FeatureSpec(("shoulder_pan.pos", "gripper.pos")), uuid4().hex)
    try:
        store.write(STATE, [0.0, 10.0], timestamp=time.monotonic())
        with rtc_clock() as clock:
            model = HandRtcModel(clock, latency_s)
            # A horizon of 4 at 20 Hz: a delay of 1 or 3 ticks stays below it, so neither is clamped to it.
            execution = ExecutionConfig(mode="rtc", execution_horizon=4)
            control = ModelControl(store, model, ModelControlConfig(hz=20, grace_s=0, execution=execution))  # type: ignore[arg-type]
            control.on_start()
            try:
                control.on_tick()  # the warmup
                for _ in range(100):
                    if len(model.delays) >= 3:
                        break
                    await tick_rtc(control)
            finally:
                control.on_stop()
    finally:
        store.unlink()
    return model.delays[:3]


async def test_rtc_sends_the_delay_it_measures() -> None:
    """RTC times each request from its observation to its chunk, and the delay it sends follows that time: 0.01 s at
    20 Hz is part of one tick, 0.12 s is part of a third. The clock is RTC's own, so host load does not enter."""
    assert await _delays_sent(0.01) == [1, 1, 1]
    assert await _delays_sent(0.12) == [3, 3, 3]


async def _stop_mid_inference(session: RuntimeSession, tmp_path: Path, gated: int) -> tuple[Path, Any, float]:
    """Run RTC until inference ``gated`` is held inside the model, then stop. The stopped control, and how long."""
    await session.load_environment(make_environment())
    model = _model(tmp_path, rtc_chunk=CHUNK)
    export = Path(model.path) / "exports" / "torch"
    (export / "record").touch()
    (export / f"gate_{gated}").touch()
    await session.load_model(model, "torch", "cpu")
    await session.set_control(_GATED_RUN)
    await _gate(export, gated)
    stopped = session._control.value
    started = time.monotonic()
    await session.set_control(None)
    assert session.state().control is None
    return export, stopped, time.monotonic() - started


_GATED_RUN = ModelControlConfig(
    task="pick", hz=50, execution=ExecutionConfig(mode="rtc", execution_horizon=5), grace_s=0
)


async def _restart_then_release(session: RuntimeSession, export: Path, gated: int) -> tuple[list, list]:
    """Start the next run while inference ``gated`` is still held, then release it. What the run's queue merged
    and what the store got, over 1.5 s; the run must also play chunks of its own."""
    # The new run's start resets the model, an RPC that waits behind the held inference: release it meanwhile.
    starting = asyncio.create_task(session.set_control(_GATED_RUN))
    await asyncio.sleep(0.5)
    assert not starting.done()
    (export / f"release_{gated}").touch()
    await starting
    queue = session._control.value._queue
    merged: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline:
        if queue._last is not None:
            merged.append(np.asarray(queue._last[0]).copy())
        actions.append(session.store.read(ACTION).value.copy())
        await asyncio.sleep(0.01)
    await session.set_control(None)
    later = [_rows_of(_received(export), row["n"]) for row in _received(export) if row["n"] > gated]
    assert any(_played(action, chunk) for action in actions for chunk in later)
    return merged, actions


def _holds(chunks: list[np.ndarray], late: np.ndarray) -> bool:
    return any(chunk.shape == late.shape and np.allclose(chunk, late) for chunk in chunks)


async def test_restarting_rtc_mid_refill_keeps_the_late_chunk_out_of_both_queues_and_the_store(
    new_session, fake_cameras, fake_model_worker, tmp_path
) -> None:
    session: RuntimeSession = await new_session()
    export, stopped, took = await _stop_mid_inference(session, tmp_path, gated=2)
    # Only RTC's own thread is blocked; the control leaves it after RTC's 5 s join.
    assert took < 8
    old_queue, merged_before = stopped._queue, stopped._queue._last
    merged, actions = await _restart_then_release(session, export, gated=2)
    late = _rows_of(_received(export), 2)
    assert old_queue._last is merged_before  # the stopped queue never took it
    assert not _holds(merged, late)  # nor the new run's queue
    assert not any(_played(action, late) for action in actions)  # nor the follower


async def test_restarting_rtc_mid_warmup_keeps_the_late_chunk_out_of_the_new_queue(
    new_session, fake_cameras, fake_model_worker, tmp_path
) -> None:
    session: RuntimeSession = await new_session()
    export, _stopped, took = await _stop_mid_inference(session, tmp_path, gated=1)
    # The warmup blocks the control's own thread, which the session gives up on after its 10 s stop timeout, as
    # for Sync and Async. That thread then writes its late chunk to the store once, in every mode (on main too;
    # the control-switch fix closes it), so only the new run's queue is checked here.
    assert 10 <= took < 12
    merged, _actions = await _restart_then_release(session, export, gated=1)
    assert not _holds(merged, _rows_of(_received(export), 1))


@pytest.mark.parametrize("mode", ["sync", "async", "rtc"])
async def test_a_failed_inference_reports_the_models_own_error(
    new_session, fake_cameras, fake_model_worker, tmp_path, mode
) -> None:
    session: RuntimeSession = await new_session()
    await session.load_environment(make_environment())
    model = _model(tmp_path, rtc_chunk=CHUNK if mode == "rtc" else None)
    (Path(model.path) / "exports" / "torch" / "fail").touch()
    await session.load_model(model, "torch", "cpu")
    statuses = subscribe_statuses(session)
    execution = ExecutionConfig(mode=mode, execution_horizon=5)
    await session.set_control(ModelControlConfig(task="pick", hz=50, execution=execution, grace_s=0))
    status = await next_status(statuses, "control")
    assert status.state == "failed"
    assert NO_FRAME in (status.error or "")


@pytest.mark.parametrize(
    ("graph", "takes"),
    [
        ("plain_graph", "none of the RTC inputs"),
        ("partial_graph", "the RTC inputs prev_chunk_left_over, inference_delay"),
    ],
)
async def test_a_graph_that_disagrees_with_its_manifest_never_loads(
    new_session, fake_cameras, fake_model_worker, tmp_path, graph, takes
) -> None:
    """The runtime would refuse it in every mode, so the worker refuses it before serving inference, in its words."""
    session: RuntimeSession = await new_session()
    await session.load_environment(make_environment())
    model = _model(tmp_path, rtc_chunk=CHUNK)
    export = Path(model.path) / "exports" / "torch"
    (export / graph).touch()
    (export / "record").touch()
    with pytest.raises(WorkerStartupError) as refused:
        await session.load_model(model, "torch", "cpu")
    assert BROKEN_EXPORT.format(takes=takes) in str(refused.value)
    assert session.state().model is None  # nothing to play: the UI offers Play only for a loaded model
    assert _received(export) == []


# physicalai.runtime's own words (check_export_mode, openvinotoolkit/physicalai#497).
PLAIN_EXPORT_IN_RTC = (
    "This model was exported without real-time chunking (RTC), so RTCExecution cannot run it: its manifest lists none "
    "of the RTC inputs (prev_chunk_left_over, inference_delay, max_guidance_weight, execution_horizon). Export it with "
    "RTC enabled, or run it with SyncExecution or AsyncExecution."
)
RTC_EXPORT_IN_SYNC = (
    "This model was exported with real-time chunking (RTC), so {execution} cannot run it: its manifest lists the RTC "
    "inputs (prev_chunk_left_over, inference_delay, max_guidance_weight, execution_horizon). Run it with RTCExecution, "
    "or export it without RTC to use SyncExecution or AsyncExecution."
)
BROKEN_EXPORT = (
    "This model's export is broken, so Studio cannot run it: its manifest lists the RTC inputs "
    "prev_chunk_left_over, inference_delay, max_guidance_weight, execution_horizon in its input features, but its "
    "graph takes {takes}. Export the model again."
)
_EXECUTION = {"sync": "SyncExecution", "async": "AsyncExecution", "rtc": "RTCExecution"}


async def test_rtc_refuses_an_export_without_rtc_inputs(new_session, fake_cameras, fake_model_worker, tmp_path) -> None:
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_model(_model(tmp_path), "torch", "cpu")
    with pytest.raises(ValueError) as refused:
        await session.set_control(ModelControlConfig(execution=ExecutionConfig(mode="rtc")))
    assert str(refused.value) == PLAIN_EXPORT_IN_RTC
    assert session.state().control is None


@pytest.mark.parametrize(("mode", "execution"), [("sync", "SyncExecution"), ("async", "AsyncExecution")])
async def test_sync_and_async_refuse_an_rtc_export_rather_than_fill_its_rtc_inputs(
    new_session, fake_cameras, fake_model_worker, tmp_path, mode, execution
) -> None:
    session = await new_session()
    await session.load_environment(make_environment())
    model = _model(tmp_path, rtc_chunk=CHUNK)
    export = Path(model.path) / "exports" / "torch"
    (export / "record").touch()
    await session.load_model(model, "torch", "cpu")
    with pytest.raises(ValueError) as refused:
        await session.set_control(ModelControlConfig(execution=ExecutionConfig(mode=mode)))
    assert str(refused.value) == RTC_EXPORT_IN_SYNC.format(execution=execution)
    assert session.state().control is None
    assert _received(export) == []  # the model never ran


@pytest.mark.parametrize(
    ("rtc_chunk", "graph", "graph_rtc_inputs"),
    [
        (CHUNK, None, RTC_INPUTS),
        (None, None, ()),
        (None, "plain_graph", ()),
        (CHUNK, "torch_graph", None),
        (None, "torch_graph", None),
    ],
    ids=[
        "rtc-export",
        "plain-export",
        "plain-graph-plain-manifest",
        "torch-graph-under-rtc-manifest",
        "torch-graph-plain-manifest",
    ],
)
async def test_the_loaded_model_shows_the_runtime_its_manifest_and_its_graph(
    new_session, fake_cameras, fake_model_worker, tmp_path, rtc_chunk, graph, graph_rtc_inputs
) -> None:
    """``ProcessModel`` lists the manifest's input features and the graph's input names, as ``InferenceModel`` does in
    the worker, so the runtime's mode check in ``start()`` sees the export through it; no graph names for torch."""
    session: RuntimeSession = await new_session()
    await session.load_environment(make_environment())
    model = _model(tmp_path, rtc_chunk=rtc_chunk)
    if graph is not None:
        (Path(model.path) / "exports" / "torch" / graph).touch()
    await session.load_model(model, "torch", "cpu")

    loaded = session._model.value
    listed = [feature.name for feature in loaded.input_features]
    assert listed[0] == "state"
    assert [name for name in RTC_INPUTS if name in listed] == list(RTC_INPUTS if rtc_chunk is not None else ())
    if graph_rtc_inputs is None:
        assert loaded.adapter.input_names == []
    else:
        assert [name for name in RTC_INPUTS if name in loaded.adapter.input_names] == list(graph_rtc_inputs)
        assert "state" in loaded.adapter.input_names
    await session.unload_model()


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_a_torch_checkpoint_with_an_rtc_manifest_runs_only_with_rtc(
    new_session, fake_cameras, fake_model_worker, tmp_path, mode
) -> None:
    """A torch adapter names no inputs, so the manifest decides: it lists the RTC inputs, so it is an RTC export,
    even where the checkpoint's policy takes no RTC inputs (a stale manifest; re-export to fix it)."""
    session: RuntimeSession = await new_session()
    await session.load_environment(make_environment())
    model = _model(tmp_path, rtc_chunk=CHUNK)
    export = Path(model.path) / "exports" / "torch"
    (export / "torch_graph").touch()
    (export / "record").touch()
    await session.load_model(model, "torch", "cpu")
    assert session.state().model.rtc is True

    with pytest.raises(ValueError) as refused:
        await session.set_control(ModelControlConfig(execution=ExecutionConfig(mode=mode)))
    assert str(refused.value) == RTC_EXPORT_IN_SYNC.format(execution=_EXECUTION[mode])
    assert session.state().control is None
    assert _received(export) == []

    start = session.store.read(STATE).value.copy()
    execution = ExecutionConfig(mode="rtc", execution_horizon=5)
    await session.set_control(ModelControlConfig(task="pick", hz=50, execution=execution, grace_s=0))
    await _until(lambda: session.store.read(STATE).value[0] > start[0] + 3)
    await session.set_control(None)
    received = _received(export)
    assert received
    # Studio followed the manifest, not the policy: the RTC inputs went with every inference, and the policy, which
    # takes none, ignored them.
    assert all(row["rtc"] is not None for row in received)


@pytest.mark.parametrize(("rtc_chunk", "mode"), [(CHUNK, "sync"), (None, "rtc")], ids=["rtc-export", "plain-export"])
async def test_the_refusal_reads_as_the_runtimes_own(
    new_session, fake_cameras, fake_model_worker, tmp_path, rtc_chunk, mode: str
) -> None:
    """Studio asks the runtime's own check ahead of time, so the runtime's refusal in ``start()`` reads the same."""
    from physicalai import runtime

    session: RuntimeSession = await new_session()
    await session.load_environment(make_environment())
    await session.load_model(_model(tmp_path, rtc_chunk=rtc_chunk), "torch", "cpu")
    if mode == "rtc":
        execution, queue = runtime.RTCExecution(chunk_size=CHUNK, execution_horizon=2), runtime.RTCActionQueue()
    else:
        execution, queue = runtime.SyncExecution(), runtime.ChunkedActionQueue()
    with pytest.raises(runtime.ExecutionModeError) as refused:
        execution.start(session._model.value, queue)
    assert str(refused.value) == mode_mismatch(session._model.value, mode)
    await session.unload_model()


async def _recording(session: RuntimeSession, dataset: Dataset) -> None:
    await session.load_dataset(dataset)
    command = StartEpisodeCommand(request_id="", task="pick")
    await session.bus.request(command_key("start_episode"), command, RecordingStatus, timeout=10)
    await _until(lambda: session.state().dataset.is_recording)


def _new_dataset() -> Dataset:
    dataset = Dataset(id=uuid4(), name="Blocks", default_task="pick", project_id=uuid4(), environment_id=uuid4())
    Path(dataset.path).mkdir(parents=True)
    return dataset


async def test_rtc_without_a_model_is_refused_before_teleop_and_the_episode_stop(
    new_session, fake_cameras, fake_model_worker
) -> None:
    session: RuntimeSession = await new_session()
    with patch("runtime_session.dataset.DatasetWorker", FakeDatasetWorker):
        await session.load_environment(make_environment())
        teleop = TeleopControlConfig(grace_s=0)
        await session.set_control(teleop)
        await _recording(session, _new_dataset())

        with pytest.raises(ValueError, match="Load a model first"):
            await session.set_control(ModelControlConfig(execution=ExecutionConfig(mode="rtc")))

        assert session.state().control == teleop
        assert session.state().dataset.is_recording
        await session.set_control(None)


async def test_a_refused_rtc_export_keeps_the_loaded_model_its_control_and_episode(
    new_session, fake_cameras, fake_model_worker, tmp_path
) -> None:
    session: RuntimeSession = await new_session()
    with patch("runtime_session.dataset.DatasetWorker", FakeDatasetWorker):
        await session.load_environment(make_environment())
        await session.load_model(_model(tmp_path), "torch", "cpu")
        running = ModelControlConfig(task="pick", hz=50, grace_s=0)
        await session.set_control(running)
        await _recording(session, _new_dataset())
        broken = _model(tmp_path, rtc_chunk=CHUNK)
        manifest = Path(broken.path) / "exports" / "torch" / "manifest.json"
        document = json.loads(manifest.read_text())
        document["model"]["input_features"] = [
            feature
            for feature in document["model"]["input_features"]
            if feature["init_args"]["name"] != "inference_delay"
        ]
        manifest.write_text(json.dumps(document))

        with pytest.raises(ValueError, match="missing inference_delay"):
            await session.load_model(broken, "torch", "cpu")

        assert session.state().model.model_id == session._model.value.model.id
        assert session.state().control == running
        assert session.state().dataset.is_recording
        await session.set_control(None)


@pytest.mark.parametrize(
    ("rtc_chunk", "mode", "horizon", "reason"),
    [
        (None, "rtc", 5, "exported without real-time chunking"),
        (CHUNK, "rtc", 6, "at most half the chunk"),
        (CHUNK, "sync", None, "so SyncExecution cannot run it"),
        (CHUNK, "async", None, "so AsyncExecution cannot run it"),
    ],
    ids=["rtc-on-plain-export", "rtc-horizon", "sync-on-rtc-export", "async-on-rtc-export"],
)
async def test_a_refused_request_keeps_the_running_control_and_episode(
    new_session, fake_cameras, fake_model_worker, tmp_path, rtc_chunk, mode, horizon, reason
) -> None:
    dataset = Dataset(id=uuid4(), name="Blocks", default_task="pick", project_id=uuid4(), environment_id=uuid4())
    Path(dataset.path).mkdir(parents=True)
    session: RuntimeSession = await new_session()
    with patch("runtime_session.dataset.DatasetWorker", FakeDatasetWorker):
        await session.load_environment(make_environment())
        await session.load_dataset(dataset)
        await session.load_model(_model(tmp_path, rtc_chunk=rtc_chunk), "torch", "cpu")
        # Each export runs in the mode it was made for.
        execution = ExecutionConfig(mode="rtc", execution_horizon=5) if rtc_chunk else ExecutionConfig(mode="sync")
        running = ModelControlConfig(task="pick", hz=50, execution=execution, grace_s=0)
        await session.set_control(running)
        command = StartEpisodeCommand(request_id="", task="pick")
        await session.bus.request(command_key("start_episode"), command, RecordingStatus, timeout=10)
        await _until(lambda: session.state().dataset.is_recording)

        refused = ModelControlConfig(
            task="pick", hz=50, execution=ExecutionConfig(mode=mode, execution_horizon=horizon)
        )
        with pytest.raises(ValueError, match=reason):
            await session.set_control(refused)

        assert session.state().control == running
        assert session.state().dataset.is_recording
        start = session.store.read(STATE).value.copy()
        await _until(lambda: session.store.read(STATE).value[0] > start[0] + 3)
        await session.set_control(None)


async def test_rtc_without_a_horizon_guides_up_to_half_the_chunk(
    new_session, fake_cameras, fake_model_worker, tmp_path
) -> None:
    session: RuntimeSession = await new_session()
    await session.load_environment(make_environment())
    model = _model(tmp_path, rtc_chunk=CHUNK)
    export = Path(model.path) / "exports" / "torch"
    (export / "record").touch()
    await session.load_model(model, "torch", "cpu")
    # Only the mode, as an API client might send it: the horizon is min(25, 10 // 2).
    await session.set_control(ModelControlConfig(task="pick", hz=50, execution=ExecutionConfig(mode="rtc"), grace_s=0))
    await _until(lambda: len(_received(export)) >= 3)
    await session.set_control(None)
    guided = [row["rtc"] for row in _received(export)[1:]]
    assert max(rtc["execution_horizon"] for rtc in guided) == CHUNK // 2


async def test_rtc_refuses_a_horizon_past_half_the_chunk(
    new_session, fake_cameras, fake_model_worker, tmp_path
) -> None:
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_model(_model(tmp_path, rtc_chunk=CHUNK), "torch", "cpu")
    with pytest.raises(ValueError, match="at most half the chunk"):
        await session.set_control(ModelControlConfig(execution=ExecutionConfig(mode="rtc", execution_horizon=6)))


async def test_each_run_logs_its_task_and_settings(new_session, fake_cameras, fake_model_worker, tmp_path) -> None:
    session: RuntimeSession = await new_session()
    await session.load_environment(make_environment())
    await session.load_model(_model(tmp_path), "torch", "cpu")
    messages: list[str] = []
    sink_id = logger.add(lambda message: messages.append(message.record["message"]), level="INFO")
    try:
        execution = ExecutionConfig(mode="async", request_threshold=0.2)
        await session.set_control(ModelControlConfig(task="Put the red cube in the bucket", hz=15, execution=execution))
        # Another task mid-run restarts the control, and is logged too.
        await session.set_control(ModelControlConfig(task="Sort the bucket", hz=15, execution=execution))
    finally:
        logger.remove(sink_id)
        await session.stop()

    runs = [message for message in messages if "switched to model control" in message]
    assert runs == [
        f"Session {session.id} switched to model control: task='Put the red cube in the bucket', hz=15.0,"
        " grace_s=3, mode='async', request_threshold=0.2",
        f"Session {session.id} switched to model control: task='Sort the bucket', hz=15.0,"
        " grace_s=3, mode='async', request_threshold=0.2",
    ]


async def test_export_is_leased_during_startup_loaded_lifetime_and_teardown(
    new_session, fake_cameras, tmp_path, monkeypatch
) -> None:
    session = await new_session()
    await session.load_environment(make_environment())
    model = _model(tmp_path)
    entering, finish_load = asyncio.Event(), asyncio.Event()
    leaving, finish_unload = asyncio.Event(), asyncio.Event()

    async def enter(candidate):
        entering.set()
        await finish_load.wait()
        return candidate

    async def exit_model(candidate, *args):
        leaving.set()
        await finish_unload.wait()

    monkeypatch.setattr(ProcessModel, "__aenter__", enter)
    monkeypatch.setattr(ProcessModel, "__aexit__", exit_model)
    loading = asyncio.create_task(session.load_model(model, "torch", "cpu"))
    await entering.wait()
    assert session.state().model is None
    with pytest.raises(ResourceInUseError), session._registry.deleting_model_export(model.id, "torch"):
        pass
    finish_load.set()
    await loading
    with pytest.raises(ResourceInUseError), session._registry.deleting_model_export(model.id, "torch"):
        pass
    unloading = asyncio.create_task(session.unload_model())
    await leaving.wait()
    assert session.state().model is None
    with pytest.raises(ResourceInUseError), session._registry.deleting_model_export(model.id, "torch"):
        pass
    finish_unload.set()
    await unloading
    with session._registry.deleting_model_export(model.id, "torch"):
        pass
    assert session.state().control is None


async def test_a_model_needs_an_environment_it_fits(new_session, fake_cameras, fake_model_worker, tmp_path) -> None:
    session = await new_session()
    with pytest.raises(RuntimeSessionCommandError, match="Load an environment"):
        await session.load_model(_model(tmp_path), "torch", "cpu")
    await session.load_environment(make_environment())
    with pytest.raises(ValueError, match="camera 'wrist'"):
        await session.load_model(_model(tmp_path, cameras=("images.wrist",)), "torch", "cpu")
    with pytest.raises(ValueError, match="no openvino export"):
        await session.load_model(_model(tmp_path), "openvino", "cpu")
    with pytest.raises(ValueError, match="Load a model"):
        await session.set_control(ModelControlConfig())
    assert session.state().model is None


async def test_a_model_that_fails_to_load_is_not_loaded(new_session, fake_cameras, fake_model_worker, tmp_path) -> None:
    session = await new_session()
    await session.load_environment(make_environment())
    model = _model(tmp_path)
    (Path(model.path) / "exports" / "torch" / "broken").touch()
    with pytest.raises(WorkerStartupError, match="does not load"):
        await session.load_model(model, "torch", "cpu")
    assert session.state().model is None
    with session._registry.deleting_model_export(model.id, "torch"):
        pass


async def test_a_dead_model_worker_unloads_the_model_and_holds(
    new_session, fake_cameras, fake_model_worker, tmp_path
) -> None:
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_model(_model(tmp_path), "torch", "cpu")
    await session.set_control(ModelControlConfig(hz=50))
    os.kill(session._model.value._worker.pid, signal.SIGKILL)
    await _until(lambda: session.state().model is None and session.state().control is None)
    # The environment is untouched.
    assert session.state().environment is not None


async def test_a_failed_async_refill_keeps_the_runtimes_own_report(
    new_session, fake_cameras, fake_model_worker, tmp_path
) -> None:
    session: RuntimeSession = await new_session()
    await session.load_environment(make_environment())
    model = _model(tmp_path)
    await session.load_model(model, "torch", "cpu")
    statuses = subscribe_statuses(session)
    await session.set_control(
        ModelControlConfig(task="pick", hz=50, execution=ExecutionConfig(mode="async"), grace_s=0)
    )
    start = session.store.read(STATE).value.copy()
    await _until(lambda: session.store.read(STATE).value[0] > start[0] + 1)
    (Path(model.path) / "exports" / "torch" / "fail").touch()
    status = await next_status(statuses, "control")
    assert status.state == "failed"
    assert "Inference thread died" in (status.error or "")
    assert NO_FRAME in (status.error or "")


class _FarModel:
    """Commands a pose far from the follower, as a model heading for its rest pose does."""

    inputs = ModelInputs(state_size=2, images={}, feature_names=("state",))
    # A plain export whose adapter names no inputs, as ProcessModel shows it to the runtime.
    input_features = [InputFeature("state")]
    adapter = GraphInputs()

    @property
    def observation_history(self):
        return self.inputs.observation_history

    def predict_action_chunk(self, observation: dict) -> np.ndarray:
        return np.full((10, 2), 50.0, dtype=np.float32)

    def reset(self) -> None:
        pass


def test_the_models_actions_are_due_at_the_end_of_the_grace_period() -> None:
    store = Store.create(FeatureSpec(("shoulder_pan.pos", "gripper.pos")), uuid4().hex)
    try:
        store.write(STATE, [0.0, 10.0], timestamp=time.monotonic())
        control = ModelControl(store, _FarModel(), ModelControlConfig(grace_s=1.0))  # type: ignore[arg-type]
        control.on_start()
        control.on_tick()
        # The model's action, due once the grace period is over: the robot worker closes the gap over it.
        action = store.read(ACTION)
        np.testing.assert_allclose(action.value, [50.0, 50.0])
        assert action.timestamp == pytest.approx(control.started_at + 1.0)

        control.started_at = time.monotonic() - 2.0  # past it: due one tick from now
        control.on_tick()
        assert store.read(ACTION).timestamp == pytest.approx(time.monotonic() + 1 / control.hz, abs=0.01)
        control.on_stop()
    finally:
        store.unlink()


def test_history_is_root_opt_in_and_validated(tmp_path):
    assert model_inputs(_export(tmp_path / "plain"), SPEC).observation_history is None
    assert model_inputs(_export(tmp_path / "history", history={"n_obs_steps": 1}), SPEC).observation_history == (
        ObservationHistorySpec(n_obs_steps=1)
    )
    with pytest.raises(ValueError):
        model_inputs(_export(tmp_path / "invalid", history={"n_obs_steps": 0}), SPEC)


def test_control_without_history_leaves_camera_reads_to_worker():
    store = Store.create(SPEC, uuid4().hex)
    model = _FarModel()
    model.inputs = ModelInputs(2, {"images.cam 0": "cam 0"})
    control = ModelControl(store, model, ModelControlConfig())
    try:
        store.write(STATE, [0, 0], timestamp=time.monotonic())
        control.on_start()
        with patch.object(store, "read_observation", side_effect=AssertionError("Read on control thread")):
            control.on_tick()
        control.on_stop()
        np.testing.assert_array_equal(store.read(ACTION).value, [50, 50])
    finally:
        store.unlink()


@pytest.mark.parametrize("steps", [1, 3])
def test_control_records_only_required_cameras_with_stride_padding_and_owned_copies(steps):
    spec = FeatureSpec(SPEC.joint_names, {"cam 0": ImageSpec(2, 3), "unused": ImageSpec(1, 1)})
    store = Store.create(spec, uuid4().hex)
    model = _FarModel()
    model.inputs = ModelInputs(
        2, {"images.cam 0": "cam 0"}, observation_history=ObservationHistorySpec(n_obs_steps=steps, stride=2)
    )
    control = ModelControl(store, model, ModelControlConfig(task="pick"))
    captured = []
    # Record every tick without scheduling inference.
    control.source._warmed_up = True
    control.source._execution.maybe_request = lambda observation: captured.append(observation)
    control.source._last = np.zeros(2)
    try:
        for tick in range(5):
            store.write(STATE, [tick, tick], timestamp=time.monotonic())
            store.write_observation("cam 0", np.full((2, 3, 3), tick, np.uint8), timestamp=time.monotonic())
            control.on_tick()
        first = StackObservationHistory()(captured[0])
        last = StackObservationHistory()(captured[-1])
        assert first["images"].shape == (1, steps, 2, 3, 3)
        assert last["state"].shape == (1, steps, 2)
        expected = [4] if steps == 1 else [0, 2, 4]
        np.testing.assert_array_equal(last["state"][0, :, 0], expected)
        np.testing.assert_array_equal(last["images"][0, :, 0, 0, 0], expected)
        np.testing.assert_array_equal(first["images"], 0)
        assert last["task"] == ["pick"]
        assert not captured[0]["images"][0].flags.writeable
        store.invalidate_observation("cam 0")
        with pytest.raises(RuntimeError, match="no frame yet"):
            control.on_tick()
    finally:
        store.unlink()


def test_selected_variant_drives_compatibility_and_worker_path(tmp_path: Path) -> None:
    model = _model(tmp_path)
    variant = Path(model.path) / "exports/torch/variants/int8"
    _export(variant, joints=3)
    store = Store.create(FeatureSpec(("a", "b", "c"), SPEC.observations), uuid4().hex)
    try:
        proxy = ProcessModel(model, uuid4().hex, store, backend="torch", device="cpu", variant="int8")
        assert proxy.inputs.state_size == 3
        assert proxy._worker.export_dir == variant
        assert proxy.state().variant == "int8"
    finally:
        store.unlink()


async def test_invalid_variant_keeps_the_loaded_model(
    new_session, fake_cameras, fake_model_worker, tmp_path: Path
) -> None:
    session = await new_session()
    await session.load_environment(make_environment())
    model = _model(tmp_path)
    await session.load_model(model, "torch", "cpu")
    loaded = session._model.value
    with pytest.raises(ResourceNotFoundError):
        await session.load_model(model, "torch", "cpu", "int8")
    assert session._model.value is loaded
    assert session.state().model.variant == "original"


async def test_environment_reload_keeps_selected_variant(
    new_session, fake_cameras, fake_model_worker, tmp_path: Path
) -> None:
    session = await new_session()
    await session.load_environment(make_environment())
    model = _model(tmp_path)
    _export(Path(model.path) / "exports/torch/variants/int8")
    await session.load_model(model, "torch", "cpu", "int8")
    await session.reload_environment()
    assert session.state().model.variant == "int8"
    assert session._model.value._worker.export_dir.name == "int8"
