from __future__ import annotations

import asyncio
import itertools
import json
import os
import signal
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pytest
from loguru import logger
from physicalai.inference.manifest import ObservationHistorySpec
from physicalai.inference.preprocessors.observation_history import StackObservationHistory

from exceptions import ResourceInUseError, ResourceNotFoundError, RuntimeSessionCommandError
from runtime_session.bus import command_key
from runtime_session.controls.model import ModelControl
from runtime_session.model import InputFeature, ModelInputs, ProcessModel, model_inputs
from runtime_session.session import RuntimeSession
from runtime_session.store import ACTION, STATE, FeatureSpec, ImageSpec, Store
from schemas.dataset import Dataset
from schemas.model import Model
from schemas.runtime_session import (
    AsyncExecutionConfig,
    ExecutionConfig,
    ModelControlConfig,
    RTCExecutionConfig,
    StartEpisodeCommand,
    SyncExecutionConfig,
    TeleopControlConfig,
)
from tests.workers.fake_dataset import FakeDatasetWorker
from tests.workers.fake_model import CHUNK, NO_FRAME, FakeModelWorker
from workers.base import WorkerStartupError
from workers.dataset_worker import RecordingStatus

from .fixtures import make_environment, next_status, subscribe_statuses

SPEC = FeatureSpec(("shoulder_pan.pos", "gripper.pos"), {"cam 0": ImageSpec(120, 160, 3)})


def _export(
    path: Path,
    *,
    joints: int = 2,
    cameras: tuple[str, ...] = ("images.cam 0",),
    tasks: list[str] | None = None,
    rtc_chunk: int | None = None,
    history: dict | None = None,
    action_size: int | None = None,
    state: bool = True,
) -> Path:
    features = [{"init_args": {"ftype": "STATE", "shape": [joints], "name": "state"}}] if state else []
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
    if action_size is not None:
        manifest["model"]["output_features"] = [
            {"init_args": {"ftype": "ACTION", "shape": [1, action_size], "name": "action"}}
        ]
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


def test_a_vision_only_model_can_fit_the_follower() -> None:
    store = Store.create(SPEC, uuid4().hex)
    try:
        model = _FarModel()
        model.inputs = ModelInputs(state_size=0, images={})
        ModelControl(store, model, ModelControlConfig())  # type: ignore[arg-type]
    finally:
        store.unlink()


def test_an_export_for_other_joints_or_cameras_does_not_fit(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="3 joints"):
        model_inputs(_export(tmp_path / "a", joints=3), SPEC)
    with pytest.raises(ValueError, match="camera 'wrist'"):
        model_inputs(_export(tmp_path / "b", cameras=("images.wrist",)), SPEC)


def test_a_vision_only_export_validates_action_width(tmp_path: Path) -> None:
    inputs = model_inputs(_export(tmp_path / "a", action_size=2, state=False), SPEC)
    assert inputs.state_size == 0
    assert inputs.action_size == 2
    with pytest.raises(ValueError, match=r"outputs 3 actions.*2 joints"):
        model_inputs(_export(tmp_path / "b", action_size=3, state=False), SPEC)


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
        (_rtc_features([50]), r"prev_chunk_left_over.*\(chunk_size, action_dim\)"),
        (_rtc_features([50, 7]), "7 actions per step.*follower has 2 joints"),
        (_rtc_features([1, 2]), "chunk of 1"),
        (_rtc_features([50, 2], [1]), "inference_delay.*a scalar"),
        (_rtc_features([50, 2], drop="execution_horizon"), "missing execution_horizon"),
        (_rtc_features([50.9, 2]), r"prev_chunk_left_over.*\(chunk_size, action_dim\)"),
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


def _execution(mode: str, *, execution_horizon: int | None = None) -> ExecutionConfig:
    if mode == "rtc":
        return RTCExecutionConfig(execution_horizon=execution_horizon)
    if mode == "async":
        return AsyncExecutionConfig()
    return SyncExecutionConfig()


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
    execution = _execution(mode, execution_horizon=5)
    config = ModelControlConfig(task="pick", hz=50, execution=execution, grace_s=0)
    await session.set_control(config)
    assert session.state().control == config
    # The oracle commands state + 1 and up, so a follower it drives keeps climbing.
    await _until(lambda: session.store.read(STATE).value[0] > start[0] + 3)

    await session.unload_model()
    assert session.state().model is None
    assert session.state().control is None


def _received(export: Path) -> list[dict]:
    path = export / "received.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


async def test_rtc_sends_the_guided_tail_and_settings_across_to_the_model(
    new_session, fake_cameras, fake_model_worker, tmp_path
) -> None:
    session: RuntimeSession = await new_session()
    await session.load_environment(make_environment())
    model = _model(tmp_path, rtc_chunk=CHUNK)
    export = Path(model.path) / "exports" / "torch"
    (export / "record").touch()
    await session.load_model(model, "torch", "cpu")
    execution = RTCExecutionConfig(execution_horizon=4, max_guidance_weight=3.5)
    await session.set_control(ModelControlConfig(task="pick", hz=50, execution=execution, grace_s=0))
    await _until(lambda: len(_received(export)) >= 5)
    await session.set_control(None)
    received = _received(export)

    first = received[0]["rtc"]  # warmup: neutral first-chunk inputs
    assert (first["inference_delay"], first["execution_horizon"]) == (0, 1)
    assert first["max_guidance_weight"] == pytest.approx(1e-8)
    assert not np.any(first["prev_chunk_left_over"])
    for previous, row in itertools.pairwise(received):
        rtc = row["rtc"]
        tail = np.asarray(rtc["prev_chunk_left_over"], dtype=np.float32)
        assert tail.shape == (CHUNK, 2)
        left = int(np.count_nonzero(np.any(tail != 0, axis=1)))
        assert left >= 1
        prev_chunk = np.asarray(previous["chunk"], dtype=np.float32)
        np.testing.assert_allclose(tail[:left], prev_chunk[-left:], atol=1e-6)
        assert not np.any(tail[left:])
        assert rtc["max_guidance_weight"] == pytest.approx(3.5)
        assert rtc["execution_horizon"] == min(4, left)
        assert 0 <= rtc["inference_delay"] <= rtc["execution_horizon"]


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
    execution = _execution(mode, execution_horizon=5)
    await session.set_control(ModelControlConfig(task="pick", hz=50, execution=execution, grace_s=0))
    status = await next_status(statuses, "control")
    assert status.state == "failed"
    assert NO_FRAME in (status.error or "")


@pytest.mark.parametrize("graph", ["plain_graph", "partial_graph"])
async def test_a_graph_that_disagrees_with_its_manifest_never_loads(
    new_session, fake_cameras, fake_model_worker, tmp_path, graph
) -> None:
    session: RuntimeSession = await new_session()
    await session.load_environment(make_environment())
    model = _model(tmp_path, rtc_chunk=CHUNK)
    export = Path(model.path) / "exports" / "torch"
    (export / graph).touch()
    (export / "record").touch()
    with pytest.raises(WorkerStartupError, match="export is broken"):
        await session.load_model(model, "torch", "cpu")
    assert session.state().model is None
    assert _received(export) == []


async def test_a_torch_checkpoint_with_an_rtc_manifest_runs_only_with_rtc(
    new_session, fake_cameras, fake_model_worker, tmp_path
) -> None:
    session: RuntimeSession = await new_session()
    await session.load_environment(make_environment())
    model = _model(tmp_path, rtc_chunk=CHUNK)
    export = Path(model.path) / "exports" / "torch"
    (export / "torch_graph").touch()
    (export / "record").touch()
    await session.load_model(model, "torch", "cpu")
    assert session.state().model.rtc is True

    with pytest.raises(ValueError, match="SyncExecution cannot run it"):
        await session.set_control(ModelControlConfig(execution=SyncExecutionConfig()))
    assert _received(export) == []

    start = session.store.read(STATE).value.copy()
    await session.set_control(
        ModelControlConfig(task="pick", hz=50, execution=RTCExecutionConfig(execution_horizon=5), grace_s=0)
    )
    await _until(lambda: session.store.read(STATE).value[0] > start[0] + 3)
    await session.set_control(None)
    assert all(row["rtc"] is not None for row in _received(export))


async def _start_recording(session: RuntimeSession) -> None:
    dataset = Dataset(id=uuid4(), name="Blocks", default_task="pick", project_id=uuid4(), environment_id=uuid4())
    Path(dataset.path).mkdir(parents=True)
    await session.load_dataset(dataset)
    command = StartEpisodeCommand(request_id="", task="pick")
    await session.bus.request(command_key("start_episode"), command, RecordingStatus, timeout=10)
    await _until(lambda: session.state().dataset.is_recording)


@pytest.mark.parametrize(
    ("rtc_chunk", "mode", "horizon", "reason"),
    [
        (None, "rtc", 5, "exported without real-time chunking"),
        (CHUNK, "rtc", 6, "at most half the chunk"),
        (CHUNK, "sync", None, "SyncExecution cannot run it"),
        (CHUNK, "async", None, "AsyncExecution cannot run it"),
    ],
    ids=["rtc-on-plain", "horizon-too-large", "sync-on-rtc", "async-on-rtc"],
)
async def test_a_refused_request_keeps_the_running_control_and_episode(
    new_session, fake_cameras, fake_model_worker, tmp_path, rtc_chunk, mode, horizon, reason
) -> None:
    session: RuntimeSession = await new_session()
    with patch("runtime_session.dataset.DatasetWorker", FakeDatasetWorker):
        await session.load_environment(make_environment())
        await session.load_model(_model(tmp_path, rtc_chunk=rtc_chunk), "torch", "cpu")
        execution = RTCExecutionConfig(execution_horizon=5) if rtc_chunk else SyncExecutionConfig()
        running = ModelControlConfig(task="pick", hz=50, execution=execution, grace_s=0)
        await session.set_control(running)
        await _start_recording(session)

        refused = ModelControlConfig(task="pick", hz=50, execution=_execution(mode, execution_horizon=horizon))
        with pytest.raises(ValueError, match=reason):
            await session.set_control(refused)

        assert session.state().control == running
        assert session.state().dataset.is_recording
        await session.set_control(None)


async def test_refused_load_or_missing_model_keeps_active_control_and_episode(
    new_session, fake_cameras, fake_model_worker, tmp_path
) -> None:
    session: RuntimeSession = await new_session()
    with patch("runtime_session.dataset.DatasetWorker", FakeDatasetWorker):
        await session.load_environment(make_environment())
        teleop = TeleopControlConfig(grace_s=0)
        await session.set_control(teleop)
        await _start_recording(session)
        with pytest.raises(ValueError, match="Load a model first"):
            await session.set_control(ModelControlConfig(execution=RTCExecutionConfig()))
        assert session.state().control == teleop
        assert session.state().dataset.is_recording

        await session.load_model(_model(tmp_path), "torch", "cpu")
        running = ModelControlConfig(task="pick", hz=50, grace_s=0)
        await session.set_control(running)
        await _start_recording(session)
        broken = _model(tmp_path, rtc_chunk=CHUNK)
        manifest = Path(broken.path) / "exports" / "torch" / "manifest.json"
        document = json.loads(manifest.read_text())
        document["model"]["input_features"] = [
            f for f in document["model"]["input_features"] if f["init_args"]["name"] != "inference_delay"
        ]
        manifest.write_text(json.dumps(document))
        with pytest.raises(ValueError, match="missing inference_delay"):
            await session.load_model(broken, "torch", "cpu")
        assert session.state().model is not None
        assert session.state().control == running
        assert session.state().dataset.is_recording
        await session.set_control(None)


async def test_rtc_without_a_horizon_defaults_to_half_the_chunk(
    new_session, fake_cameras, fake_model_worker, tmp_path
) -> None:
    session: RuntimeSession = await new_session()
    await session.load_environment(make_environment())
    model = _model(tmp_path, rtc_chunk=CHUNK)
    export = Path(model.path) / "exports" / "torch"
    (export / "record").touch()
    await session.load_model(model, "torch", "cpu")
    await session.set_control(ModelControlConfig(task="pick", hz=50, execution=RTCExecutionConfig(), grace_s=0))
    await _until(lambda: len(_received(export)) >= 3)
    await session.set_control(None)
    guided = [row["rtc"] for row in _received(export)[1:]]
    assert max(rtc["execution_horizon"] for rtc in guided) == CHUNK // 2


async def test_each_run_logs_its_task_and_settings(new_session, fake_cameras, fake_model_worker, tmp_path) -> None:
    session: RuntimeSession = await new_session()
    await session.load_environment(make_environment())
    await session.load_model(_model(tmp_path), "torch", "cpu")
    messages: list[str] = []
    sink_id = logger.add(lambda message: messages.append(message.record["message"]), level="INFO")
    try:
        execution = AsyncExecutionConfig(request_threshold=0.2)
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
    # Loading a healthy model right after a startup failure must not be unloaded by the stale failure event.
    healthy = _model(tmp_path)
    await session.load_model(healthy, "torch", "cpu")
    await asyncio.sleep(0.1)
    assert session.state().model is not None
    assert session.state().model.model_id == healthy.id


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
    await session.set_control(ModelControlConfig(task="pick", hz=50, execution=AsyncExecutionConfig(), grace_s=0))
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
    input_features = [InputFeature("state")]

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
