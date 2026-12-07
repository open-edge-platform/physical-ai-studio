from __future__ import annotations

import asyncio
import json
import os
import signal
import time
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pytest
from loguru import logger
from physicalai.inference.manifest import ObservationHistorySpec
from physicalai.inference.preprocessors.observation_history import StackObservationHistory

from exceptions import ResourceInUseError, ResourceNotFoundError, RuntimeSessionCommandError
from runtime_session.controls.model import ModelControl
from runtime_session.model import ModelInputs, ProcessModel, model_inputs
from runtime_session.session import RuntimeSession
from runtime_session.store import ACTION, STATE, FeatureSpec, ImageSpec, Store
from schemas.model import Model
from schemas.runtime_session import ExecutionConfig, ModelControlConfig
from tests.workers.fake_model import FakeModelWorker
from workers.base import WorkerStartupError

from .fixtures import make_environment

SPEC = FeatureSpec(("shoulder_pan.pos", "gripper.pos"), {"cam 0": ImageSpec(120, 160, 3)})


def _export(
    path: Path,
    *,
    joints: int = 2,
    cameras: tuple[str, ...] = ("images.cam 0",),
    tasks: list[str] | None = None,
    history: dict | None = None,
) -> Path:
    features = [{"init_args": {"ftype": "STATE", "shape": [joints], "name": "state"}}]
    features += [{"init_args": {"ftype": "VISUAL", "shape": [3, 120, 160], "name": name}} for name in cameras]
    features.append({"init_args": {"ftype": "LANGUAGE", "shape": [48], "name": "task"}})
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


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("history", [None, {"n_obs_steps": 1}, {"n_obs_steps": 3, "stride": 2}])
async def test_the_model_drives_the_follower(
    new_session, fake_cameras, fake_model_worker, tmp_path, mode, history
) -> None:
    session: RuntimeSession = await new_session()
    await session.load_environment(make_environment())
    model = _model(tmp_path, history=history)
    await session.load_model(model, "torch", "cpu")
    assert session.state().model.name == "Picker"

    start = session.store.read(STATE).value.copy()
    config = ModelControlConfig(task="pick", hz=50, execution=ExecutionConfig(mode=mode), grace_s=0)
    await session.set_control(config)
    assert session.state().control == config
    # The oracle commands state + 1 and up, so a follower it drives keeps climbing.
    await _until(lambda: session.store.read(STATE).value[0] > start[0] + 3)

    await session.unload_model()
    assert session.state().model is None
    assert session.state().control is None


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


class _FarModel:
    """Commands a pose far from the follower, as a model heading for its rest pose does."""

    inputs = ModelInputs(state_size=2, images={})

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
