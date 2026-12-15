from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest

from exceptions import IncompatiblePartsError, RuntimeSessionCommandError
from internal_datasets.utils import get_internal_read_dataset
from runtime_session import dataset as session_dataset
from runtime_session.bus import BusRequestError, command_key, publish_status
from runtime_session.dataset import DEFAULT_RECORDING_FPS, dataset_fps, dataset_spec, editing, sessions_recording_into
from runtime_session.session import RuntimeSession
from runtime_session.store import FeatureSpecMismatchError, ImageSpec
from schemas.dataset import Dataset
from schemas.runtime_session import DiscardEpisodeCommand, SaveEpisodeCommand, StartEpisodeCommand, TeleopControlConfig
from tests.workers.fake_dataset import DatasetThatWillNotReopenWorker, FakeDatasetWorker, recording_log
from workers.dataset_worker import RecordingStatus

from .fixtures import make_environment, next_status, subscribe_statuses


def _dataset() -> Dataset:
    dataset = Dataset(id=uuid4(), name="Blocks", default_task="pick", project_id=uuid4(), environment_id=uuid4())
    Path(dataset.path).mkdir(parents=True)
    return dataset


def _write_info(dataset: Dataset, joints: list[str], cameras: dict[str, list[int]], fps: int = 10) -> None:
    features: dict = {
        "observation.state": {"dtype": "float32", "shape": [len(joints)], "names": joints},
        "action": {"dtype": "float32", "shape": [len(joints)], "names": joints},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
    }
    for key, shape in cameras.items():
        features[f"observation.images.{key}"] = {
            "dtype": "video",
            "shape": shape,
            "names": ["height", "width", "channels"],
        }
    meta = Path(dataset.path) / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps({"fps": fps, "features": features}))


@pytest.fixture
def fake_worker():
    with patch("runtime_session.dataset.DatasetWorker", FakeDatasetWorker):
        yield


async def _until(condition, within: float = 5.0) -> None:
    deadline = time.monotonic() + within
    while not condition():
        assert time.monotonic() < deadline, "condition never held"
        await asyncio.sleep(0.02)


async def _start(session: RuntimeSession, task: str, *, drive: bool = True) -> RecordingStatus:
    """Start an episode; with ``drive``, turn teleoperation on first if nothing drives the robot."""
    if drive and session.state().control is None:
        await session.set_control(TeleopControlConfig())
    command = StartEpisodeCommand(request_id="", task=task)
    return await session.bus.request(command_key("start_episode"), command, RecordingStatus, timeout=10)


async def _dataset_message(statuses, within: float = 10.0) -> str:
    """The next message the dataset shows the user, as the socket forwards it."""
    async with asyncio.timeout(within):
        while (status := await statuses.next()).component != "dataset" or status.error is None:
            pass
    return status.error


async def _save(session: RuntimeSession) -> RecordingStatus:
    command = SaveEpisodeCommand(request_id="")
    return await session.bus.request(command_key("save_episode"), command, RecordingStatus, timeout=60)


async def _discard(session: RuntimeSession) -> RecordingStatus:
    command = DiscardEpisodeCommand(request_id="")
    return await session.bus.request(command_key("discard_episode"), command, RecordingStatus, timeout=10)


def test_a_new_dataset_has_no_shape_and_the_default_rate() -> None:
    dataset = _dataset()
    assert dataset_spec(dataset) is None
    assert dataset_fps(dataset) == DEFAULT_RECORDING_FPS
    assert dataset_fps(dataset, 60) == 60  # a new dataset takes the rate asked for


def test_a_recorded_dataset_reads_its_joints_cameras_and_rate() -> None:
    dataset = _dataset()
    _write_info(dataset, ["shoulder_pan.pos", "gripper.pos"], {"cam 0": [120, 160, 3]}, fps=10)
    spec = dataset_spec(dataset)
    assert spec is not None
    assert spec.joint_names == ("shoulder_pan.pos", "gripper.pos")
    assert spec.observations == {"cam 0": ImageSpec(120, 160, 3)}
    assert dataset_fps(dataset) == 10
    assert dataset_fps(dataset, 60) == 10  # a recorded one keeps its own


def test_a_recorded_depth_stream_reads_as_a_uint16_slot() -> None:
    dataset = _dataset()
    _write_info(dataset, ["gripper.pos"], {"top": [72, 128, 3], "top_depth": [72, 128, 1]})
    spec = dataset_spec(dataset)
    assert spec is not None
    assert spec.observations == {"top": ImageSpec(72, 128, 3), "top_depth": ImageSpec.depth(72, 128)}


def test_a_depth_map_feature_is_a_depth_slot() -> None:
    from runtime_session.dataset import _image_spec

    feature = {"dtype": "video", "shape": [72, 128, 1], "info": {"is_depth_map": True}}
    assert _image_spec(feature) == ImageSpec.depth(72, 128)
    assert _image_spec({"dtype": "video", "shape": [72, 128, 3], "info": None}) == ImageSpec(72, 128, 3)


async def test_a_new_dataset_records_at_the_rate_it_is_loaded_with(new_session, fake_cameras, fake_worker) -> None:
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(_dataset(), fps=60)
    assert session.state().dataset.fps == 60
    assert not session.state().dataset.fps_fixed
    await session.stop()


async def test_record_save_and_discard_episodes(new_session, fake_cameras, fake_worker) -> None:
    dataset = _dataset()
    log = Path(dataset.path) / "recording.jsonl"
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(dataset)
    assert session.state().dataset.fps == DEFAULT_RECORDING_FPS

    assert (await _start(session, "pick the block")).is_recording
    # The worker publishes its status; the session shows it.
    await _until(lambda: session.state().dataset.is_recording)
    await asyncio.sleep(0.3)
    assert (await _save(session)).episodes_recorded == 1
    await _until(lambda: session.state().dataset.episodes_recorded == 1)
    assert not session.state().dataset.is_recording

    await _start(session, "pick the block")
    await asyncio.sleep(0.1)
    assert (await _discard(session)).episodes_recorded == 1

    await _start(session, "left open")
    await asyncio.sleep(0.1)
    await session.unload_dataset()
    assert session.state().dataset is None

    events = recording_log(log)
    first = events[0]
    assert first["event"] == "first_frame" and first["task"] == "pick the block"
    assert first["joints"] == {"shoulder_pan.pos": 1.0, "gripper.pos": 2.0}
    assert first["action"] == {"shoulder_pan.pos": 1.0, "gripper.pos": 2.0}
    assert first["cameras"] == {"cam 0": [120, 160, 3]}
    saved = next(event for event in events if event["event"] == "save")
    assert saved["frames"] > 3  # ~0.3 s at 30 fps
    # The episode left open is discarded on unload, then the recording is finalized once.
    assert [event["event"] for event in events if event["event"] in {"discard", "teardown"}] == [
        "discard",
        "discard",
        "teardown",
    ]


async def test_camera_reconnect_discards_the_episode_and_announces_why(new_session, fake_cameras, fake_worker) -> None:
    dataset = _dataset()
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(dataset)
    await _start(session, "pick")
    await _until(lambda: session.state().dataset.is_recording)
    await asyncio.sleep(0.2)

    with subscribe_statuses(session) as statuses:
        publish_status(session.bus, "environment/cam 0", "starting", "no frames; reconnecting")
        async with asyncio.timeout(5):
            while (status := await statuses.next()).component != "dataset":
                pass
        assert status.state == "running"  # The worker remains usable for a new episode.
        assert 'Episode discarded because camera "cam 0"' in status.error
    await _until(lambda: not session.state().dataset.is_recording)
    assert session.state().dataset.episodes_recorded == 0
    assert "discard" in [event["event"] for event in recording_log(Path(dataset.path) / "recording.jsonl")]

    await _start(session, "pick again")
    await asyncio.sleep(0.2)
    assert (await _save(session)).episodes_recorded == 1


async def test_a_too_short_episode_is_discarded_not_saved(new_session, fake_cameras, fake_worker) -> None:
    dataset = _dataset()
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(dataset)
    await _start(session, "pick")
    with pytest.raises(BusRequestError, match="too short") as error:
        await _save(session)  # at once: at most one frame in
    assert error.value.error_code == "episode_too_short"
    await _until(lambda: not session.state().dataset.is_recording)
    assert session.state().dataset.episodes_recorded == 0
    assert [event["event"] for event in recording_log(Path(dataset.path) / "recording.jsonl")] in (
        ["discard"],
        ["first_frame", "discard"],
    )


async def test_a_failed_save_clears_the_episode_so_the_next_records(new_session, fake_cameras, fake_worker) -> None:
    dataset = _dataset()
    fail = Path(dataset.path) / "fail_save"
    fail.touch()
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(dataset)
    await _start(session, "pick")
    await asyncio.sleep(0.2)
    with pytest.raises(BusRequestError, match="disk is full"):
        await _save(session)
    fail.unlink()
    await _start(session, "pick")
    await asyncio.sleep(0.2)
    assert (await _save(session)).episodes_recorded == 1
    events = [event["event"] for event in recording_log(Path(dataset.path) / "recording.jsonl")]
    assert events[:2] == ["first_frame", "discard"]
    assert "save" in events


async def test_a_frame_that_fails_to_record_loses_its_episode_not_the_recording(
    new_session, fake_cameras, fake_worker
) -> None:
    dataset = _dataset()
    log, fail = Path(dataset.path) / "recording.jsonl", Path(dataset.path) / "fail_frame"
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(dataset)
    fail.touch()
    with subscribe_statuses(session) as statuses:
        await _start(session, "pick")
        message = await _dataset_message(statuses)  # the user is told, not only the log
    assert message == (
        "Episode discarded because recording a frame failed: a frame of the wrong shape. Start a new episode."
    )
    await _until(lambda: "discard" in [event["event"] for event in recording_log(log)])
    await _until(lambda: not session.state().dataset.is_recording)
    fail.unlink()
    await _start(session, "pick")
    await asyncio.sleep(0.2)
    assert (await _save(session)).episodes_recorded == 1
    await session.unload_dataset()
    assert recording_log(log)[-1]["event"] == "teardown"


async def test_closing_finalizes_even_when_the_open_episode_cannot_be_discarded(
    new_session, fake_cameras, fake_worker
) -> None:
    dataset = _dataset()
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(dataset)
    await _start(session, "pick")
    await asyncio.sleep(0.2)
    (Path(dataset.path) / "fail_discard").touch()
    await session.unload_dataset()
    assert recording_log(Path(dataset.path) / "recording.jsonl")[-1]["event"] == "teardown"


async def test_unloading_the_environment_keeps_the_dataset_until_the_session_closes(
    new_session, fake_cameras, fake_worker
) -> None:
    dataset = _dataset()
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(dataset)
    await session.unload_environment()
    assert session.state().dataset is not None
    log = Path(dataset.path) / "recording.jsonl"
    assert "teardown" not in [event["event"] for event in recording_log(log)]
    await session.stop()
    assert recording_log(log)[-1]["event"] == "teardown"


async def test_recording_commands_are_refused_out_of_order(new_session, fake_cameras, fake_worker) -> None:
    session = await new_session()
    with pytest.raises(RuntimeSessionCommandError, match="Load an environment"):
        await session.load_dataset(_dataset())
    await session.load_environment(make_environment())
    with pytest.raises(BusRequestError) as refused:  # nothing records without a dataset
        await _start(session, "pick")
    assert refused.value.error_code == "command_unavailable"  # as on main
    await session.load_dataset(_dataset())
    with pytest.raises(BusRequestError, match="No episode") as error:
        await _save(session)
    assert error.value.error_code == "no_episode"
    with pytest.raises(BusRequestError, match="task is required"):
        await _start(session, "")
    await _start(session, "pick")
    with pytest.raises(BusRequestError, match="already being recorded"):
        await _start(session, "pick")


async def test_a_dataset_from_another_rig_is_refused(new_session, fake_cameras, fake_worker) -> None:
    dataset = _dataset()
    _write_info(dataset, ["elbow.pos", "gripper.pos"], {"wrist": [120, 160, 3]})
    session = await new_session()
    await session.load_environment(make_environment())
    with pytest.raises(FeatureSpecMismatchError) as mismatch:
        await session.load_dataset(dataset)
    assert {item.feature for item in mismatch.value.mismatches} == {"joint names", "camera 'wrist'"}
    assert session.state().dataset is None


async def test_a_real_recording_lands_in_the_dataset(new_session, fake_cameras) -> None:
    """Through lerobot: two saved episodes are copied back into a new dataset when it is unloaded."""
    dataset = _dataset()
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(dataset)
    for _ in range(2):
        await _start(session, "pick the block")
        await asyncio.sleep(0.4)
        await _save(session)
    await session.unload_dataset()

    info = json.loads((Path(dataset.path) / "meta" / "info.json").read_text())
    assert info["total_episodes"] == 2
    assert info["fps"] == DEFAULT_RECORDING_FPS
    spec = dataset_spec(dataset)
    assert spec is not None
    assert spec.joint_names == ("shoulder_pan.pos", "gripper.pos")
    assert spec.observations == {"cam 0": ImageSpec(120, 160, 3)}

    # Loading it again checks it against the environment, then appends.
    await session.load_dataset(dataset)
    await _start(session, "pick the block")
    await asyncio.sleep(0.4)
    await _save(session)
    await session.unload_dataset()
    assert json.loads((Path(dataset.path) / "meta" / "info.json").read_text())["total_episodes"] == 3


async def test_swapping_the_environment_keeps_a_dataset_that_fits(new_session, fake_cameras, fake_worker) -> None:
    dataset = _dataset()
    session = await new_session()
    await session.load_environment(make_environment(cameras=2))
    await session.load_dataset(dataset)
    # Fewer cameras: another store, so the dataset is finished and loaded again on it.
    await session.load_environment(make_environment(cameras=1))  # the same rig again: the dataset still fits
    assert session.state().dataset is not None
    events = [event["event"] for event in recording_log(Path(dataset.path) / "recording.jsonl")]
    assert events == ["teardown"]  # finished (copied back) once, before the reload


async def test_swapping_to_an_environment_without_cameras_asks_to_unload_a_new_dataset(
    new_session, fake_cameras, fake_worker
) -> None:
    dataset = _dataset()
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(dataset)

    with pytest.raises(IncompatiblePartsError) as refused:
        await session.load_environment(make_environment(cameras=0))
    [part] = refused.value.data["parts"]
    assert part["part"] == "dataset" and part["name"] == "Blocks"
    assert part["reasons"] == ["cameras: expected at least one camera, got no cameras"]

    await session.load_environment(make_environment(cameras=0), unload_incompatible=True)
    assert session.environment is not None and session.environment.cameras == []
    assert session.state().dataset is None


async def test_swapping_to_an_environment_a_dataset_does_not_fit_asks_first(
    new_session, fake_cameras, fake_worker
) -> None:
    dataset = _dataset()
    _write_info(dataset, ["shoulder_pan.pos", "gripper.pos"], {"cam 0": [120, 160, 3]})
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(dataset)

    with pytest.raises(IncompatiblePartsError) as refused:
        await session.load_environment(make_environment(cameras=0))
    assert refused.value.error_code == "incompatible_parts"
    [part] = refused.value.data["parts"]
    assert part["part"] == "dataset" and part["name"] == "Blocks"
    assert any("cam 0" in reason for reason in part["reasons"])
    # Nothing changed.
    assert session.environment is not None and len(session.environment.cameras) == 1
    assert session.state().dataset is not None

    await session.load_environment(make_environment(cameras=0), unload_incompatible=True)
    assert session.environment is not None and session.environment.cameras == []
    assert session.state().dataset is None


async def test_episodes_recorded_this_session_give_a_new_dataset_its_shape(
    new_session, fake_cameras, fake_worker
) -> None:
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(_dataset())
    await _start(session, "pick")
    await asyncio.sleep(0.2)
    await _save(session)
    await _until(lambda: session.state().dataset.episodes_recorded == 1)
    # Nothing is on disk yet, but the saved episode has this environment's camera.
    with pytest.raises(IncompatiblePartsError):
        await session.load_environment(make_environment(cameras=0))


async def test_loading_another_dataset_finishes_the_first(new_session, fake_cameras, fake_worker) -> None:
    first, second = _dataset(), _dataset()
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(first)
    await session.load_dataset(second)
    assert session.state().dataset.dataset_id == second.id
    assert recording_log(Path(first.path) / "recording.jsonl")[-1]["event"] == "teardown"


async def test_a_dataset_is_open_from_starting_its_worker_until_it_has_copied_back(
    new_session, fake_cameras, fake_worker, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _dataset()
    seen: dict[str, list[str]] = {}
    until_serving, report_stopped = session_dataset.until_serving, session_dataset.Recording._report_stopped

    async def starting(*args, **kwargs):
        seen["starting"] = sessions_recording_into(dataset.id)
        return await until_serving(*args, **kwargs)

    def stopped(self, bus) -> None:  # after the worker has stopped and copied back
        seen["stopped"] = sessions_recording_into(dataset.id)
        report_stopped(self, bus)

    monkeypatch.setattr(session_dataset, "until_serving", starting)
    monkeypatch.setattr(session_dataset.Recording, "_report_stopped", stopped)
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(dataset)
    await session.unload_dataset()

    assert seen == {"starting": [session.id], "stopped": [session.id]}
    assert sessions_recording_into(dataset.id) == []
    await session.stop()


async def test_a_dataset_being_edited_is_not_opened_for_recording(new_session, fake_cameras, fake_worker) -> None:
    dataset = _dataset()
    session = await new_session()
    await session.load_environment(make_environment())

    with editing(dataset.id), pytest.raises(RuntimeSessionCommandError, match="is being edited"):
        await session.load_dataset(dataset)

    assert session.state().dataset is None
    assert sessions_recording_into(dataset.id) == []
    await session.stop()


async def test_a_dataset_is_not_opened_for_recording_without_cameras(new_session, fake_cameras, fake_worker) -> None:
    dataset = _dataset()
    session = await new_session()
    await session.load_environment(make_environment(cameras=0))

    with pytest.raises(RuntimeSessionCommandError, match="no cameras") as raised:
        await session.load_dataset(dataset)

    assert raised.value.error_code == "no_cameras"
    assert session.state().dataset is None
    assert sessions_recording_into(dataset.id) == []
    await session.stop()


async def test_a_failed_environment_keeps_its_dataset_loaded_but_not_recording(
    new_session, fake_cameras, fake_worker
) -> None:
    dataset = _dataset()
    session = await new_session()
    environment = make_environment()
    await session.load_environment(environment)
    await session.load_dataset(dataset)
    store = session.store
    await _start(session, "pick")
    await _until(lambda: session.state().dataset.is_recording)
    frames = fake_cameras.return_value.read_latest.side_effect
    fake_cameras.return_value.read_latest.side_effect = RuntimeError("camera unplugged")

    # Failed: the open episode is discarded; the environment and the dataset stay loaded.
    await _until(lambda: not session.state().dataset.is_recording, within=15)
    assert session.environment is not None
    assert session.state().dataset.dataset_id == dataset.id
    assert session.store is store

    fake_cameras.return_value.read_latest.side_effect = frames  # the camera is back
    await session.load_environment(environment)
    # The same spec: the store and the dataset carry on.
    assert session.store is store
    assert session.state().dataset.dataset_id == dataset.id
    await _start(session, "pick")


async def test_switching_the_control_discards_the_open_episode(new_session, fake_cameras, fake_worker) -> None:
    dataset = _dataset()
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(dataset)
    await _start(session, "pick")
    await _until(lambda: session.state().dataset.is_recording)

    await session.set_control(None)

    await _until(lambda: not session.state().dataset.is_recording)
    assert session.state().dataset.episodes_recorded == 0
    assert "discard" in [event["event"] for event in recording_log(Path(dataset.path) / "recording.jsonl")]


async def test_a_dead_dataset_worker_unloads_the_dataset(new_session, fake_cameras, fake_worker) -> None:
    session = await new_session()
    statuses = subscribe_statuses(session)
    await session.load_environment(make_environment())
    await session.load_dataset(_dataset())
    os.kill(session._dataset.value._worker.pid, signal.SIGKILL)

    status = await next_status(statuses, "dataset")
    assert status.state == "failed"
    await _until(lambda: session.state().dataset is None)
    assert session.environment is not None  # the environment stays loaded


async def test_a_saved_episode_reaches_the_dataset_when_the_recording_finishes(new_session, fake_cameras) -> None:
    """Through lerobot: until then, it is in the recording's cache."""
    dataset = _dataset()
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(dataset)
    await _start(session, "pick the block")
    await asyncio.sleep(0.4)
    await _save(session)
    assert get_internal_read_dataset(dataset).find_episode(0) is None

    await session.unload_dataset()
    assert get_internal_read_dataset(dataset).find_episode(0) is not None


async def test_an_episode_does_not_start_on_a_failed_environment(new_session, fake_cameras, fake_worker) -> None:
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(_dataset())

    # A device that is not a camera fails: only the session knows; the camera frames stay fresh.
    publish_status(session.bus, "environment/follower", "failed", "motor bus lost")
    await _until(lambda: session._environment.value.environment.failure is not None)
    with pytest.raises(BusRequestError, match=r"The environment failed \(follower: motor bus lost\)") as refused:
        await _start(session, "pick", drive=False)
    assert refused.value.error_code == "environment_failed"
    assert not session.state().dataset.is_recording


async def test_a_start_from_the_socket_takes_one_executor_thread(
    new_session, fake_cameras, fake_worker, monkeypatch
) -> None:
    """The socket's request holds an executor thread while the session passes the start on, as on main.

    With a second thread for the forward and only one in the pool, the forward waited for the socket's request to
    time out, and the episode opened after the client was told ``command_timeout``.
    """
    from api import runtime_ws

    monkeypatch.setattr(runtime_ws, "_COMMAND_TIMEOUT_S", 5.0)
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(_dataset())

    loop = asyncio.get_running_loop()
    one_thread = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(one_thread)
    try:
        start = json.dumps({"command": "start_episode", "request_id": "1", "task": "pick"})
        ack = await runtime_ws._request(session.bus, start, session.check_command)
    finally:
        loop.set_default_executor(ThreadPoolExecutor())  # the session's teardown uses threads too
        one_thread.shutdown(wait=False)
    assert ack.ok, ack.error
    assert session.state().dataset.is_recording


async def test_a_start_the_client_gave_up_on_does_not_open_an_episode(
    new_session, fake_cameras, fake_worker, monkeypatch
) -> None:
    """One deadline, from the socket's request to the worker: a stalled session loop does not get a fresh one."""
    from api import runtime_ws

    monkeypatch.setattr(runtime_ws, "_COMMAND_TIMEOUT_S", 1.0)
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(_dataset())

    start = json.dumps({"command": "start_episode", "request_id": "1", "task": "pick"})
    acked = asyncio.ensure_future(runtime_ws._request(session.bus, start, session.check_command))
    # Right after the request is sent, the loop the session answers on stalls past the client's deadline.
    asyncio.get_running_loop().call_soon(time.sleep, 1.5)
    ack = await acked
    assert ack.error is not None and ack.error.error_code == "command_timeout"
    await asyncio.sleep(1.0)  # whatever the session does with the start late
    assert not session.state().dataset.is_recording


async def test_an_episode_starts_without_a_control(new_session, fake_cameras, fake_worker) -> None:
    """Stationary capture, or an environment without a leader: recording does not need a control."""
    session = await new_session()
    await session.load_environment(make_environment(leader=False))
    await session.load_dataset(_dataset())
    assert (await _start(session, "pick", drive=False)).is_recording


async def test_an_episode_does_not_start_on_a_nearly_full_disk(new_session, fake_cameras, fake_worker) -> None:
    dataset = _dataset()
    (Path(dataset.path) / "free_bytes").write_text(str(1024**3))
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(dataset)

    with pytest.raises(BusRequestError, match=r"Only 1\.0 GB is free") as refused:
        await _start(session, "pick")
    assert refused.value.error_code == "low_disk"

    (Path(dataset.path) / "free_bytes").write_text(str(10 * 1024**3))
    assert (await _start(session, "pick")).is_recording


async def _finish_with(session: RuntimeSession, dataset: Dataset, fault: str):
    await session.load_environment(make_environment())
    await session.load_dataset(dataset)
    await _start(session, "pick")
    await asyncio.sleep(0.2)
    await _save(session)
    (Path(dataset.path) / fault).touch()
    return await session.unload_dataset()


async def test_a_recording_that_could_not_be_saved_says_where_it_was_left(
    new_session, fake_cameras, fake_worker
) -> None:
    dataset = _dataset()
    session = await new_session()
    with pytest.raises(RuntimeSessionCommandError) as refused:
        await _finish_with(session, dataset, "fail_teardown")
    assert refused.value.error_code == "recording_not_saved"
    assert refused.value.message == (
        "The recording was not saved into dataset 'Blocks': Finalizing failed (No space left on device). "
        "What was recorded is left in /cache/x"
    )
    assert session.state().dataset is None  # unloaded, as on main


async def test_a_saved_recording_whose_cache_stayed_is_saved_with_a_warning(
    new_session, fake_cameras, fake_worker
) -> None:
    dataset = _dataset()
    session = await new_session()
    result = await _finish_with(session, dataset, "fail_cleanup")
    assert result is not None
    assert result.warning == (
        "The recording was saved into dataset 'Blocks', but its cache /cache/x could not be removed (Permission denied)"
    )


async def test_finishing_with_no_accepted_episode_does_not_claim_a_save(new_session, fake_cameras, fake_worker) -> None:
    """Nothing is copied without an accepted episode; a cache that stays is only a cleanup warning."""
    dataset = _dataset()
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(dataset)
    (Path(dataset.path) / "fail_cleanup").touch()
    result = await session.unload_dataset()
    assert result is not None
    assert result.warning == (
        "No episode was accepted, so nothing was copied into dataset 'Blocks', "
        "but the cache /cache/x could not be removed (Permission denied)"
    )


async def test_a_failed_accept_then_a_failed_cleanup_does_not_claim_a_save(
    new_session, fake_cameras, fake_worker
) -> None:
    """The only Accept failed; the cache is still copied back, as on main, but nothing is confirmed saved."""
    dataset = _dataset()
    session = await new_session()
    await session.load_environment(make_environment())
    await session.load_dataset(dataset)
    await _start(session, "pick")
    await asyncio.sleep(0.2)
    (Path(dataset.path) / "fail_save").touch()
    with pytest.raises(BusRequestError, match="disk is full"):
        await _save(session)
    (Path(dataset.path) / "fail_cleanup").touch()
    result = await session.unload_dataset()
    assert result is not None
    assert "saved" not in result.warning
    assert result.warning == (
        "The recording was copied into dataset 'Blocks', but an Accept failed while recording, so what it holds is "
        "not confirmed, and the cache /cache/x could not be removed (Permission denied). Check the dataset."
    )


async def test_a_dataset_that_will_not_open_after_the_copy_is_unknown_not_lost(new_session, fake_cameras) -> None:
    """Through lerobot, the real mutation and the socket: every file landed, so this is not reported as lost."""
    from api.runtime_ws import _request

    dataset = _dataset()
    session = await new_session()
    with patch("runtime_session.dataset.DatasetWorker", DatasetThatWillNotReopenWorker):
        await session.load_environment(make_environment())
        await session.load_dataset(dataset)
        await _start(session, "pick the block")
        await asyncio.sleep(0.4)
        await _save(session)
        ack = await _request(
            session.bus, json.dumps({"command": "unload_dataset", "request_id": "1"}), session.check_command
        )

    assert ack.error is not None
    assert ack.error.error_code == "recording_outcome_unknown"
    message = ack.error.message
    assert message.startswith(
        f"Studio could not tell whether the recording into dataset 'Blocks' was saved: Every file was copied to "
        f"{dataset.path}, but it could not be opened (meta/info.json is unreadable). "
        "The recorded episodes are also kept in "
    )
    assert message.endswith(".")  # the page adds what to do
    # The files did land, and the cache is kept.
    assert json.loads((Path(dataset.path) / "meta" / "info.json").read_text())["total_episodes"] == 1
    cache = Path(message.removesuffix(".").rpartition(" kept in ")[2])
    assert (cache / "meta" / "info.json").is_file()
    shutil.rmtree(cache)
    assert session.state().dataset is None


async def test_a_worker_that_broke_otherwise_leaves_the_outcome_unknown(new_session, fake_cameras, fake_worker) -> None:
    dataset = _dataset()
    session = await new_session()
    with pytest.raises(RuntimeSessionCommandError) as refused:
        await _finish_with(session, dataset, "fail_worker")
    assert refused.value.error_code == "recording_outcome_unknown"
    assert "could not tell whether the recording into dataset 'Blocks' was saved" in refused.value.message
    assert refused.value.message.endswith("(ValueError: the worker broke).")


async def test_a_worker_killed_while_finishing_leaves_the_outcome_unknown(
    new_session, fake_cameras, fake_worker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Killed after ``stop_timeout_s``, the worker reports nothing; Finish must not read that as saved."""
    monkeypatch.setattr(FakeDatasetWorker, "stop_timeout_s", 1.0)
    dataset = _dataset()
    session = await new_session()
    with pytest.raises(RuntimeSessionCommandError) as refused:
        await _finish_with(session, dataset, "fail_hang")
    assert refused.value.error_code == "recording_outcome_unknown"
    assert refused.value.message == (
        "Studio could not tell whether the recording into dataset 'Blocks' was saved; its worker failed "
        "(it exited with code -9 before it reported how finishing went)."
    )
    assert session.state().dataset is None
