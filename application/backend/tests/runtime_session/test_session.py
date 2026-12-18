from __future__ import annotations

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import anyio
import pytest

from exceptions import DeviceInUseError, RuntimeSessionCommandError, SimulationNotRunningError
from runtime_session.session import Resolvers
from runtime_session.store import ACTION, STATE
from schemas.environment import EnvironmentWithRelations
from schemas.runtime_session import EnvironmentDraft

from .fixtures import FOLLOWER_ID, LEADER_ID, make_environment, next_status, subscribe_events, subscribe_statuses


async def _until(condition, within: float = 5.0) -> None:
    deadline = time.monotonic() + within
    while not condition():
        assert time.monotonic() < deadline, "condition never held"
        await asyncio.sleep(0.02)


async def test_loading_connects_everything_and_publishes_state(new_session, registry, fake_cameras) -> None:
    session = await new_session()
    events = subscribe_events(session)
    try:
        await session.load_environment(make_environment())

        environment = session.environment
        assert environment is not None
        assert environment.joint_names == ["shoulder_pan.pos", "gripper.pos"]
        assert [camera.key for camera in environment.cameras] == ["cam 0"]
        assert session.leader is not None and session.leader.is_connected()
        assert registry.holder_of_robot(FOLLOWER_ID) is session
        assert registry.holder_of_robot(LEADER_ID) is session
        assert (await asyncio.wait_for(events.next(), 1)).data.environment == environment

        store = session.store
        await _until(lambda: store.read(STATE) is not None and store.read_observation("cam 0") is not None)
        assert store.read(ACTION).value.tolist() == [1.0, 2.0]  # seeded: the arm holds still
    finally:
        await session.stop()


async def test_unloading_releases_everything(new_session, registry, camera_claims, fake_cameras) -> None:
    session = await new_session()
    environment = make_environment()
    await session.load_environment(environment)
    leader = session.leader
    store = session.store
    await session.unload_environment()

    assert session.environment is None
    assert session.store is store  # kept, until an environment with another spec needs a new one
    assert leader is not None and not leader.is_connected()
    assert registry.holder_of_robot(FOLLOWER_ID) is None
    assert camera_claims.holder_of(environment.cameras[0].fingerprint) is None
    # And it can load again.
    await session.load_environment(environment)
    await session.stop()
    assert registry.get(session.id) is None


async def test_loading_another_environment_replaces_the_first(new_session, fake_cameras) -> None:
    session = await new_session()
    await session.load_environment(make_environment(cameras=1))
    first_store = session.store
    await session.load_environment(make_environment(cameras=0))
    environment = session.environment
    assert environment is not None and environment.cameras == []
    assert session.store is not first_store
    await session.stop()


async def test_another_session_cannot_take_the_robot(new_session, fake_cameras) -> None:
    first, second = await new_session(), await new_session()
    await first.load_environment(make_environment())
    try:
        with pytest.raises(DeviceInUseError, match="Bench"):
            await second.load_environment(make_environment(cameras=0))
        assert second.environment is None
    finally:
        await first.stop()
    await second.load_environment(make_environment(cameras=0))
    await second.stop()


async def test_a_load_waits_for_a_closing_session_to_let_go_of_its_devices(new_session, fake_cameras) -> None:
    # A page that opens a session has usually just closed one on the same devices.
    first, second = await new_session(), await new_session()
    await first.load_environment(make_environment())
    closing = asyncio.create_task(first.stop())
    await asyncio.sleep(0)  # the teardown has started, the devices are not let go yet
    assert first.closed.is_set() and not first.finished.is_set()
    await second.load_environment(make_environment())
    assert closing.done()
    assert second.environment is not None
    await second.stop()


async def test_a_failed_connect_loads_the_environment_failed_to_reload(
    new_session, registry, robot_factory, tmp_path
) -> None:
    from tests.workers.fake_robot import FakeRobot

    failing = {FOLLOWER_ID}

    async def build(robot, _port_finder):
        connect = robot.id in failing
        return FakeRobot(str(tmp_path / f"{robot.id}"), ["shoulder_pan"], [0.0], fail_connect=connect), object()

    robot_factory.build_robot_driver.side_effect = build
    session = await new_session()
    statuses = subscribe_statuses(session)
    await session.load_environment(make_environment(cameras=0))
    for component in ("environment/follower", "environment"):
        status = await next_status(statuses, component, within=1)
        assert status.state == "failed" and "Failed to open serial port" in status.error
    # Loaded, with nothing connected: the leader's device is free again.
    assert session.environment is not None and session.leader is None
    await session.stop()


async def test_an_unplugged_leader_leaves_the_environment_running_without_teleop(
    new_session, registry, robot_factory, tmp_path
) -> None:
    from schemas.runtime_session import TeleopControlConfig
    from tests.workers.fake_robot import FakeRobot

    async def build(robot, _port_finder):
        connect = robot.id == LEADER_ID
        return FakeRobot(str(tmp_path / f"{robot.id}"), ["shoulder_pan"], [0.0], fail_connect=connect), object()

    robot_factory.build_robot_driver.side_effect = build
    session = await new_session()
    statuses = subscribe_statuses(session)
    await session.load_environment(make_environment(cameras=0))
    leader = await next_status(statuses, "environment/leader", within=1)
    assert leader.state == "failed" and "Failed to open serial port" in leader.error
    with pytest.raises(TimeoutError):  # the environment does not fail with it
        await next_status(statuses, "environment", within=1)
    assert session.environment is not None and session.leader is None
    try:
        with pytest.raises(ValueError, match="connected leader arm"):
            await session.set_control(TeleopControlConfig())
    finally:
        await session.stop()


async def test_a_dead_worker_fails_the_environment_until_it_is_loaded_again(
    new_session, registry, fake_cameras
) -> None:
    session = await new_session()
    events, statuses = subscribe_events(session), subscribe_statuses(session)
    environment = make_environment()
    await session.load_environment(environment)
    await asyncio.wait_for(events.next(), 1)  # the loaded state
    fake_cameras.return_value.read_latest.side_effect = RuntimeError("camera unplugged")

    camera = await next_status(statuses, "environment/cam 0")
    assert camera.state == "failed" and "camera unplugged" in camera.error
    failed = await next_status(statuses, "environment")
    assert failed.state == "failed" and failed.error.startswith("cam 0: ")
    state = await asyncio.wait_for(events.next(), 15)
    assert state.type == "state" and state.data.environment is not None
    # Still loaded, holding its devices, until it is loaded again.
    assert registry.holder_of_robot(FOLLOWER_ID) is session
    store = session.store
    assert not session.closed.is_set()

    fake_cameras.return_value.read_latest.side_effect = None
    await session.load_environment(environment)
    assert session.environment is not None and session.store is store
    await session.stop()


async def test_reloading_a_failed_environment_retries_in_place(new_session, fake_cameras) -> None:
    session = await new_session()
    statuses = subscribe_statuses(session)
    await session.load_environment(make_environment())
    store = session.store
    fake_cameras.return_value.read_latest.side_effect = RuntimeError("camera unplugged")
    assert (await next_status(statuses, "environment")).state == "failed"

    fake_cameras.return_value.connect.side_effect = RuntimeError("no camera")
    with pytest.raises(RuntimeSessionCommandError, match="no camera") as failed:
        await session.reload_environment()
    assert failed.value.error_code == "device_connection_failed"
    assert session.environment is not None and session.leader is None  # still loaded, to try again

    fake_cameras.return_value.connect.side_effect = None
    fake_cameras.return_value.read_latest.side_effect = None
    await session.reload_environment()
    assert session.store is store
    assert session.leader is not None and session.leader.is_connected()
    await session.stop()


SIM_A = "http://127.0.0.1:8080"
SIM_B = "http://127.0.0.1:50123"


def _simulated(http_url: str, *, cameras: int = 1):
    """An environment whose follower is simulated, its cameras resolved to the simulation at *http_url*.

    As ``resolve_cameras`` resolves them: IP cameras on the simulation's streams, whose fingerprint
    (what claims go by) stays the same wherever the simulation serves.
    """
    data = make_environment(leader=False, cameras=cameras).model_dump(mode="json")
    data["robots"][0]["robot"] |= {"type": "MuJoCo_SO101_Follower", "payload": {"http_url": http_url}}
    for index, camera in enumerate(data["cameras"]):
        camera |= {
            "id": f"00000000-0000-0000-0000-00000000000{index}",
            "driver": "ipcam",
            "fingerprint": {"robot_id": str(FOLLOWER_ID), "camera": f"cam{index}"},
            "payload": {"url": f"{http_url}/cameras/cam{index}/mjpeg", "width": 160, "height": 120, "fps": 30},
        }
    return EnvironmentWithRelations.model_validate(data)


DRAFT = EnvironmentDraft(name="Bench", robots=[{"robot_id": FOLLOWER_ID, "tele_operator": {"type": "none"}}])


class Simulations:
    """Resolves the draft to where the simulation serves now; ``gate`` holds a lookup until set."""

    def __init__(self) -> None:
        self.url = SIM_A
        self.cameras = 1
        self.error: Exception | None = None
        self.gate: asyncio.Event | None = None
        self.looking_up = asyncio.Event()
        self.lookups = 0

    async def resolve(self, _draft):
        self.lookups += 1
        url = self.url  # the address as the lookup starts
        self.looking_up.set()
        if self.gate is not None:
            await self.gate.wait()
        if self.error is not None:
            raise self.error
        return _simulated(url, cameras=self.cameras)


async def _session_on(new_session, simulations: Simulations):
    session = await new_session(Resolvers(environment=simulations.resolve, dataset=_unresolved, model=_unresolved))
    await session._load_draft(DRAFT, unload_incompatible=False)
    simulations.looking_up.clear()  # set again by the next lookup
    return session


async def _unresolved(_what):
    raise AssertionError("not looked up")


def _streamed_from(fake_cameras) -> str:
    """The stream the camera connected to last."""
    return fake_cameras.call_args.kwargs["config"].payload.url


async def test_reloading_looks_the_environment_up_again(new_session, fake_cameras) -> None:
    simulations = Simulations()
    session = await _session_on(new_session, simulations)
    store = session.store
    assert _streamed_from(fake_cameras) == f"{SIM_A}/cameras/cam0/mjpeg"

    simulations.url = SIM_B  # the simulation started again elsewhere; a reload connects there
    await session.reload_environment()

    assert _streamed_from(fake_cameras) == f"{SIM_B}/cameras/cam0/mjpeg"
    assert session.store is store
    await session.stop()


async def test_a_reload_refuses_an_environment_that_changed_its_spec(new_session, fake_cameras) -> None:
    simulations = Simulations()
    session = await _session_on(new_session, simulations)
    simulations.cameras = 2

    with pytest.raises(RuntimeSessionCommandError) as refused:
        await session.reload_environment()

    assert refused.value.error_code == "environment_changed"
    assert session.environment is not None
    await session.stop()


async def test_the_session_follows_its_simulation_to_a_new_address(new_session, fake_cameras) -> None:
    simulations = Simulations()
    session = await _session_on(new_session, simulations)
    statuses = subscribe_statuses(session)

    # Another robot's simulation, or this one on the same address: nothing to do.
    await session.follow_simulation(LEADER_ID, SIM_B, run="1")
    await session.follow_simulation(FOLLOWER_ID, SIM_A, run="1")
    assert simulations.lookups == 1

    simulations.url = SIM_B
    await session.follow_simulation(FOLLOWER_ID, SIM_B, run="2")

    assert _streamed_from(fake_cameras) == f"{SIM_B}/cameras/cam0/mjpeg"
    assert (await asyncio.wait_for(statuses.next(), 1)).component == "environment"  # the UI sees it reload
    await session.follow_simulation(FOLLOWER_ID, SIM_B, run="2")
    assert simulations.lookups == 2
    await session.stop()


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"error": SimulationNotRunningError("Start the simulation", robot_name="Follower")}, "Start the simulation"),
        ({"cameras": 2}, "changed since it was loaded"),
    ],
    ids=["stopped again", "other cameras"],
)
async def test_a_simulation_the_environment_cannot_follow_fails_it_and_says_why(
    new_session, fake_cameras, change, reason
) -> None:
    simulations = Simulations()
    session = await _session_on(new_session, simulations)
    statuses = subscribe_statuses(session)
    simulations.url = SIM_B
    for name, value in change.items():
        setattr(simulations, name, value)

    await session.follow_simulation(FOLLOWER_ID, SIM_B, run="2")

    failed = await next_status(statuses, "environment")
    assert failed.state == "failed"
    assert SIM_B in (failed.error or "") and reason in (failed.error or "")
    assert session.environment is not None  # still loaded, to reload
    await session.stop()


async def test_a_simulation_that_cannot_be_followed_refuses_episodes_over_the_socket(new_session, fake_cameras) -> None:
    """The failure the UI shows is the one Start checks, so a socket client is refused too."""
    from pathlib import Path
    from unittest.mock import patch
    from uuid import uuid4

    from api.runtime_ws import _request
    from schemas.dataset import Dataset
    from tests.workers.fake_dataset import FakeDatasetWorker

    simulations = Simulations()
    session = await _session_on(new_session, simulations)
    dataset = Dataset(id=uuid4(), name="Blocks", default_task="pick", project_id=uuid4(), environment_id=uuid4())
    Path(dataset.path).mkdir(parents=True)
    statuses = subscribe_statuses(session)
    with patch("runtime_session.dataset.DatasetWorker", FakeDatasetWorker):
        await session.load_dataset(dataset)
        simulations.url = SIM_B
        simulations.error = SimulationNotRunningError("Start the simulation", robot_name="Follower")
        await session.follow_simulation(FOLLOWER_ID, SIM_B, run="2")
        assert (await next_status(statuses, "environment")).state == "failed"

        ack = await _request(
            session.bus,
            json.dumps({"command": "start_episode", "request_id": "1", "task": "pick"}),
            session.check_command,
        )
        assert ack.error is not None and ack.error.error_code == "environment_failed"
        assert "Start the simulation" in ack.error.message
        assert not session.state().dataset.is_recording
    await session.stop()


async def test_a_new_run_on_an_address_a_failed_follow_tried_is_followed(new_session, fake_cameras) -> None:
    simulations = Simulations()
    session = await _session_on(new_session, simulations)
    simulations.url, simulations.error = SIM_B, SimulationNotRunningError("Start it", robot_name="Follower")
    await session.follow_simulation(FOLLOWER_ID, SIM_B, run="2")  # it stopped again while being looked up
    await session.follow_simulation(FOLLOWER_ID, SIM_B, run="2")
    assert simulations.lookups == 2  # the load's and the one follow of run 2

    simulations.error = None
    await session.follow_simulation(FOLLOWER_ID, SIM_B, run="3")

    assert _streamed_from(fake_cameras) == f"{SIM_B}/cameras/cam0/mjpeg"
    await session.stop()


async def test_reloads_run_one_at_a_time_so_the_latest_address_wins(new_session, fake_cameras) -> None:
    simulations = Simulations()
    session = await _session_on(new_session, simulations)
    simulations.gate = asyncio.Event()
    reloading = asyncio.create_task(session.reload_environment())  # looks the simulation up at SIM_A
    await asyncio.wait_for(simulations.looking_up.wait(), 1)

    simulations.url = SIM_B  # then it moves, and the session is told while the reload still runs
    following = asyncio.create_task(session.follow_simulation(FOLLOWER_ID, SIM_B, run="2"))
    await asyncio.sleep(0.05)
    assert simulations.lookups == 2  # the follow waits for the reload
    simulations.gate.set()
    await asyncio.wait_for(reloading, 10)
    await asyncio.wait_for(following, 10)

    assert simulations.lookups == 3
    assert _streamed_from(fake_cameras) == f"{SIM_B}/cameras/cam0/mjpeg"
    await session.stop()


async def test_a_failed_follow_says_so_before_a_reload_that_recovers(new_session, fake_cameras) -> None:
    class FailingOnce(Simulations):
        async def resolve(self, draft):
            error, self.error = self.error, None  # only the first lookup, the follow's, fails
            environment = await super().resolve(draft)
            if error is not None:
                raise error
            return environment

    simulations = FailingOnce()
    session = await _session_on(new_session, simulations)
    statuses = subscribe_statuses(session)
    simulations.url, simulations.gate = SIM_B, asyncio.Event()
    simulations.error = SimulationNotRunningError("Start it", robot_name="Follower")
    following = asyncio.create_task(session.follow_simulation(FOLLOWER_ID, SIM_B, run="2"))
    await asyncio.wait_for(simulations.looking_up.wait(), 1)
    reloading = asyncio.create_task(session.reload_environment())  # the user reloads meanwhile
    await asyncio.sleep(0.05)
    gate = simulations.gate
    simulations.gate = None
    gate.set()
    await asyncio.wait_for(following, 10)
    await asyncio.wait_for(reloading, 10)

    environment_states: list[str] = []
    # The command reply and statuses arrive on separate subscriptions. The reply
    # does not guarantee that the final status has reached this subscriber yet.
    async with asyncio.timeout(10):
        while not environment_states or environment_states[-1] != "running":
            status = await statuses.next()
            if status.component == "environment":
                environment_states.append(status.state)
    assert environment_states[-1] == "running"
    assert environment_states.index("failed") < environment_states.index("running")
    assert _streamed_from(fake_cameras) == f"{SIM_B}/cameras/cam0/mjpeg"
    await session.stop()


async def test_a_restart_reported_while_loading_is_followed_once_loaded(new_session, fake_cameras) -> None:
    simulations = Simulations()
    session = await new_session(Resolvers(environment=simulations.resolve, dataset=_unresolved, model=_unresolved))
    simulations.gate = asyncio.Event()
    loading = asyncio.create_task(session._load_draft(DRAFT, unload_incompatible=False))
    await asyncio.wait_for(simulations.looking_up.wait(), 1)  # resolved at SIM_A, not loaded yet

    simulations.url = SIM_B
    await session.follow_simulation(FOLLOWER_ID, SIM_B, run="2")  # nothing loaded to follow yet
    simulations.gate.set()
    simulations.gate = None
    await asyncio.wait_for(loading, 10)

    assert _streamed_from(fake_cameras) == f"{SIM_B}/cameras/cam0/mjpeg"
    await session.stop()


async def test_a_follow_the_socket_leaves_while_reconnecting_finishes_before_teardown(
    new_session, fake_cameras, registry
) -> None:
    simulations = Simulations()
    session = await _session_on(new_session, simulations)
    simulations.url = SIM_B
    reconnecting, release = threading.Event(), threading.Event()
    build = fake_cameras.side_effect

    def slow_to_open(**kwargs):
        if kwargs["config"].payload.url.startswith(SIM_B):
            reconnecting.set()
            release.wait(5)
        return fake_cameras.return_value

    fake_cameras.side_effect = slow_to_open
    finished_early: list[bool] = []

    async def release_later() -> None:
        await asyncio.sleep(0.2)
        finished_early.append(session.finished.is_set())
        release.set()

    # As the socket runs it: in a task group, cancelled when the socket closes, then the session stops.
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(session.follow_simulation, FOLLOWER_ID, SIM_B, "2")
        await asyncio.to_thread(reconnecting.wait, 5)
        releasing = asyncio.create_task(release_later())
        stopping = asyncio.create_task(session.stop())
        tasks.cancel_scope.cancel()
    await asyncio.wait_for(stopping, 15)
    await releasing
    fake_cameras.side_effect = build

    assert finished_early == [False]  # teardown waited for the reload instead of overtaking it
    assert session.environment is None and session.store is None
    assert registry.holder_of_robot(FOLLOWER_ID) is None


@pytest.mark.parametrize("fails", [False, True], ids=["found", "not found"])
async def test_a_follow_still_looking_up_when_the_session_stops_does_nothing_after(
    new_session, fake_cameras, fails
) -> None:
    simulations = Simulations()
    session = await _session_on(new_session, simulations)
    statuses = subscribe_statuses(session)
    simulations.url, simulations.gate = SIM_B, asyncio.Event()
    if fails:
        simulations.error = SimulationNotRunningError("Start it", robot_name="Follower")
    following = asyncio.create_task(session.follow_simulation(FOLLOWER_ID, SIM_B, run="2"))
    await asyncio.wait_for(simulations.looking_up.wait(), 1)
    stopping = asyncio.create_task(session.stop())  # waits for the follow's lookup
    await asyncio.sleep(0.05)
    simulations.gate.set()
    await asyncio.wait_for(stopping, 10)
    await asyncio.wait_for(following, 10)  # does not raise on the closed session

    assert session.finished.is_set() and session.environment is None
    reported = []
    while (status := statuses.poll()) is not None:
        reported.append((status.component, status.state))
    assert ("environment", "failed") not in reported


async def test_stopping_tells_the_socket(new_session) -> None:
    session = await new_session()
    events = subscribe_events(session)
    await session.stop()
    event = await asyncio.wait_for(events.next(), 1)
    assert event.error_code == "session_closed"
    assert not event.session_alive


async def _leader_at(robot_factory, tmp_path, position: list[float]) -> None:
    from tests.workers.fake_robot import FakeRobot

    async def build(robot, _port_finder):
        start = position if robot.id == LEADER_ID else [1.0, 2.0]
        return FakeRobot(str(tmp_path / f"{robot.id}.jsonl"), ["shoulder_pan", "gripper"], start), object()

    robot_factory.build_robot_driver.side_effect = build


async def test_teleop_drives_the_follower_and_none_holds_it(new_session, robot_factory, tmp_path) -> None:
    from schemas.runtime_session import TeleopControlConfig

    await _leader_at(robot_factory, tmp_path, [5.0, 6.0])
    session = await new_session()
    await session.load_environment(make_environment(cameras=0))
    store = session.store
    try:
        await session.set_control(TeleopControlConfig(hz=50, grace_s=0.2))
        assert session.state().control == TeleopControlConfig(hz=50, grace_s=0.2)
        await _until(lambda: store.read(STATE).value.tolist() == [5.0, 6.0])

        await session.set_control(None)
        assert session.state().control is None
        assert store.read(ACTION).value.tolist() == [5.0, 6.0]  # held where it got to
    finally:
        await session.stop()


async def test_home_moves_the_follower_to_its_home_pose_and_a_hold_stops_it(
    new_session, robot_factory, tmp_path, monkeypatch
) -> None:
    from tests.workers.fake_robot import FakeRobot

    async def build(robot, _port_finder):
        # The home pose leaves the gripper where it is.
        home = [46.0, None] if robot.id == FOLLOWER_ID else None
        driver = FakeRobot(
            str(tmp_path / f"{robot.id}.jsonl"), ["shoulder_pan", "gripper"], [1.0, 2.0], home=home, auto_home=True
        )
        return driver, object()

    robot_factory.build_robot_driver.side_effect = build
    # 45 units at 45 a second: a one-second move.
    monkeypatch.setattr("runtime_session.session._HOME_SPEED", 45.0)
    monkeypatch.setattr("runtime_session.session._HOME_MIN_S", 0.2)
    session = await new_session()
    await session.load_environment(make_environment(leader=False, cameras=0))
    store = session.store
    try:
        assert session.state().environment.can_home
        assert session.state().environment.auto_home  # the default the robot was configured with
        await _until(lambda: store.read(STATE) is not None)

        asked_at = time.monotonic()
        await session.set_control(None, home=True)
        action = store.read(ACTION)
        assert action.value.tolist() == [46.0, 2.0]
        assert action.timestamp == pytest.approx(asked_at + 1.0, abs=0.2)  # due later: the worker steps there
        await asyncio.sleep(0.25)
        assert 1.0 < store.read(STATE).value[0] < 46.0  # on its way, not jumped

        await session.set_control(None)  # a hold stops the move where it is
        held = store.read(ACTION).value[0]
        assert 1.0 < held < 46.0
        await asyncio.sleep(0.3)
        assert store.read(STATE).value[0] == pytest.approx(held)

        await session.set_control(None, home=True)
        await _until(lambda: store.read(STATE).value.tolist() == [46.0, 2.0])
    finally:
        await session.stop()


@pytest.mark.parametrize("with_home", [False, True])
async def test_stopping_teleop_keeps_the_command_of_a_joint_the_home_pose_leaves_alone(
    new_session, robot_factory, tmp_path, monkeypatch, with_home
) -> None:
    from schemas.runtime_session import TeleopControlConfig
    from tests.workers.fake_robot import FakeRobot

    async def build(robot, _port_finder):
        if robot.id == LEADER_ID:
            return FakeRobot(str(tmp_path / f"{robot.id}.jsonl"), ["shoulder_pan", "gripper"], [5.0, 6.0]), object()
        # The gripper still reports 2.0 after being commanded to 6.0, as a hand does while it opens.
        driver = FakeRobot(
            str(tmp_path / f"{robot.id}.jsonl"),
            ["shoulder_pan", "gripper"],
            [1.0, 2.0],
            home=[46.0, None] if with_home else None,
            lagging=["gripper"],
        )
        if not with_home:
            driver.hold_command_mask = (False, True)
        return driver, object()

    robot_factory.build_robot_driver.side_effect = build
    monkeypatch.setattr("runtime_session.session._HOME_MIN_S", 0.2)
    session = await new_session()
    await session.load_environment(make_environment(cameras=0))
    store = session.store
    try:
        await session.set_control(TeleopControlConfig(hz=50, grace_s=0.2))
        await _until(lambda: store.read(STATE).value.tolist() == [5.0, 2.0])

        await session.set_control(None)
        assert store.read(ACTION).value.tolist() == [5.0, 6.0]  # not back to the stale 2.0

        if with_home:
            await session.set_control(None, home=True)
            assert store.read(ACTION).value.tolist() == [46.0, 6.0]
    finally:
        await session.stop()


async def _load_opening_hand(session, robot_factory, tmp_path, *, blocked: bool = False) -> None:
    from tests.workers.fake_robot import FakeRobot

    async def build(robot, _port_finder):
        return FakeRobot(
            str(tmp_path / f"{robot.id}.jsonl"),
            ["shoulder_pan", "gripper"],
            [1.0, 0.02],
            home=[46.0, None],
            open_on_home=True,
            lagging=["gripper"] if blocked else [],
        ), object()

    robot_factory.build_robot_driver.side_effect = build
    await session.load_environment(make_environment(leader=False, cameras=0))
    await _until(lambda: session.store.read(STATE) is not None)


async def test_home_needs_no_second_executor_thread(new_session, robot_factory, tmp_path, monkeypatch) -> None:
    from api import runtime_ws

    monkeypatch.setattr(runtime_ws, "_COMMAND_TIMEOUT_S", 5.0)
    session = await new_session()
    await _load_opening_hand(session, robot_factory, tmp_path)
    # The socket occupies the only executor thread until its handler replies.
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1) as executor:
        loop.set_default_executor(executor)
        try:
            home = json.dumps({"command": "set_control", "request_id": "1", "control": None, "home": True})
            ack = await runtime_ws._request(session.bus, home, session.check_command)
        finally:
            loop.set_default_executor(ThreadPoolExecutor())
    assert ack.ok, ack.error
    assert session.store.read(ACTION).value.tolist() == [46.0, 0.08]


async def test_expired_home_does_not_open_the_hand_or_move_the_arm(new_session, robot_factory, tmp_path) -> None:
    from runtime_session.bus import DEADLINE

    session = await new_session()
    await _load_opening_hand(session, robot_factory, tmp_path)
    token = DEADLINE.set(time.monotonic() - 1)
    try:
        with pytest.raises(RuntimeSessionCommandError) as refused:
            await session.set_control(None, home=True)
    finally:
        DEADLINE.reset(token)
    assert refused.value.error_code == "command_timeout"
    assert session.store.read(ACTION).value.tolist() == [1.0, 0.02]


async def test_hand_timeout_does_not_cancel_an_unexpired_home(
    new_session, robot_factory, tmp_path, monkeypatch
) -> None:
    from unittest.mock import AsyncMock

    session = await new_session()
    await _load_opening_hand(session, robot_factory, tmp_path)
    events = subscribe_events(session)
    monkeypatch.setattr(session.bus, "request_in_loop", AsyncMock(side_effect=TimeoutError))
    await session.set_control(None, home=True)
    assert (await _next_error(events)).error_code == "home_gripper_failed"
    assert session.store.read(ACTION).value.tolist() == [46.0, 0.02]


@pytest.mark.parametrize("stopped", [False, True])
@pytest.mark.parametrize("blocked", [False, True])
async def test_home_opens_hand_during_arm_move(
    new_session, robot_factory, tmp_path, blocked, stopped, monkeypatch
) -> None:
    from tests.workers.fake_robot import sent_actions

    monkeypatch.setattr("runtime_session.session._HOME_SPEED", 45.0)
    monkeypatch.setattr("runtime_session.session._HOME_MIN_S", 0.2)
    log = tmp_path / f"{FOLLOWER_ID}.jsonl"
    gate = tmp_path / f"{log.name}.pause_opening"
    if stopped:
        gate.touch()
    session = await new_session()
    try:
        await _load_opening_hand(session, robot_factory, tmp_path, blocked=blocked)
        store = session.store
        events = subscribe_events(session)
        await session.set_control(None, home=True)
        assert store.read(ACTION).value.tolist() == [46.0, 0.08]
        await _until(lambda: store.read(STATE).value[0] > 1.0)
        assert store.read(STATE).value[0] < 46.0
        actions = sent_actions(log)
        assert all(row["action"][1] == 0.08 for row in actions if row["action"][0] > 1.0)
        if stopped:
            await _until((tmp_path / f"{log.name}.opening").exists)
            await session.set_control(None)
            held = store.read(ACTION)
            assert 1.0 < held.value[0] < 46.0
            assert held.value[1] == 0.08
            gate.unlink()
            await _until((tmp_path / f"{log.name}.opening_done").exists)
        if blocked:
            error = await _next_error(events)
            assert error.error_code == "home_gripper_failed"
            assert "Hand blocked" in error.message
        if stopped:
            finished = time.monotonic()
            await _until(lambda: store.read(STATE).timestamp > finished)
            assert store.read(STATE).value[0] == pytest.approx(held.value[0])
            assert store.read(ACTION).timestamp == held.timestamp
            assert store.read(ACTION).value.tolist() == held.value.tolist()
            assert sent_actions(log)[-1]["action"] == held.value.tolist()
            return
        await _until(lambda: store.read(STATE).value[0] == 46.0)
        assert store.read(ACTION).value.tolist() == [46.0, 0.08]
    finally:
        await session.stop()


async def test_home_and_hold_preserve_grasp_despite_measured_width(new_session, robot_factory, tmp_path) -> None:
    from tests.workers.fake_robot import FakeRobot

    async def build(robot, _port_finder):
        driver = FakeRobot(str(tmp_path / "hand.jsonl"), ["arm", "gripper"], [1.0, 0.03], home=[46.0, None])
        driver.hold_command_mask = (False, True)
        return driver, object()

    robot_factory.build_robot_driver.side_effect = build
    session = await new_session()
    await session.load_environment(make_environment(leader=False, cameras=0))
    store = session.store
    try:
        await _until(lambda: store.read(STATE) is not None)
        store.write(ACTION, [1.0, 0.0], timestamp=time.monotonic() + 10)
        await session.set_control(None, home=True)
        assert store.read(ACTION).value.tolist() == [46.0, 0.0]
        await session.set_control(None)
        assert store.read(ACTION).value[1] == 0.0
    finally:
        await session.stop()


async def test_home_without_a_home_pose_is_refused_and_holds(new_session, robot_factory, tmp_path) -> None:
    from tests.workers.fake_robot import FakeRobot

    async def build(robot, _port_finder):
        # Asking for Auto-home by default does nothing without a home pose.
        driver = FakeRobot(str(tmp_path / f"{robot.id}.jsonl"), ["shoulder_pan", "gripper"], [1.0, 2.0], auto_home=True)
        return driver, object()

    robot_factory.build_robot_driver.side_effect = build
    session = await new_session()
    await session.load_environment(make_environment(leader=False, cameras=0))
    store = session.store
    try:
        assert not session.state().environment.can_home
        assert not session.state().environment.auto_home
        await _until(lambda: store.read(STATE) is not None)
        with pytest.raises(RuntimeSessionCommandError, match="no home pose") as refused:
            await session.set_control(None, home=True)
        assert refused.value.error_code == "no_home_pose"
        assert store.read(ACTION).value.tolist() == [1.0, 2.0]
    finally:
        await session.stop()


def _saved_settings(robot_factory, tmp_path) -> dict:
    """Build every robot from the returned settings, which a test changes as saving the robot would."""
    from tests.workers.fake_robot import FakeRobot

    saved = {"gain": 1.0, "joints": ["shoulder_pan", "gripper"], "error": None}

    async def build(robot, _port_finder):
        if saved["error"]:
            raise ValueError(saved["error"])
        start = [5.0, 6.0] if robot.id == LEADER_ID else [1.0, 2.0]
        joints = saved["joints"]
        log = str(tmp_path / f"{robot.id}.jsonl")
        return FakeRobot(log, joints, start[: len(joints)], gain=saved["gain"], home=saved.get("home")), object()

    robot_factory.build_robot_driver.side_effect = build
    return saved


async def _next_error(events, within: float = 5.0):
    async with asyncio.timeout(within):
        while (event := await events.next()).type != "error":
            pass
    return event


async def test_a_saved_setting_reaches_a_follower_at_rest_without_a_reconnect(
    new_session, robot_factory, tmp_path
) -> None:
    from tests.workers.fake_robot import gains

    saved = _saved_settings(robot_factory, tmp_path)
    environment = make_environment(leader=False, cameras=0)
    log = tmp_path / f"{FOLLOWER_ID}.jsonl"
    session = await new_session()
    await session.load_environment(environment)
    events = subscribe_events(session)
    try:
        saved["error"] = "bad port"
        await session.apply_saved_robot(environment.robots[0].robot)
        assert "bad port" in (await _next_error(events)).message
        assert "bad port" in (await asyncio.wait_for(events.next(), 1)).data.environment.settings_notice
        saved["error"] = None
        saved["gain"] = 2.0
        await session.apply_saved_robot(environment.robots[0].robot)
        assert gains(log) == [1.0, 2.0]  # connected once, then changed in place
        assert (await asyncio.wait_for(events.next(), 1)).data.environment.settings_notice is None

        await session.reload_environment()
        assert gains(log) == [1.0, 2.0, 2.0]  # and it connects with the saved setting from then on
    finally:
        await session.stop()


@pytest.mark.parametrize("expired", [True, False])
async def test_settings_timeout_requires_reload_before_moving(
    new_session, robot_factory, tmp_path, monkeypatch, expired: bool
) -> None:
    from runtime_session.bus import Bus
    from schemas.runtime_session import TeleopControlConfig
    from tests.workers.fake_robot import gains
    from workers.robot_worker import SETTINGS

    request = Bus.request

    async def lose_reply(bus, key, message, response, **kwargs):
        if key != SETTINGS:
            return await request(bus, key, message, response, **kwargs)
        assert time.monotonic() < message.deadline <= time.monotonic() + kwargs["timeout"]
        if expired:
            message.deadline = time.monotonic() - 1
        await request(bus, key, message, response, **kwargs)
        raise TimeoutError

    saved = _saved_settings(robot_factory, tmp_path)
    environment = make_environment(cameras=0)
    follower = environment.robots[0].robot
    log = tmp_path / f"{FOLLOWER_ID}.jsonl"
    session = await new_session()
    await session.load_environment(environment)
    monkeypatch.setattr(Bus, "request", lose_reply)
    try:
        saved["gain"] = 2.0
        await session.apply_saved_robot(follower)
        assert gains(log) == ([1.0] if expired else [1.0, 2.0])
        saved["gain"] = 1.0
        await session.apply_saved_robot(follower)
        assert "unconfirmed" in session.environment.settings_notice
        control = TeleopControlConfig(hz=50, grace_s=0.2)
        with pytest.raises(RuntimeSessionCommandError, match="unconfirmed"):
            await session.set_control(control)
        with pytest.raises(RuntimeSessionCommandError, match="unconfirmed"):
            await session.set_control(None, home=True)
        await session.set_control(None)
        await session.reload_environment()
        assert gains(log)[-1] == 1.0
        assert session.environment.settings_notice is None
        await session.set_control(control)
    finally:
        await session.stop()


@pytest.mark.parametrize("follower", [True, False])
async def test_saved_robot_with_opposite_role_is_not_built_or_staged(
    new_session, robot_factory, tmp_path, follower: bool
) -> None:
    from robots.catalog.registry import RobotCatalogRegistry
    from tests.workers.fake_robot import gains

    saved = _saved_settings(robot_factory, tmp_path)
    robot_factory.catalog_registry = RobotCatalogRegistry()
    environment = make_environment(cameras=0)
    row = environment.robots[0]
    robot = row.robot if follower else row.tele_operator.robot
    session = await new_session()
    await session.load_environment(environment)
    try:
        saved["gain"] = 2.0
        opposite = row.tele_operator.robot if follower else row.robot
        robot_factory.build_robot_driver.reset_mock()
        await session.apply_saved_robot(opposite.model_copy(update={"id": robot.id}))
        robot_factory.build_robot_driver.assert_not_awaited()
        assert "cannot be used as" in session.environment.settings_notice
        await session.reload_environment()
        assert gains(tmp_path / f"{robot.id}.jsonl") == [1.0, 1.0]
    finally:
        await session.stop()


async def test_a_robot_saved_while_a_control_runs_waits_for_a_reload(new_session, robot_factory, tmp_path) -> None:
    from schemas.runtime_session import TeleopControlConfig
    from tests.workers.fake_robot import gains

    saved = _saved_settings(robot_factory, tmp_path)
    environment = make_environment(cameras=0)
    log = tmp_path / f"{FOLLOWER_ID}.jsonl"
    session = await new_session()
    await session.load_environment(environment)
    events = subscribe_events(session)
    try:
        await session.set_control(TeleopControlConfig(hz=50, grace_s=0.2))
        saved["gain"] = 2.0
        await session.apply_saved_robot(environment.robots[0].robot)
        error = await _next_error(events)
        assert error.error_code == "environment_reload_required"
        assert error.session_alive
        assert "Reload the environment" in error.message
        assert gains(log) == [1.0]  # the driven follower was left alone
        assert session.state().control is not None

        await session.reload_environment()
        assert gains(log) == [1.0, 2.0]
    finally:
        await session.stop()


async def test_deferred_home_is_inactive_until_reload_and_can_be_reverted(new_session, robot_factory, tmp_path) -> None:
    saved = _saved_settings(robot_factory, tmp_path)
    environment = make_environment(leader=False, cameras=0)
    follower = environment.robots[0].robot
    session = await new_session()
    await session.load_environment(environment)
    try:
        saved["home"] = [30.0, None]
        await session.apply_saved_robot(follower)
        assert "Reload" in session.environment.settings_notice
        assert not session.state().environment.can_home
        with pytest.raises(RuntimeSessionCommandError, match="no home pose"):
            await session.set_control(None, home=True)
        saved["home"] = None
        await session.apply_saved_robot(follower)
        assert session.environment.settings_notice is None
        await session.reload_environment()
        assert not session.state().environment.can_home
        saved["home"] = [30.0, None]
        await session.apply_saved_robot(follower)
        assert not session.state().environment.can_home
        await session.reload_environment()
        assert session.state().environment.can_home
    finally:
        await session.stop()


async def test_saved_settings_that_cannot_be_used_are_reported_and_change_nothing(
    new_session, robot_factory, tmp_path
) -> None:
    from tests.workers.fake_robot import gains

    saved = _saved_settings(robot_factory, tmp_path)
    environment = make_environment(leader=False, cameras=0)
    follower = environment.robots[0].robot
    log = tmp_path / f"{FOLLOWER_ID}.jsonl"
    session = await new_session()
    await session.load_environment(environment)
    events = subscribe_events(session)
    try:
        saved["error"] = "CPU 99 cannot be used"
        await session.apply_saved_robot(follower)
        error = await _next_error(events)
        assert error.error_code == "robot_settings_invalid"
        assert "CPU 99 cannot be used" in error.message

        # The store is laid out for the joints the environment was loaded with.
        saved.update(error=None, joints=["shoulder_pan"], gain=2.0)
        await session.apply_saved_robot(follower)
        assert (await _next_error(events)).error_code == "environment_load_required"

        # A robot the environment does not use is not looked at.
        builds = robot_factory.build_robot_driver.await_count
        await session.apply_saved_robot(follower.model_copy(update={"id": LEADER_ID}))
        assert robot_factory.build_robot_driver.await_count == builds

        await session.reload_environment()
        assert gains(log) == [1.0, 1.0]  # still the settings it was loaded with
    finally:
        await session.stop()


async def test_set_control_needs_an_environment(new_session) -> None:
    from schemas.runtime_session import TeleopControlConfig

    session = await new_session()
    with pytest.raises(RuntimeSessionCommandError, match="Load an environment"):
        await session.set_control(TeleopControlConfig())
    await session.stop()


async def test_teleop_without_a_leader_is_refused_and_holds(new_session) -> None:
    from schemas.runtime_session import TeleopControlConfig

    session = await new_session()
    await session.load_environment(make_environment(leader=False, cameras=0))
    try:
        with pytest.raises(ValueError, match="leader arm"):
            await session.set_control(TeleopControlConfig())
        assert session.state().control is None
    finally:
        await session.stop()


async def test_a_failing_control_reports_and_falls_back_to_hold(new_session) -> None:
    from schemas.runtime_session import TeleopControlConfig

    session = await new_session()
    statuses = subscribe_statuses(session)
    await session.load_environment(make_environment(cameras=0))
    try:

        def unplugged():
            raise ConnectionError("leader unplugged")

        await session.set_control(TeleopControlConfig())
        session.leader.get_observation = unplugged  # while it runs
        status = await next_status(statuses, "control", within=5)
        assert status.state == "failed" and "leader unplugged" in status.error
        await _until(lambda: session.state().control is None)
        assert session.environment is not None  # the environment stays loaded
    finally:
        await session.stop()


async def test_a_stopped_session_loads_nothing(new_session, registry) -> None:
    session = await new_session()
    await session.stop()
    assert registry.get(session.id) is None
    with pytest.raises(RuntimeSessionCommandError, match="closed"):
        await session.load_environment(make_environment(cameras=0))


SIMULATION = "http://127.0.0.1:50488"


async def test_teleop_is_refused_where_the_autopilot_leads(new_session) -> None:
    from schemas.runtime_session import TeleopControlConfig

    session = await new_session()
    await session.load_environment(make_environment(cameras=0, autopilot_url=SIMULATION))
    assert session.state().environment.autopilot
    assert session.leader is None  # autopilot recording builds the leader it follows

    with pytest.raises(ValueError, match="only while it records automatically"):
        await session.set_control(TeleopControlConfig())
    assert session.state().control is None
    await session.stop()


async def test_set_control_refuses_the_autopilot_recording_control(new_session) -> None:
    from schemas.runtime_session import AutopilotControlConfig

    session = await new_session()
    await session.load_environment(make_environment(cameras=0))
    with pytest.raises(RuntimeSessionCommandError, match="start_autopilot_recording"):
        await session.set_control(AutopilotControlConfig())
    await session.stop()
