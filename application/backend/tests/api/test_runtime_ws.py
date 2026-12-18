from __future__ import annotations

import asyncio
import datetime
import json
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.dependencies import (
    get_camera_claim_registry,
    get_camera_service,
    get_dataset_service,
    get_project_service,
    get_robot_client_factory,
    get_robot_service,
    get_runtime_session_registry,
    get_simulation_manager,
)
from api.runtime_ws import _follow_simulations, _sample_store, observation_message
from main import app
from robots.catalog.registry import RobotCatalogRegistry
from runtime_session.store import ACTION, STATE, Sample
from schemas.runtime_session import ObservationFrame, ObservationMessage
from schemas.simulation import Simulation, SimulationStatus, simulation_run
from tests.runtime_session.fixtures import FOLLOWER_ID, LEADER_ID, make_environment

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

PROJECT_ID = uuid4()
ENVIRONMENT = make_environment()


def _draft() -> dict:
    return {
        "name": "Bench",
        "robots": [{"robot_id": str(FOLLOWER_ID), "tele_operator": {"type": "robot", "robot_id": str(LEADER_ID)}}],
        "cameras": [{"camera_id": str(ENVIRONMENT.cameras[0].id)}],
    }


@pytest.fixture
def client(robot_factory, registry, camera_claims, fake_cameras) -> Iterator[TestClient]:
    rows = {FOLLOWER_ID: ENVIRONMENT.robots[0].robot, LEADER_ID: ENVIRONMENT.robots[0].tele_operator.robot}
    robots = SimpleNamespace(get_robot_by_id=AsyncMock(side_effect=lambda _project, robot_id: rows[robot_id]))
    cameras = SimpleNamespace(get_camera_by_id=AsyncMock(return_value=ENVIRONMENT.cameras[0]))
    projects = SimpleNamespace(get_project_by_id=AsyncMock(return_value=SimpleNamespace(name="Alpha")))
    # No robot here is simulated, so the leader stays as it is, and no simulation starts.
    simulations = SimpleNamespace(
        point_leader_at_follower=AsyncMock(side_effect=lambda _project, *robots: robots),
        subscribe=lambda: _states(),
        state=Simulation,  # none runs
    )
    app.dependency_overrides.update(
        {
            get_project_service: lambda: projects,
            get_robot_service: lambda: robots,
            get_camera_service: lambda: cameras,
            get_robot_client_factory: lambda: robot_factory,
            get_runtime_session_registry: lambda: registry,
            get_camera_claim_registry: lambda: camera_claims,
            get_simulation_manager: lambda: simulations,
        }
    )
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


@asynccontextmanager
async def _states(*states: Simulation) -> AsyncIterator[asyncio.Queue[Simulation]]:
    """``SimulationManager.subscribe``, delivering *states*."""
    queue: asyncio.Queue[Simulation] = asyncio.Queue()
    for state in states:
        queue.put_nowait(state)
    yield queue


async def test_a_session_follows_the_simulation_of_its_project_s_robots() -> None:
    robot_id, other_project = uuid4(), uuid4()
    session = SimpleNamespace(project_id=PROJECT_ID, follow_simulation=AsyncMock())
    started = datetime.datetime(2026, 11, 12, 13, 0, tzinfo=datetime.UTC)
    running = {
        "status": SimulationStatus.RUNNING,
        "robot_id": robot_id,
        "http_url": "http://127.0.0.1:50123",
        "started_at": started,
    }
    simulations = SimpleNamespace(
        subscribe=lambda: _states(
            Simulation(status=SimulationStatus.STARTING, project_id=PROJECT_ID, robot_id=robot_id),
            Simulation(**running, project_id=other_project),
            Simulation(**running, project_id=PROJECT_ID),
        )
    )

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(_follow_simulations(session, simulations), 0.2)

    run = simulation_run(Simulation(**running, project_id=PROJECT_ID))
    session.follow_simulation.assert_awaited_once_with(robot_id, "http://127.0.0.1:50123", run=run)


def _url() -> str:
    return f"/api/projects/{PROJECT_ID}/runtime/ws?hz=30"


def _receive_until(websocket, predicate, limit: int = 200) -> dict:
    for _ in range(limit):
        message = websocket.receive()
        if "text" in message and predicate(parsed := json.loads(message["text"])):
            return parsed
    raise AssertionError("message never arrived")


class _Socket:
    """Send commands and read acks, keeping the latest state meanwhile.

    The session publishes its state as soon as it changes, so a state can arrive
    before the ack of the command that changed it.
    """

    def __init__(self, websocket) -> None:
        self.websocket = websocket
        self.state: dict = {}

    def receive_until(self, predicate, limit: int = 300) -> dict:
        for _ in range(limit):
            message = self.websocket.receive()
            if "text" not in message:
                continue
            parsed = json.loads(message["text"])
            if parsed["type"] == "state":
                self.state = parsed["data"]
            if predicate(parsed):
                return parsed
        raise AssertionError("message never arrived")

    def ack(self, command: dict) -> dict:
        self.websocket.send_json({**command, "request_id": command["command"]})
        return self.receive_until(lambda m: m["type"] == "ack" and m["request_id"] == command["command"])

    def until_state(self, predicate) -> dict:
        if not (self.state and predicate(self.state)):
            self.receive_until(lambda m: m["type"] == "state" and predicate(m["data"]))
        return self.state


def _parse_observation(data: bytes) -> tuple[dict, dict[str, bytes]]:
    length = int.from_bytes(data[:4], "big")
    header = json.loads(data[4 : 4 + length])
    frames, offset = {}, 4 + length
    for frame in header["frames"]:
        frames[frame["key"]] = data[offset : offset + frame["size"]]
        offset += frame["size"]
    return header, frames


async def test_camera_less_homing_streams_measurements_before_arrival(monkeypatch) -> None:
    store = Mock()
    store.spec.observations = {}
    measured = {STATE: 1.0, ACTION: 10.0}
    store.read.side_effect = lambda key: Sample(np.array([measured[key]]), ("a.pos",), measured[key])
    socket = AsyncMock()
    session = Mock(store=store)

    async def tick():
        if measured[STATE] == 2.0:
            raise asyncio.CancelledError
        measured[STATE] = 2.0

    monkeypatch.setattr("api.runtime_ws.Rate", Mock(return_value=SimpleNamespace(sleep=tick)))
    with pytest.raises(asyncio.CancelledError):
        await _sample_store(socket, session, 20)
    headers = [_parse_observation(call.args[0])[0] for call in socket.send_bytes.await_args_list]
    assert [header["state"]["a.pos"] for header in headers] == [1.0, 2.0]
    assert [header["action"]["a.pos"] for header in headers] == [10.0, 10.0]


def test_observation_message_layout() -> None:
    header = ObservationMessage(
        timestamp=2.0, state={"a.pos": 1.0}, action=None, frames=[ObservationFrame(key="cam 0", timestamp=2.0, size=4)]
    )
    parsed, frames = _parse_observation(observation_message(header, [b"jpeg"]))
    assert parsed == header.model_dump(mode="json")
    assert frames == {"cam 0": b"jpeg"}


def test_load_stream_and_unload(client: TestClient, registry) -> None:
    with client.websocket_connect(_url()) as websocket:
        first = websocket.receive_json()
        assert first["type"] == "state" and first["data"]["environment"] is None
        socket = _Socket(websocket)

        ack = socket.ack({"command": "load_environment", "environment": _draft()})
        assert ack == {"type": "ack", "request_id": "load_environment", "ok": True, "error": None, "result": None}
        state = socket.until_state(lambda data: data["environment"] is not None)
        assert state["environment"]["joint_names"] == ["shoulder_pan.pos", "gripper.pos"]
        assert [s.info().environment_name for s in registry.sessions()] == ["Bench"]

        for _ in range(200):
            message = websocket.receive()
            if message.get("bytes"):
                observation, frames = _parse_observation(message["bytes"])
                # Camera frames, robot state, and action can become available independently.
                if frames and observation["state"] is not None and observation["action"] is not None:
                    break
        else:
            raise AssertionError("no observation with a camera frame, robot state, and robot action")
        assert observation["state"] == {"shoulder_pan.pos": 1.0, "gripper.pos": 2.0}
        assert observation["action"] == {"shoulder_pan.pos": 1.0, "gripper.pos": 2.0}
        assert set(frames) == {"cam 0"}
        assert frames["cam 0"].startswith(b"\xff\xd8")  # a JPEG

        assert socket.ack({"command": "unload_environment"})["ok"]
    assert registry.sessions() == []
    assert registry.holder_of_robot(FOLLOWER_ID) is None


def test_bad_commands_get_a_failed_ack(client: TestClient) -> None:
    with client.websocket_connect(_url()) as websocket:
        websocket.receive_json()
        websocket.send_json({"command": "fly", "request_id": "7"})
        ack = websocket.receive_json()
        assert ack["request_id"] == "7" and not ack["ok"] and ack["error"]["error_code"] == "command_unavailable"
        websocket.send_json({"command": "set_control", "request_id": "8"})  # missing its control
        ack = websocket.receive_json()
        assert ack["request_id"] == "8" and ack["error"]["error_code"] == "invalid_command"
        websocket.send_text("not json")
        assert websocket.receive_json()["error"]["error_code"] == "invalid_command"


def test_sessions_socket_pushes_changes_and_stop_closes_the_session(client: TestClient) -> None:
    with client.websocket_connect("/api/runtime/sessions/ws") as sessions:
        assert sessions.receive_json() == {"sessions": []}
        with client.websocket_connect(_url()) as websocket:
            websocket.receive_json()
            websocket.send_json({"command": "load_environment", "request_id": "1", "environment": _draft()})
            assert _receive_until(websocket, lambda m: m["type"] == "ack")["ok"]

            listed = sessions.receive_json()["sessions"]
            while not listed or listed[0]["environment_name"] is None:  # opened, then loaded
                listed = sessions.receive_json()["sessions"]
            [session] = listed
            assert session["environment_name"] == "Bench"
            assert set(session["robot_ids"]) == {str(FOLLOWER_ID), str(LEADER_ID)}

            with client.websocket_connect(f"/api/projects/{PROJECT_ID}/robots/{FOLLOWER_ID}/observations/ws") as form:
                refused = form.receive_json()
            assert refused["error_code"] == "device_in_use"
            assert "Bench" in refused["message"]
            assert client.delete(f"/api/projects/{PROJECT_ID}/robots/{FOLLOWER_ID}").status_code == 423

            assert client.post(f"/api/runtime/sessions/{session['session_id']}/stop").status_code == 204
            closed = _receive_until(websocket, lambda m: m["type"] == "error")
            assert closed["error_code"] == "session_closed" and not closed["session_alive"]
        while sessions.receive_json()["sessions"]:
            pass
    assert client.post("/api/runtime/sessions/nope/stop").status_code == 404


def test_set_control_is_acked_and_reported_in_state(client: TestClient) -> None:
    with client.websocket_connect(_url()) as websocket:
        websocket.receive_json()
        socket = _Socket(websocket)
        refused = socket.ack({"command": "set_control", "control": {"type": "teleop"}})
        assert refused["error"]["error_code"] == "no_environment"

        assert socket.ack({"command": "load_environment", "environment": _draft()})["ok"]
        assert socket.ack({"command": "set_control", "control": {"type": "teleop", "hz": 50}})["ok"]
        state = socket.until_state(lambda data: data["control"] is not None)
        assert state["control"] == {"type": "teleop", "hz": 50.0, "grace_s": 3.0}  # the defaults

        assert socket.ack({"command": "set_control", "control": None})["ok"]
        assert socket.until_state(lambda data: data["control"] is None)["control"] is None

        # ``home`` reaches the session: this follower has no home pose to move to.
        refused = socket.ack({"command": "set_control", "control": None, "home": True})
        assert refused["error"]["error_code"] == "no_home_pose"


def test_recording_commands_over_the_socket(client: TestClient) -> None:
    from pathlib import Path
    from unittest.mock import patch

    from schemas.dataset import Dataset
    from tests.workers.fake_dataset import FakeDatasetWorker

    ours = Dataset(id=uuid4(), name="Blocks", default_task="pick", project_id=PROJECT_ID, environment_id=uuid4())
    theirs = Dataset(id=uuid4(), name="Other", default_task="pick", project_id=uuid4(), environment_id=uuid4())
    Path(ours.path).mkdir(parents=True)
    datasets = {ours.id: ours, theirs.id: theirs}
    app.dependency_overrides[get_dataset_service] = lambda: SimpleNamespace(
        get_dataset_by_id=AsyncMock(side_effect=lambda dataset_id: datasets[dataset_id])
    )

    with (
        patch("runtime_session.dataset.DatasetWorker", FakeDatasetWorker),
        client.websocket_connect(_url()) as websocket,
    ):
        websocket.receive_json()
        socket = _Socket(websocket)
        assert socket.ack({"command": "load_environment", "environment": _draft()})["ok"]
        unavailable = socket.ack({"command": "start_episode", "task": "pick"})
        assert unavailable["error"]["error_code"] == "command_unavailable"
        refused = socket.ack({"command": "load_dataset", "dataset_id": str(theirs.id)})
        assert refused["error"]["error_code"] == "Dataset_not_found"  # as the REST API reports it

        assert socket.ack({"command": "load_dataset", "dataset_id": str(ours.id)})["ok"]
        assert socket.ack({"command": "start_episode", "task": "pick"})["ok"]
        time.sleep(0.3)  # record enough frames: a shorter episode is refused as too short
        assert socket.ack({"command": "save_episode"})["ok"]
        # The worker publishes its new status; the session shows it.
        state = socket.until_state(lambda data: (data["dataset"] or {}).get("episodes_recorded") == 1)
        assert not state["dataset"]["is_recording"]
        failed = socket.ack({"command": "save_episode"})
        assert failed["error"]["error_code"] == "no_episode"
        assert "No episode" in failed["error"]["message"]
        # Swapping to an environment the dataset does not fit is refused with what it would unload.
        Path(ours.path, "meta").mkdir()
        Path(ours.path, "meta", "info.json").write_text(
            json.dumps(
                {
                    "fps": 30,
                    "features": {
                        "observation.state": {"shape": [2], "names": ["shoulder_pan.pos", "gripper.pos"]},
                        "action": {"shape": [2], "names": ["shoulder_pan.pos", "gripper.pos"]},
                        "observation.images.cam 0": {"shape": [120, 160, 3]},
                    },
                }
            )
        )
        no_cameras = {**_draft(), "cameras": []}
        refused = socket.ack({"command": "load_environment", "environment": no_cameras})
        assert refused["error"]["error_code"] == "incompatible_parts"
        assert refused["error"]["parts"][0]["part"] == "dataset"
        swapped = socket.ack({"command": "load_environment", "environment": no_cameras, "unload_incompatible": True})
        assert swapped["ok"]
        assert socket.until_state(lambda data: data["dataset"] is None)["environment"]["cameras"] == []


def test_load_and_reload_reject_wrong_robot_roles_without_replacing_the_environment(
    client: TestClient, registry, robot_factory
) -> None:
    catalog = RobotCatalogRegistry()
    robot_factory.catalog_registry.get_definition.side_effect = catalog.get_definition
    with client.websocket_connect(_url()) as websocket:
        websocket.receive_json()
        socket = _Socket(websocket)
        draft = _draft()
        draft["robots"][0]["tele_operator"]["robot_id"] = str(FOLLOWER_ID)
        rejected = socket.ack({"command": "load_environment", "environment": draft})
        assert not rejected["ok"]
        assert rejected["error"]["error_code"] == "invalid_session_command"
        assert rejected["error"]["message"] == "'Follower' is a follower and cannot be used as a leader."
        assert registry.holder_of_robot(FOLLOWER_ID) is None
        robot_factory.build_robot_driver.assert_not_awaited()

        assert socket.ack({"command": "load_environment", "environment": _draft()})["ok"]
        [session] = registry.sessions()
        leader, store, environment = session.leader, session.store, session.environment
        assert leader is not None and leader.is_connected()
        robot_factory.build_robot_driver.reset_mock()
        follower_definition = catalog.get_definition("SO101_Follower")
        robot_factory.catalog_registry.get_definition.side_effect = None
        robot_factory.catalog_registry.get_definition.return_value = follower_definition

        rejected = socket.ack({"command": "reload_environment"})
        assert not rejected["ok"]
        assert rejected["error"]["error_code"] == "invalid_session_command"
        assert rejected["error"]["message"] == "'Leader' is a follower and cannot be used as a leader."
        robot_factory.build_robot_driver.assert_not_awaited()
        assert session.leader is leader and leader.is_connected()
        assert session.store is store and session.environment is environment
        assert registry.holder_of_robot(FOLLOWER_ID) is registry.holder_of_robot(LEADER_ID) is session
