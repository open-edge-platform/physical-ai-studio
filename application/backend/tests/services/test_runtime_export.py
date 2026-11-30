from __future__ import annotations

import json
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import pytest
from physicalai.config import Config, validate_config
from physicalai.runtime import RobotRuntime

from robots.robot_client_factory import RobotClientFactory
from schemas import SerialPortInfo
from schemas.project_camera import CameraAdapter
from schemas.robot import RobotAdapter
from schemas.runtime_session import ExecutionConfig
from services.runtime_export import (
    build_runtime_config,
    policy_source_fragment,
    rtc_chunk_size,
    runtime_config_change_me,
    runtime_export_readme,
)

if TYPE_CHECKING:
    from pathlib import Path


class FakePortFinder:
    def __init__(self, *, discovers: bool = True) -> None:
        self._discovers = discovers

    async def find_port(self, port_info: SerialPortInfo) -> str | None:
        return port_info.connection_string if self._discovers else None


def _robot_factory(*, discovers: bool = True) -> RobotClientFactory:
    return RobotClientFactory(robot_manager=FakePortFinder(discovers=discovers))  # type: ignore[arg-type]


def _stub_device_paths(mocker: Any) -> None:
    mocker.patch("robots.robot_client_factory.resolve_serial_device", return_value="/dev/serial/by-id/test-robot")


def _calibration() -> dict[str, dict[str, int]]:
    names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    return {
        name: {"id": index + 1, "drive_mode": 0, "homing_offset": 0, "range_min": 0, "range_max": 4095}
        for index, name in enumerate(names)
    }


def _robot(role: str) -> Any:
    return RobotAdapter.validate_python(
        {
            "id": str(uuid4()),
            "name": role,
            "type": f"SO101_{role.title()}",
            "payload": {
                "connection_string": "/dev/ttyACM0",
                "serial_number": "ABC123",
                "calibration": _calibration(),
            },
        }
    )


def _camera(*, name: str = "Overhead Camera") -> Any:
    return CameraAdapter.validate_python(
        {
            "id": str(uuid4()),
            "driver": "usb_camera",
            "name": name,
            "fingerprint": {"serial": "test-camera"},
            "hardware_name": "Camera",
            "payload": {"width": 640, "height": 480, "fps": 30},
        }
    )


async def test_builder_emits_valid_runtime_recipe_and_round_trips(mocker: Any) -> None:
    _stub_device_paths(mocker)
    document = await build_runtime_config(
        follower=_robot("follower"),
        leader=_robot("leader"),
        cameras=[_camera()],
        fps=30,
        robot_factory=_robot_factory(),
    )

    validate_config(document)
    assert document["class_path"] == "physicalai.runtime.RobotRuntime"
    assert document["init_args"]["cameras"].keys() == {"overhead camera"}
    camera_device = document["init_args"]["cameras"]["overhead camera"]["init_args"]["camera"]["init_args"]["device"]
    assert camera_device == {"serial": "test-camera"}
    calibration = document["init_args"]["robot"]["init_args"]["robot"]["init_args"]["calibration"]
    assert isinstance(calibration, dict)

    with NamedTemporaryFile(mode="w", suffix=".yaml") as config_file:
        config_file.write(Config.from_dict(document).to_yaml())
        config_file.flush()
        runtime = RobotRuntime.from_config(config_file.name)
    assert isinstance(runtime, RobotRuntime)


async def test_builder_marks_unstable_device_paths(mocker: Any) -> None:
    mocker.patch("robots.robot_client_factory.resolve_serial_device", side_effect=lambda device: device)
    document = await build_runtime_config(
        follower=_robot("follower"),
        leader=_robot("leader"),
        cameras=[_camera()],
        fps=30,
        robot_factory=_robot_factory(),
    )

    assert runtime_config_change_me(document) == ["/dev/ttyACM0", "/dev/ttyACM0"]


async def test_builder_refuses_a_robot_that_is_not_attached() -> None:
    """Without ``allow_stored_port``, a port nobody has seen is refused."""
    with pytest.raises(ValueError, match="Could not resolve a serial port"):
        await build_runtime_config(
            follower=_robot("follower"),
            leader=None,
            cameras=[],
            fps=30,
            robot_factory=_robot_factory(discovers=False),
        )


async def test_export_keeps_the_stored_port_when_the_robot_is_absent(mocker: Any) -> None:
    """An exported config describes a rig that does not have to be plugged in."""
    mocker.patch("robots.robot_client_factory.resolve_serial_device", side_effect=lambda device: device)
    document = await build_runtime_config(
        follower=_robot("follower"),
        leader=None,
        cameras=[],
        fps=30,
        robot_factory=_robot_factory(discovers=False),
        allow_stored_port=True,
    )

    port = document["init_args"]["robot"]["init_args"]["robot"]["init_args"]["port"]
    assert port == "/dev/ttyACM0"
    assert runtime_config_change_me(document) == ["/dev/ttyACM0"]


async def test_change_me_lists_unstable_ports_not_the_accelerator(mocker: Any) -> None:
    mocker.patch("robots.robot_client_factory.resolve_serial_device", side_effect=lambda device: device)
    document = await build_runtime_config(
        follower=_robot("follower"),
        leader=None,
        cameras=[_camera()],
        fps=30,
        robot_factory=_robot_factory(discovers=False),
        allow_stored_port=True,
        action_source=policy_source_fragment(
            export_dir="./exports/openvino",
            backend="openvino",
            device="cpu",
        ),
    )

    unresolved = runtime_config_change_me(document)
    assert "/dev/ttyACM0" in unresolved
    assert "cpu" not in unresolved
    for accelerator in ("CPU", "GPU", "gpu"):
        document["init_args"]["action_source"]["init_args"]["model"]["init_args"]["device"] = accelerator
        assert accelerator not in runtime_config_change_me(document)


async def test_cameras_validate_on_connect_and_never_overwrite(mocker: Any) -> None:
    _stub_device_paths(mocker)
    document = await build_runtime_config(
        follower=_robot("follower"),
        leader=None,
        cameras=[_camera()],
        robot_factory=_robot_factory(),
    )

    shared_camera = document["init_args"]["cameras"]["overhead camera"]["init_args"]
    assert shared_camera["validate_on_connect"] is True
    assert shared_camera["overwrite_settings"] is False


def test_policy_source_fragment_is_independent_of_the_export_dir() -> None:
    export = policy_source_fragment(
        export_dir="./exports/torch",
        backend="torch",
        device="cpu",
        task="pick up the cube",
    )
    other = policy_source_fragment(export_dir="/models/abc/exports/torch", backend="torch", device="cpu")

    assert export["class_path"] == "physicalai.runtime.PolicySource"
    assert export["init_args"]["execution"] == other["init_args"]["execution"]
    assert export["init_args"]["action_queue"] == other["init_args"]["action_queue"]
    assert export["init_args"]["execution"]["class_path"] == "physicalai.runtime.SyncExecution"
    assert export["init_args"]["execution"]["init_args"]["request_threshold"] == ExecutionConfig().request_threshold
    assert "duration_frames" not in export["init_args"]["action_queue"]["init_args"]["smoother"]["init_args"]
    assert "policy_name" not in export["init_args"]["model"]["init_args"]
    assert export["init_args"]["model"]["init_args"]["export_dir"] == "./exports/torch"
    assert export["init_args"]["task"] == "pick up the cube"
    assert "task" not in other["init_args"]


def test_policy_source_fragment_runs_the_session_s_execution() -> None:
    export = policy_source_fragment(
        export_dir="./exports/torch",
        backend="torch",
        device="cpu",
        execution=ExecutionConfig(mode="async", request_threshold=0.25),
    )
    assert export["init_args"]["execution"] == {
        "class_path": "physicalai.runtime.AsyncExecution",
        "init_args": {"request_threshold": 0.25},
    }


def test_empty_task_is_omitted_from_the_fragment() -> None:
    fragment = policy_source_fragment(export_dir="./exports/torch", backend="torch", device="cpu", task="")
    assert "task" not in fragment["init_args"]


async def test_inference_export_document_uses_the_policy_fragment(mocker: Any) -> None:
    _stub_device_paths(mocker)
    fragment = policy_source_fragment(export_dir="./exports/torch", backend="torch", device="cpu", task="pick")
    document = await build_runtime_config(
        follower=_robot("follower"),
        leader=None,
        cameras=[_camera()],
        robot_factory=_robot_factory(),
        allow_stored_port=True,
        action_source=fragment,
    )

    validate_config(document)
    source = document["init_args"]["action_source"]
    assert source["init_args"]["execution"] == fragment["init_args"]["execution"]
    assert source["init_args"]["action_queue"] == fragment["init_args"]["action_queue"]
    assert source["init_args"]["model"]["init_args"]["export_dir"] == "./exports/torch"
    assert "leader" not in source["init_args"]


def test_runtime_export_readme_lists_unresolved_paths() -> None:
    document = {
        "init_args": {"robot": {"init_args": {"name": "rt-follower"}}},
    }
    text = runtime_export_readme(document, unresolved=["/dev/ttyACM0"])
    assert "physicalai run --config runtime.yaml" in text
    assert "/dev/ttyACM0" in text
    assert "rt-follower" in text


async def test_inference_export_document_validates_with_a_policy_source(mocker: Any) -> None:
    _stub_device_paths(mocker)
    fragment = policy_source_fragment(export_dir="./exports/torch", backend="torch", device="cpu")
    document = await build_runtime_config(
        follower=_robot("follower"),
        leader=None,
        cameras=[],
        robot_factory=_robot_factory(),
        allow_stored_port=True,
        action_source=fragment,
    )
    validate_config(document)
    assert document["init_args"]["action_source"]["class_path"] == "physicalai.runtime.PolicySource"


def _manifest(export_dir: Path, *, tail: list[int] | None) -> Path:
    features = [{"init_args": {"ftype": "STATE", "shape": [7], "name": "state"}}]
    if tail is not None:  # as a pi05 export made with rtc_enabled lists them
        features.append({"init_args": {"ftype": "COMMON", "shape": tail, "name": "prev_chunk_left_over"}})
        features += [
            {"init_args": {"ftype": "COMMON", "shape": [], "name": name}}
            for name in ("inference_delay", "max_guidance_weight", "execution_horizon")
        ]
    export_dir.mkdir(parents=True)
    (export_dir / "manifest.json").write_text(json.dumps({"model": {"input_features": features}}))
    return export_dir


def test_rtc_chunk_size_reads_an_rtc_export_from_its_manifest(tmp_path: Path) -> None:
    assert rtc_chunk_size(_manifest(tmp_path / "rtc", tail=[50, 7])) == 50
    assert rtc_chunk_size(_manifest(tmp_path / "plain", tail=None)) is None
    assert rtc_chunk_size(tmp_path / "no_manifest") is None
    with pytest.raises(ValueError, match="not \\(chunk_size, action_dim\\)"):
        rtc_chunk_size(_manifest(tmp_path / "bad", tail=[-1, 7]))


@pytest.mark.parametrize(("chunk", "horizon"), [(50, 25), (10, 5)])
def test_an_rtc_export_s_recipe_runs_rtc_as_a_session_s_rtc_run_does(chunk: int, horizon: int) -> None:
    fragment = policy_source_fragment(
        export_dir="./exports/openvino", backend="openvino", device="CPU", rtc_chunk=chunk
    )

    assert fragment["init_args"]["execution"] == {
        "class_path": "physicalai.runtime.RTCExecution",
        "init_args": {"chunk_size": chunk, "execution_horizon": horizon, "fps": 30.0, "max_guidance_weight": 5.0},
    }
    assert fragment["init_args"]["action_queue"] == {"class_path": "physicalai.runtime.RTCActionQueue", "init_args": {}}


def test_an_rtc_export_s_recipe_takes_the_session_s_rtc_settings() -> None:
    execution = ExecutionConfig(mode="rtc", execution_horizon=8, max_guidance_weight=3.0, initial_latency_s=0.2)
    fragment = policy_source_fragment(
        export_dir="./exports/openvino", backend="openvino", device="CPU", execution=execution, rtc_chunk=50, fps=20
    )

    assert fragment["init_args"]["execution"]["init_args"] == {
        "chunk_size": 50,
        "execution_horizon": 8,
        "fps": 20.0,
        "max_guidance_weight": 3.0,
        "initial_latency_s": 0.2,
    }


@pytest.mark.parametrize(
    ("mode", "rtc_chunk", "reason"),
    [
        ("sync", 50, "so SyncExecution cannot run it"),
        ("async", 50, "so AsyncExecution cannot run it"),
        ("rtc", None, "exported without real-time chunking"),
    ],
)
def test_a_recipe_in_a_mode_the_export_cannot_run_is_refused(mode: str, rtc_chunk: int | None, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        policy_source_fragment(
            export_dir="./exports/openvino",
            backend="openvino",
            device="CPU",
            execution=ExecutionConfig(mode=mode),  # type: ignore[arg-type]
            rtc_chunk=rtc_chunk,
        )


async def test_an_rtc_export_s_recipe_validates_and_instantiates_its_execution(mocker: Any) -> None:
    from physicalai.runtime import RTCActionQueue, RTCExecution

    _stub_device_paths(mocker)
    fragment = policy_source_fragment(export_dir="./exports/openvino", backend="openvino", device="CPU", rtc_chunk=50)
    document = await build_runtime_config(
        follower=_robot("follower"),
        leader=None,
        cameras=[],
        robot_factory=_robot_factory(),
        allow_stored_port=True,
        action_source=fragment,
    )

    validate_config(document)
    source = document["init_args"]["action_source"]["init_args"]
    execution = Config.from_dict(source["execution"]).instantiate()
    assert isinstance(execution, RTCExecution)
    assert (execution.chunk_size, execution.queue_threshold) == (50, 25)  # horizon 25, no measured delay yet
    assert isinstance(Config.from_dict(source["action_queue"]).instantiate(), RTCActionQueue)
