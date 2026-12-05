import asyncio
import errno
import threading
from contextlib import nullcontext
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from physicalai_so101_plugin import SO101JointCalibration
from serial.serialutil import SerialException

from robots.so101_setup import SO101_MOTOR_IDS, SO101SetupSession
from schemas import SerialPortInfo
from workers.robots.so101_setup_worker import SO101SetupWorker, _bus_thread_call


@pytest.fixture
def worker() -> SO101SetupWorker:
    transport = MagicMock()
    transport.send_json = AsyncMock()
    manager = MagicMock()
    instance = SO101SetupWorker(
        transport=transport,
        robot_type="SO101_Follower",
        serial_port=SerialPortInfo(connection_string="/dev/mock-so101", serial_number=None),
        robot_manager=manager,
    )
    bus = MagicMock(spec=SO101SetupSession)
    bus.motors = SO101_MOTOR_IDS.copy()
    bus.calibration = {}
    instance.bus = bus
    return instance


@pytest.mark.parametrize("error", [PermissionError("denied"), SerialException(errno.EACCES, "denied")])
def test_classifies_direct_and_wrapped_serial_permissions(error: Exception) -> None:
    assert SO101SetupWorker._classify_error(error) == "permission_denied"
    wrapped = ConnectionError("connect failed")
    wrapped.__cause__ = error
    assert SO101SetupWorker._classify_error(wrapped) == "permission_denied"


async def test_factory_default_ids_do_not_block_setup_diagnostics(worker: SO101SetupWorker) -> None:
    worker.bus.ping.return_value = None
    worker.bus.read_voltage.side_effect = ConnectionError("No motor responds at expected ID")
    await worker._run_voltage_check()
    await worker._run_motor_probe()
    assert worker.voltage_result["avg_voltage"] is None
    assert worker.voltage_result["voltage_ok"] is True
    assert worker.probe_result["found_count"] == 0
    assert worker.probe_result["all_motors_ok"] is False
    worker.bus.read_calibration.assert_not_called()


@pytest.mark.parametrize("robot_type,role", [("SO101_Follower", "follower"), ("SO101_Leader", "leader")])
async def test_connection_uses_non_moving_setup_session(worker, monkeypatch, robot_type, role) -> None:
    worker.robot_type = robot_type
    factory = MagicMock(return_value=worker.bus)
    monkeypatch.setattr("workers.robots.so101_setup_worker.SO101SetupSession", factory)
    monkeypatch.setattr("workers.robots.so101_setup_worker.find_so101_port", AsyncMock(return_value="/dev/mock-so101"))
    monkeypatch.setattr("workers.robots.so101_setup_worker.claim_devices", lambda *_: nullcontext())
    await worker._connect_bus()
    factory.assert_called_once_with(port="/dev/mock-so101", role=role)
    worker.bus.connect.assert_called_once_with()
    worker.bus.disable_torque.assert_not_called()
    worker.bus.configure_motors.assert_not_called()


async def test_connection_reports_raw_serial_permissions_to_wizard(worker, monkeypatch) -> None:
    worker.bus.connect.side_effect = SerialException(errno.EACCES, "denied")
    monkeypatch.setattr("workers.robots.so101_setup_worker.SO101SetupSession", lambda **_: worker.bus)
    monkeypatch.setattr("workers.robots.so101_setup_worker.find_so101_port", AsyncMock(return_value="/dev/mock-so101"))
    monkeypatch.setattr("workers.robots.so101_setup_worker.claim_devices", lambda *_: nullcontext())
    with pytest.raises(PermissionError) as raised:
        await worker._connect_bus()
    assert worker._classify_error(raised.value) == "permission_denied"
    assert worker.port == "/dev/mock-so101"


async def test_probe_preserves_motor_ids_and_model_validation(worker: SO101SetupWorker) -> None:
    worker.bus.ping.side_effect = [777, 777, None, 123, 777, 777]
    await worker._run_motor_probe()
    assert worker.probe_result["found_count"] == 4
    assert [motor["motor_id"] for motor in worker.probe_result["motors"]] == list(range(1, 7))
    assert worker.probe_result["motors"][3]["model_correct"] is False


async def test_recording_writes_plugin_calibration_and_preserves_event_shape(worker: SO101SetupWorker) -> None:
    worker.homing_offsets = dict.fromkeys(SO101_MOTOR_IDS, -100)
    worker._range_mins = dict.fromkeys(SO101_MOTOR_IDS, 100)
    worker._range_maxes = dict.fromkeys(SO101_MOTOR_IDS, 3000)

    def save(calibration):
        worker.bus.calibration = calibration

    worker.bus.write_calibration.side_effect = save
    await worker._handle_stop_recording()
    calibration = worker.bus.write_calibration.call_args.args[0]
    assert all(isinstance(cal, SO101JointCalibration) for cal in calibration.values())
    assert calibration["gripper"].id == 6
    worker.bus.configure_motors.assert_called_once()
    events = [entry.args[0] for entry in worker.transport.send_json.call_args_list]
    result = next(event for event in events if event["event"] == "calibration_result")
    assert result["calibration"]["gripper"] == {
        "id": 6,
        "drive_mode": 0,
        "homing_offset": -100,
        "range_min": 100,
        "range_max": 3000,
    }


async def test_unmoved_joints_are_rejected_before_calibration_writes(worker: SO101SetupWorker) -> None:
    worker.homing_offsets = dict.fromkeys(SO101_MOTOR_IDS, 0)
    worker._range_mins = dict.fromkeys(SO101_MOTOR_IDS, 100)
    worker._range_maxes = dict.fromkeys(SO101_MOTOR_IDS, 100)
    await worker._handle_stop_recording()
    worker.bus.write_calibration.assert_not_called()
    worker.bus.configure_motors.assert_not_called()
    assert worker.transport.send_json.call_args.args[0]["error_code"] == "command_error"


async def test_verification_without_recalibrating_loads_plugin_calibration(worker: SO101SetupWorker) -> None:
    calibration = {name: SO101JointCalibration(motor_id, 0, 0, 100, 3000) for name, motor_id in SO101_MOTOR_IDS.items()}
    worker.bus.read_calibration.return_value = calibration
    await worker._enter_verification()
    assert worker.bus.calibration == calibration
    worker.bus.write_calibration.assert_not_called()
    result = worker.transport.send_json.call_args.args[0]
    assert result["event"] == "calibration_result"
    assert result["calibration"]["gripper"]["id"] == 6


async def test_normalized_streaming_uses_plugin_compatible_session(worker: SO101SetupWorker) -> None:
    worker.bus.read_positions.return_value = dict.fromkeys(SO101_MOTOR_IDS, 12.5)
    await worker._broadcast_normalized_positions()
    worker.bus.read_positions.assert_called_once_with(normalized=True)
    assert worker.transport.send_json.call_args.args[0] == {
        "event": "state_was_updated",
        "state": {f"{name}.pos": 12.5 for name in SO101_MOTOR_IDS},
    }


async def test_cancelled_bus_call_finishes_before_releasing_lock() -> None:
    started = threading.Event()
    finish = threading.Event()
    lock = asyncio.Lock()

    def io() -> None:
        started.set()
        assert finish.wait(timeout=5)

    async def run() -> None:
        async with lock:
            await _bus_thread_call(io)

    task = asyncio.create_task(run())
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert lock.locked()
        assert not task.done()
    finally:
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not lock.locked()


async def test_cancelled_cleanup_finishes_before_releasing_device_claim(worker: SO101SetupWorker) -> None:
    started = threading.Event()
    finish = threading.Event()
    worker._device_claim = MagicMock()

    def disconnect() -> None:
        started.set()
        assert finish.wait(timeout=5)

    worker.bus.disconnect.side_effect = disconnect
    task = asyncio.create_task(worker._cleanup())
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        worker._device_claim.close.assert_not_called()
        assert not task.done()
    finally:
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    worker._device_claim.close.assert_called_once()
    assert worker.bus is None


@pytest.mark.parametrize("disconnect_fails", [False, True])
async def test_cleanup_disconnects_with_public_bus_api(disconnect_fails: bool) -> None:
    worker = SO101SetupWorker.__new__(SO101SetupWorker)
    bus = MagicMock(spec=["disconnect"])
    if disconnect_fails:
        bus.disconnect.side_effect = [ConnectionError("Torque disable failed"), None]
    worker.bus = bus
    worker._bus_lock = asyncio.Lock()
    worker._device_claim = MagicMock()

    await worker._cleanup()

    expected_calls = [call(), call(disable_torque=False)] if disconnect_fails else [call()]
    assert bus.disconnect.call_args_list == expected_calls
    assert worker.bus is None
    worker._device_claim.close.assert_called_once()


async def test_cleanup_releases_device_claim_when_both_disconnect_attempts_fail() -> None:
    worker = SO101SetupWorker.__new__(SO101SetupWorker)
    bus = MagicMock(spec=["disconnect"])
    bus.disconnect.side_effect = ConnectionError("Port unavailable")
    worker.bus = bus
    worker._bus_lock = asyncio.Lock()
    worker._device_claim = MagicMock()

    await worker._cleanup()

    assert bus.disconnect.call_args_list == [call(), call(disable_torque=False)]
    assert worker.bus is None
    worker._device_claim.close.assert_called_once()
