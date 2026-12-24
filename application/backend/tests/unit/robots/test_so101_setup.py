import errno
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from physicalai_so101_plugin import SO101, SO101Calibration, SO101JointCalibration
from physicalai_so101_plugin.constants import STS3215Addr
from serial.serialutil import SerialException

from robots.so101_setup import SO101_MOTOR_IDS, STS3215_MODEL_NUMBER, SetupRegister, SO101SetupSession


@pytest.fixture
def sdk(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    port = MagicMock()
    port.is_open = False
    port.baudrate = 1_000_000
    port.openPort.return_value = True

    def set_baudrate(baudrate: int) -> bool:
        port.baudrate = baudrate
        return True

    port.setBaudRate.side_effect = set_baudrate
    packet = MagicMock()
    registers: dict[tuple[int, int], int] = {}
    positions = dict.fromkeys(SO101_MOTOR_IDS.values(), 2047)
    devices = {(1_000_000, motor_id): STS3215_MODEL_NUMBER for motor_id in SO101_MOTOR_IDS.values()}

    def ping(_port, motor_id):
        model = devices.get((port.baudrate, motor_id))
        return (model, 0, 0) if model is not None else (0, -6, 0)

    def read(_port, motor_id, address):
        return registers.get((motor_id, address), 0), 0, 0

    def write(_port, motor_id, address, value):
        registers[motor_id, address] = value
        return 0, 0

    def write_tx_only(_port, motor_id, address, value):
        model = devices.pop((port.baudrate, motor_id))
        if address == SetupRegister.ID:
            devices[port.baudrate, value] = model
        else:
            devices[1_000_000, motor_id] = model
        return 0

    packet.ping.side_effect = ping
    packet.read1ByteTxRx.side_effect = read
    packet.read2ByteTxRx.side_effect = read
    packet.write1ByteTxRx.side_effect = write
    packet.write2ByteTxRx.side_effect = write
    packet.write1ByteTxOnly.side_effect = write_tx_only
    group = MagicMock()
    group.addParam.return_value = True
    group.txRxPacket.return_value = 0
    group.isAvailable.return_value = True

    def position(motor_id, _address, _width):
        raw_offset = registers.get((motor_id, SetupRegister.HOMING_OFFSET), 0)
        offset = -(raw_offset & 2047) if raw_offset & 2048 else raw_offset
        value = positions[motor_id] - offset
        return abs(value) | (32768 if value < 0 else 0)

    group.getData.side_effect = position
    monkeypatch.setattr("robots.so101_setup.PortHandler", lambda _: port)
    monkeypatch.setattr("robots.so101_setup.PacketHandler", lambda _: packet)
    monkeypatch.setattr("robots.so101_setup.GroupSyncRead", lambda *_: group)
    monkeypatch.setattr("robots.so101_setup.time.sleep", lambda _: None)
    return SimpleNamespace(
        port=port, packet=packet, registers=registers, positions=positions, devices=devices, group=group
    )


def session(sdk: SimpleNamespace, role: str = "follower") -> SO101SetupSession:
    bus = SO101SetupSession("/dev/mock-so101", role=role)
    bus.connect()
    return bus


def calibration() -> dict[str, SO101JointCalibration]:
    return {
        name: SO101JointCalibration(id=motor_id, drive_mode=0, homing_offset=-100, range_min=100, range_max=3000)
        for name, motor_id in SO101_MOTOR_IDS.items()
    }


def test_opening_does_not_ping_configure_or_enable_torque(sdk: SimpleNamespace) -> None:
    bus = session(sdk)
    bus.connect()
    sdk.port.openPort.assert_called_once()
    sdk.packet.ping.assert_not_called()
    sdk.packet.write1ByteTxRx.assert_not_called()
    sdk.packet.write2ByteTxRx.assert_not_called()


def test_opening_preserves_raw_serial_permission_errors(sdk: SimpleNamespace) -> None:
    error = SerialException(errno.EACCES, "Permission denied")
    sdk.port.openPort.side_effect = error
    with pytest.raises(SerialException) as raised:
        SO101SetupSession("/dev/mock-so101", role="leader").connect()
    assert raised.value is error


def test_failed_baudrate_setup_closes_open_port(sdk: SimpleNamespace) -> None:
    sdk.port.is_open = True
    sdk.port.setBaudRate.return_value = False
    sdk.port.setBaudRate.side_effect = None
    with pytest.raises(ConnectionError, match="baud rate"):
        session(sdk)
    sdk.port.closePort.assert_called_once()


def test_disconnect_attempts_all_motors_and_closes_after_torque_failure(sdk: SimpleNamespace) -> None:
    bus = session(sdk)
    sdk.packet.write1ByteTxRx.side_effect = [(0, 0), (-6, 0), (0, 0), (0, 0), (0, 0), (0, 0)]
    with pytest.raises(ConnectionError):
        bus.disconnect()
    assert sdk.packet.write1ByteTxRx.call_count == 6
    sdk.port.closePort.assert_called_once()
    bus.disconnect()
    sdk.port.closePort.assert_called_once()


def test_disconnect_without_torque_does_not_write(sdk: SimpleNamespace) -> None:
    session(sdk).disconnect(disable_torque=False)
    sdk.packet.write1ByteTxRx.assert_not_called()
    sdk.port.closePort.assert_called_once()


def test_probe_tolerates_missing_ids_but_propagates_transport_and_servo_faults(sdk: SimpleNamespace) -> None:
    bus = session(sdk)
    sdk.packet.ping.side_effect = [(0, -6, 0), (0, -7, 0), (0, -1, 0), (777, 0, 32)]
    assert bus.ping(1) is None
    assert bus.ping(1) is None
    with pytest.raises(ConnectionError):
        bus.ping(1)
    with pytest.raises(RuntimeError, match="servo fault"):
        bus.ping(1)


@pytest.mark.parametrize("initial_baudrate", [1_000_000, 500_000, 19_200])
def test_assigns_isolated_motor_id_and_baudrate(sdk: SimpleNamespace, initial_baudrate: int) -> None:
    sdk.devices.clear()
    sdk.devices[initial_baudrate, 1] = 777
    bus = session(sdk)
    bus.setup_motor("gripper")
    assert sdk.devices == {(1_000_000, 6): 777}
    assert sdk.port.baudrate == 1_000_000
    assert sdk.registers[6, SetupRegister.LOCK] == 1
    assert sdk.registers[1, STS3215Addr.TORQUE_ENABLE] == 0


def test_refuses_multiple_motors_before_writing_ids(sdk: SimpleNamespace) -> None:
    with pytest.raises(ValueError, match="only the motor"):
        session(sdk).setup_motor("gripper")
    sdk.packet.write1ByteTxOnly.assert_not_called()
    assert sdk.port.baudrate == 1_000_000


def test_refuses_wrong_model_before_writing_ids(sdk: SimpleNamespace) -> None:
    sdk.devices.clear()
    sdk.devices[1_000_000, 1] = 123
    with pytest.raises(ValueError, match="model 123"):
        session(sdk).setup_motor("gripper")
    sdk.packet.write1ByteTxOnly.assert_not_called()


def test_failed_id_assignment_does_not_report_success(sdk: SimpleNamespace) -> None:
    sdk.devices.clear()
    sdk.devices[1_000_000, 1] = 777
    sdk.packet.write1ByteTxOnly.side_effect = lambda *_: 0
    with pytest.raises(ConnectionError, match="after assigning ID"):
        session(sdk).setup_motor("gripper")
    assert sdk.port.baudrate == 1_000_000


def test_voltage_uses_one_byte_register(sdk: SimpleNamespace) -> None:
    sdk.registers[6, SetupRegister.VOLTAGE] = 120
    assert session(sdk).read_voltage("gripper") == 120
    sdk.packet.read1ByteTxRx.assert_called_once_with(sdk.port, 6, 62)


@pytest.mark.parametrize("position,offset", [(0, -2047), (2047, 0), (2048, 1), (4095, 2047)])
def test_homing_sign_and_midpoint_match_feetech(sdk: SimpleNamespace, position: int, offset: int) -> None:
    sdk.positions.update(dict.fromkeys(SO101_MOTOR_IDS.values(), position))
    bus = session(sdk)
    offsets = bus.set_half_turn_homings()
    assert set(offsets.values()) == {offset}
    assert bus.calibration == {}
    assert sdk.registers[6, SetupRegister.HOMING_OFFSET] == abs(offset) | (2048 if offset < 0 else 0)
    assert sdk.registers[6, SetupRegister.LOCK] == 1
    assert bus.read_positions()["gripper"] == position - offset


def test_homing_rejects_an_offset_that_is_stored_but_not_applied(sdk: SimpleNamespace) -> None:
    sdk.group.getData.side_effect = lambda *_: 1600
    bus = session(sdk)
    with pytest.raises(RuntimeError, match=r"Homing did not center.*wrist_roll"):
        bus.set_half_turn_homings()
    # EEPROM alone appears correct, but the encoder did not move into the homed frame.
    assert sdk.registers[5, SetupRegister.HOMING_OFFSET] == 2048 + 447
    assert sdk.registers[5, SetupRegister.LOCK] == 1
    assert bus.calibration == {}


@pytest.mark.parametrize("position", [-1, 4096])
def test_homing_rejects_positions_outside_a_single_encoder_turn(sdk: SimpleNamespace, position: int) -> None:
    sdk.positions[5] = position
    with pytest.raises(ValueError, match=r"Invalid encoder positions.*wrist_roll"):
        session(sdk).set_half_turn_homings()


def test_homing_allows_positions_to_settle_before_verifying(sdk: SimpleNamespace, monkeypatch) -> None:
    bus = session(sdk)
    monkeypatch.setattr(
        bus,
        "read_positions",
        MagicMock(
            side_effect=[
                dict.fromkeys(SO101_MOTOR_IDS, 1600),
                dict.fromkeys(SO101_MOTOR_IDS, 2020),
                dict.fromkeys(SO101_MOTOR_IDS, 2047),
            ]
        ),
    )
    assert set(bus.set_half_turn_homings().values()) == {-447}


def test_homing_rejects_an_incomplete_initial_encoder_frame(sdk: SimpleNamespace, monkeypatch) -> None:
    bus = session(sdk)
    monkeypatch.setattr(bus, "read_positions", lambda: {"wrist_roll": 2047})
    with pytest.raises(ConnectionError, match="Incomplete encoder positions"):
        bus.set_half_turn_homings()


def test_homing_does_not_verify_success_from_an_incomplete_final_frame(sdk: SimpleNamespace, monkeypatch) -> None:
    bus = session(sdk)
    monkeypatch.setattr(
        bus,
        "read_positions",
        MagicMock(
            side_effect=[
                dict.fromkeys(SO101_MOTOR_IDS, 1600),
                {"wrist_roll": 2047},
                {"wrist_roll": 2047},
                {"wrist_roll": 2047},
            ]
        ),
    )
    with pytest.raises(RuntimeError, match=r"Homing did not center.*shoulder_pan"):
        bus.set_half_turn_homings()


def test_homing_offset_verification_does_not_repair_changed_eeprom(sdk: SimpleNamespace) -> None:
    bus = session(sdk)
    sdk.registers.update({(motor_id, SetupRegister.HOMING_OFFSET): 2148 for motor_id in SO101_MOTOR_IDS.values()})
    sdk.registers[5, SetupRegister.HOMING_OFFSET] = 0
    with pytest.raises(RuntimeError, match=r"wrist_roll.*HOMING_OFFSET"):
        bus.verify_homing_offsets(dict.fromkeys(SO101_MOTOR_IDS, -100))
    sdk.packet.write1ByteTxRx.assert_not_called()
    sdk.packet.write2ByteTxRx.assert_not_called()


def test_verified_write_retries_reads_without_repeating_eeprom_writes(sdk: SimpleNamespace) -> None:
    bus = session(sdk)
    sdk.packet.read2ByteTxRx.side_effect = [(0, -6, 0), (0, 0, 0), (321, 0, 0)]
    bus._write_verified(5, SetupRegister.HOMING_OFFSET, 321)
    sdk.packet.write2ByteTxRx.assert_called_once_with(sdk.port, 5, 31, 321)
    assert sdk.packet.read2ByteTxRx.call_count == 3


def test_calibration_round_trip_uses_plugin_types_and_sign_magnitude(sdk: SimpleNamespace) -> None:
    bus = session(sdk)
    expected = calibration()
    bus.write_calibration(expected)
    assert bus.read_calibration() == expected
    assert bus.calibration == expected
    assert sdk.registers[6, SetupRegister.HOMING_OFFSET] == 2148
    assert sdk.registers[6, SetupRegister.LOCK] == 1


def test_final_calibration_readback_catches_an_earlier_joint_losing_its_offset(sdk: SimpleNamespace) -> None:
    original_write = sdk.packet.write1ByteTxRx.side_effect

    def write(port, motor_id, address, value):
        result = original_write(port, motor_id, address, value)
        if motor_id == 6 and address == SetupRegister.LOCK and value == 1:
            sdk.registers[5, SetupRegister.HOMING_OFFSET] = 0
        return result

    sdk.packet.write1ByteTxRx.side_effect = write
    bus = session(sdk)
    with pytest.raises(RuntimeError, match=r"wrist_roll.*HOMING_OFFSET"):
        bus.write_calibration(calibration())
    assert bus.calibration == {}
    assert sdk.registers[5, SetupRegister.LOCK] == 1


def test_calibration_verification_clears_cached_success_on_a_mismatch(sdk: SimpleNamespace) -> None:
    bus = session(sdk)
    bus.write_calibration(calibration())
    sdk.registers[5, SetupRegister.MAX_POSITION] = 1000
    with pytest.raises(RuntimeError, match=r"wrist_roll.*MAX_POSITION"):
        bus.verify_calibration(calibration())
    assert bus.calibration == {}


def test_invalid_calibration_is_rejected_before_any_write(sdk: SimpleNamespace) -> None:
    invalid = calibration()
    invalid["gripper"] = SO101JointCalibration(6, 0, 3000, 100, 3000)
    with pytest.raises(ValueError, match="Homing offset"):
        session(sdk).write_calibration(invalid)
    sdk.packet.write1ByteTxRx.assert_not_called()
    sdk.packet.write2ByteTxRx.assert_not_called()


def test_unretained_eeprom_write_relocks_and_does_not_cache(sdk: SimpleNamespace) -> None:
    bus = session(sdk)
    sdk.packet.write2ByteTxRx.side_effect = lambda *_: (0, 0)
    with pytest.raises(RuntimeError, match="did not retain"):
        bus.write_calibration(calibration())
    assert bus.calibration == {}
    assert sdk.registers[1, SetupRegister.LOCK] == 1


def test_failed_relock_preserves_original_error(sdk: SimpleNamespace) -> None:
    bus = session(sdk)
    original = ConnectionError("EEPROM write failed")
    sdk.packet.write2ByteTxRx.side_effect = original
    sdk.packet.write1ByteTxRx.side_effect = [(0, 0), (0, 0), (-6, 0)]
    with pytest.raises(ConnectionError) as raised:
        bus.write_calibration(calibration())
    assert raised.value is original


@pytest.mark.parametrize("role", ["leader", "follower"])
def test_configuration_preserves_role_specific_settings_and_never_enables_torque(
    sdk: SimpleNamespace, role: str
) -> None:
    bus = session(sdk, role)
    bus.configure_motors()
    assert sdk.registers[6, STS3215Addr.OPERATING_MODE] == 0
    assert sdk.registers[6, STS3215Addr.MAXIMUM_ACCELERATION] == 254
    assert sdk.registers[6, STS3215Addr.TORQUE_ENABLE] == 0
    if role == "follower":
        assert sdk.registers[6, STS3215Addr.PROTECTION_CURRENT] == 250
        assert sdk.registers[6, STS3215Addr.P_COEFFICIENT] == 16
    else:
        assert (6, STS3215Addr.PROTECTION_CURRENT) not in sdk.registers
        assert (6, STS3215Addr.P_COEFFICIENT) not in sdk.registers


def test_normalized_positions_match_plugin_observations_without_double_homing(
    sdk: SimpleNamespace, monkeypatch
) -> None:
    bus = session(sdk)
    bus.write_calibration(calibration())
    sdk.positions.update({1: 0, 2: 100, 3: 1500, 4: 3000, 5: 4000, 6: 1500})
    raw = bus.read_positions()
    driver = SO101("/dev/mock", calibration=SO101Calibration(joints=bus.calibration))
    monkeypatch.setattr(driver, "_read_joint_positions", lambda: np.array(list(raw.values()), dtype=np.int32))
    expected = driver.get_observation().joint_positions
    np.testing.assert_allclose(list(bus.read_positions(normalized=True).values()), expected, atol=1e-5)


def test_missing_position_data_is_not_silently_used(sdk: SimpleNamespace) -> None:
    sdk.group.isAvailable.return_value = False
    with pytest.raises(ConnectionError, match="Position unavailable"):
        session(sdk).read_positions()


def test_position_reads_retry_transient_corrupt_packets(sdk: SimpleNamespace) -> None:
    sdk.group.txRxPacket.side_effect = [-7, -6, 0]
    assert session(sdk).read_positions()["gripper"] == 2047
    assert sdk.group.txRxPacket.call_count == 3
    assert sdk.port.ser.reset_input_buffer.call_count == 3


def test_setup_registers_match_lerobot_sts3215_definition() -> None:
    # LeRobot is a compatibility oracle only; production setup no longer imports it.
    from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

    bus = SerialMotorsBus("/dev/mock", {"gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100)})
    definition = bus._definition("gripper")
    expected_names = {
        SetupRegister.ID: "id",
        SetupRegister.BAUDRATE: "baudrate",
        SetupRegister.MIN_POSITION: "min_position_limit",
        SetupRegister.MAX_POSITION: "max_position_limit",
        SetupRegister.PHASE: "phase",
        SetupRegister.HOMING_OFFSET: "homing_offset",
        SetupRegister.LOCK: "lock",
        SetupRegister.VOLTAGE: "present_voltage",
    }
    for register, name in expected_names.items():
        info = definition.register(name)
        assert info.addr == register
        assert info.size == SO101SetupSession._width(register)
    for register in STS3215Addr:
        info = definition.register(register.name.lower())
        assert info.addr == register
        assert info.size == SO101SetupSession._width(register)
    assert definition.register("homing_offset").sign_bit == 11
    assert definition.homing_offset_sign == -1
