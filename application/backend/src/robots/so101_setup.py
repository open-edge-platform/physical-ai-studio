"""Setup-only SO101 bus using the plugin's joint/calibration contract and Feetech SDK.

Unlike the normal plugin driver, opening this session neither requires configured
motor IDs nor enables torque. Studio owns the interactive setup flow; the plugin
continues to own normal robot operation. All methods are synchronous and callers
must serialize access to the serial port.
"""

import contextlib
import math
import sys
import time
from collections.abc import Iterator
from enum import IntEnum
from typing import Any, Literal

from loguru import logger
from physicalai_so101_plugin import SO101Calibration, SO101JointCalibration
from physicalai_so101_plugin.constants import (
    PROTOCOL_VERSION,
    SO101_JOINT_ORDER,
    TICKS_PER_REVOLUTION,
    STS3215Addr,
    STS3215Len,
)
from scservo_sdk import GroupSyncRead, PacketHandler, PortHandler

STS3215_MODEL_NUMBER = 777
SO101_MOTOR_IDS = {name: index for index, name in enumerate(SO101_JOINT_ORDER, 1)}


class SetupRegister(IntEnum):
    """STS3215 setup registers not exposed by the plugin's runtime control table.

    Addresses/widths follow the Feetech STS control table (also checked against
    LeRobot's STS3215 definition in tests). Homing offsets use sign-magnitude
    with bit 11, not a signed two's-complement word.
    """

    ID = 5
    BAUDRATE = 6
    MIN_POSITION = 9
    MAX_POSITION = 11
    PHASE = 18
    HOMING_OFFSET = 31
    LOCK = 55
    VOLTAGE = 62


_SETUP_WIDTHS = {
    SetupRegister.ID: 1,
    SetupRegister.BAUDRATE: 1,
    SetupRegister.MIN_POSITION: 2,
    SetupRegister.MAX_POSITION: 2,
    SetupRegister.PHASE: 1,
    SetupRegister.HOMING_OFFSET: 2,
    SetupRegister.LOCK: 1,
    SetupRegister.VOLTAGE: 1,
}
_BAUDRATES = (1_000_000, 500_000, 250_000, 128_000, 115_200, 57_600, 38_400, 19_200)
_HOMING_SIGN = 1 << 11
_HOMING_MAX = _HOMING_SIGN - 1
HOMING_MIDPOINT = (TICKS_PER_REVOLUTION - 1) // 2
# Allow encoder noise, slight hand movement, and the one-tick extreme-offset clamp.
_HOMING_TOLERANCE = 16
_POSITION_SIGN = 1 << 15


class SO101SetupSession:
    """Non-moving connection for diagnostics, motor setup, and manual calibration."""

    def __init__(self, port: str, role: Literal["leader", "follower"]) -> None:
        self.port = port
        self.role = role
        self.motors = SO101_MOTOR_IDS.copy()
        self.calibration: dict[str, SO101JointCalibration] = {}
        self._port_handler: Any = None
        self._packet_handler: Any = PacketHandler(PROTOCOL_VERSION)

    def connect(self) -> None:
        """Open the bus without pinging, writing EEPROM, or enabling torque."""
        if self._port_handler is not None:
            return
        handler = PortHandler(self.port)
        try:
            if not handler.openPort():
                raise ConnectionError(f"Could not open serial port {self.port}")
            if not handler.setBaudRate(_BAUDRATES[0]):
                raise ConnectionError(f"Could not set baud rate on {self.port}")
        except Exception:
            if getattr(handler, "is_open", False):
                with contextlib.suppress(Exception):
                    handler.closePort()
            raise
        self._port_handler = handler

    def _require_port(self) -> Any:
        if self._port_handler is None:
            raise ConnectionError("SO101 setup session is not connected")
        return self._port_handler

    def disconnect(self, disable_torque: bool = True) -> None:
        """Always close the port, even when turning torque off fails."""
        handler = self._port_handler
        if handler is None:
            return
        try:
            if disable_torque:
                self.disable_torque()
        except BaseException:
            self._port_handler = None
            with contextlib.suppress(Exception):
                handler.closePort()
            raise
        else:
            self._port_handler = None
            handler.closePort()

    @staticmethod
    def _width(register: STS3215Addr | SetupRegister) -> int:
        if isinstance(register, SetupRegister):
            return _SETUP_WIDTHS[register]
        return int(STS3215Len[register.name])

    def _check_result(self, result: int, error: int, operation: str, motor_id: int) -> None:
        if result != 0:
            raise ConnectionError(f"{operation} failed for motor ID {motor_id} on {self.port} (comm result {result})")
        if error != 0:
            raise RuntimeError(f"{operation} failed for motor ID {motor_id}: servo fault {error}")

    def _read(self, motor_id: int, register: STS3215Addr | SetupRegister) -> int:
        read = self._packet_handler.read1ByteTxRx if self._width(register) == 1 else self._packet_handler.read2ByteTxRx
        value, result, error = read(self._require_port(), motor_id, int(register))
        self._check_result(result, error, f"Read {register.name}", motor_id)
        return int(value)

    def _write(self, motor_id: int, register: STS3215Addr | SetupRegister, value: int) -> None:
        write = (
            self._packet_handler.write1ByteTxRx if self._width(register) == 1 else self._packet_handler.write2ByteTxRx
        )
        result, error = write(self._require_port(), motor_id, int(register), value)
        self._check_result(result, error, f"Write {register.name}", motor_id)

    def _write_verified(self, motor_id: int, register: STS3215Addr | SetupRegister, value: int) -> None:
        self._write(motor_id, register, value)
        self._verify_register(motor_id, register, value)

    def _verify_register(self, motor_id: int, register: STS3215Addr | SetupRegister, expected: int) -> None:
        # Retry reads, not EEPROM writes: a delayed reply must not cause repeated
        # writes or silently repair an offset after range recording has started.
        for attempt in range(3):
            try:
                actual = self._read(motor_id, register)
            except ConnectionError:
                if attempt == 2:
                    raise
            else:
                if actual == expected:
                    return
                if attempt == 2:
                    name = next((name for name, servo_id in self.motors.items() if servo_id == motor_id), "unknown")
                    raise RuntimeError(
                        f"Motor '{name}' (ID {motor_id}) did not retain {register.name}: "
                        f"expected {expected}, read {actual}. Check the power supply and repeat calibration."
                    )
            time.sleep(0.02)

    @contextlib.contextmanager
    def _eeprom(self, motor_id: int) -> Iterator[None]:
        self._write(motor_id, STS3215Addr.TORQUE_ENABLE, 0)
        try:
            self._write_verified(motor_id, SetupRegister.LOCK, 0)
            yield
        except BaseException:
            # A failed relock must not replace the error that interrupted setup.
            try:
                self._write(motor_id, SetupRegister.LOCK, 1)
            except Exception:
                logger.exception("Failed to relock SO101 motor {} after setup failed", motor_id)
            raise
        else:
            self._write_verified(motor_id, SetupRegister.LOCK, 1)

    def ping(self, motor_id: int) -> int | None:
        """Return a responding motor's model, or None for a timeout/corrupt reply."""
        model, result, error = self._packet_handler.ping(self._require_port(), motor_id)
        # Missing or duplicated factory-default IDs are expected during probing.
        if result in {-6, -7}:
            return None
        self._check_result(result, error, "Ping", motor_id)
        return int(model)

    def read_voltage(self, motor: str) -> int:
        """Read voltage in 0.1 V units."""
        return self._read(self.motors[motor], SetupRegister.VOLTAGE)

    def disable_torque(self) -> None:
        """Turn torque off on all expected motors, attempting every motor on failure."""
        first_error: Exception | None = None
        for motor_id in self.motors.values():
            try:
                self._write(motor_id, STS3215Addr.TORQUE_ENABLE, 0)
            except Exception as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error

    def _set_baudrate(self, baudrate: int) -> None:
        if not self._require_port().setBaudRate(baudrate):
            raise ConnectionError(f"Could not set baud rate {baudrate} on {self.port}")

    def _find_single_motor(self) -> tuple[int, int]:
        for baudrate in _BAUDRATES:
            self._set_baudrate(baudrate)
            found: list[int] = []
            # Only IDs 0..253 are unicast addresses; 254 is broadcast.
            for motor_id in range(254):
                model = self.ping(motor_id)
                if model is None:
                    continue
                if model != STS3215_MODEL_NUMBER:
                    raise ValueError(f"Motor ID {motor_id} has model {model}, expected {STS3215_MODEL_NUMBER}")
                found.append(motor_id)
                if len(found) > 1:
                    raise ValueError("Connect only the motor being configured before assigning its ID")
            if found:
                return baudrate, found[0]
        raise ConnectionError("No motor found. Connect only the intended motor and check its power and cable")

    def setup_motor(self, motor: str) -> None:
        """Assign an isolated motor's ID and baud rate, then verify its new address."""
        target_id = self.motors[motor]
        active_id: int | None = None
        original_id: int | None = None
        try:
            _, active_id = self._find_single_motor()
            original_id = active_id
            self._write(active_id, STS3215Addr.TORQUE_ENABLE, 0)
            self._write(active_id, SetupRegister.LOCK, 0)
            # An ID/baud change can prevent receiving the status packet at the old
            # address. Use transmit-only writes and verify at the new address.
            result = self._packet_handler.write1ByteTxOnly(
                self._require_port(), active_id, int(SetupRegister.ID), target_id
            )
            self._check_result(result, 0, "Assign ID", active_id)
            active_id = target_id
            time.sleep(0.02)
            if self.ping(target_id) != STS3215_MODEL_NUMBER:
                raise ConnectionError(f"Motor '{motor}' did not respond after assigning ID {target_id}")
            result = self._packet_handler.write1ByteTxOnly(
                self._require_port(), target_id, int(SetupRegister.BAUDRATE), 0
            )
            self._check_result(result, 0, "Assign baud rate", target_id)
            time.sleep(0.02)
            self._set_baudrate(_BAUDRATES[0])
            if self.ping(target_id) != STS3215_MODEL_NUMBER:
                raise ConnectionError(f"Motor '{motor}' did not respond at its configured baud rate")
            self._write_verified(target_id, SetupRegister.LOCK, 1)
            active_id = None
        finally:
            if active_id is not None:
                for motor_id in {active_id, original_id}:
                    if motor_id is None:
                        continue
                    with contextlib.suppress(Exception):
                        self._write(motor_id, SetupRegister.LOCK, 1)
            failed = sys.exception() is not None
            try:
                self._set_baudrate(_BAUDRATES[0])
            except Exception:
                if not failed:
                    raise
                logger.exception("Failed to restore SO101 setup baud rate after motor setup failed")

    def read_positions(self, *, normalized: bool = False) -> dict[str, int | float]:
        """Read already-homed positions; normalization must not apply offsets again."""
        for _ in range(2):
            try:
                return self._read_positions_once(normalized=normalized)
            except ConnectionError:
                time.sleep(0.005)
        return self._read_positions_once(normalized=normalized)

    def _read_positions_once(self, *, normalized: bool) -> dict[str, int | float]:
        port = self._require_port()
        port.ser.reset_input_buffer()
        group = GroupSyncRead(port, self._packet_handler, int(STS3215Addr.PRESENT_POSITION), 2)
        for motor_id in self.motors.values():
            if not group.addParam(motor_id):
                raise ConnectionError(f"Could not add motor ID {motor_id} to position read")
        result = group.txRxPacket()
        self._check_result(result, 0, "Read positions", 254)
        positions: dict[str, int | float] = {}
        for name, motor_id in self.motors.items():
            if not group.isAvailable(motor_id, int(STS3215Addr.PRESENT_POSITION), 2):
                raise ConnectionError(f"Position unavailable for motor '{name}' (ID {motor_id})")
            raw = int(group.getData(motor_id, int(STS3215Addr.PRESENT_POSITION), 2))
            position = -(raw & ~_POSITION_SIGN) if raw & _POSITION_SIGN else raw
            if normalized:
                cal = self.calibration[name]
                if cal.range_max <= cal.range_min:
                    raise ValueError(f"Motor '{name}' has an invalid calibration range")
                clamped = min(max(position, cal.range_min), cal.range_max)
                fraction = (clamped - cal.range_min) / (cal.range_max - cal.range_min)
                positions[name] = fraction * 100 if name == "gripper" else fraction * 200 - 100
            else:
                positions[name] = position
        return positions

    def read_calibration(self) -> dict[str, SO101JointCalibration]:
        """Read EEPROM calibration in the plugin's JSON-compatible data types."""
        calibration = {}
        for name, motor_id in self.motors.items():
            raw_offset = self._read(motor_id, SetupRegister.HOMING_OFFSET)
            offset = -(raw_offset & ~_HOMING_SIGN) if raw_offset & _HOMING_SIGN else raw_offset
            calibration[name] = SO101JointCalibration(
                id=motor_id,
                drive_mode=0,
                homing_offset=offset,
                range_min=self._read(motor_id, SetupRegister.MIN_POSITION),
                range_max=self._read(motor_id, SetupRegister.MAX_POSITION),
            )
        return calibration

    def set_half_turn_homings(self) -> dict[str, int]:
        """Reset old limits/offsets and home the manually centered motors with torque off."""
        self.calibration = {}
        self.disable_torque()
        for motor_id in self.motors.values():
            with self._eeprom(motor_id):
                self._write_verified(motor_id, STS3215Addr.OPERATING_MODE, 0)
                self._write_verified(motor_id, SetupRegister.HOMING_OFFSET, 0)
                self._write_verified(motor_id, SetupRegister.MIN_POSITION, 0)
                self._write_verified(motor_id, SetupRegister.MAX_POSITION, TICKS_PER_REVOLUTION - 1)
                # Clear multi-turn phase bit so calibration stays in a single turn.
                phase = self._read(motor_id, SetupRegister.PHASE)
                self._write_verified(motor_id, SetupRegister.PHASE, phase & ~0x10)
        positions = self.read_positions()
        if positions.keys() != self.motors.keys():
            raise ConnectionError("Incomplete encoder positions. Check the connection and repeat homing.")
        invalid = [name for name, position in positions.items() if not 0 <= position < TICKS_PER_REVOLUTION]
        if invalid:
            raise ValueError(f"Invalid encoder positions for {invalid}. Recenter the joints and repeat homing.")
        # Feetech reports actual_position - homing_offset. The midpoint is 2047,
        # and the extreme 4095 position needs clamping to the signed 11-bit range.
        offsets = {
            name: min(max(int(position) - HOMING_MIDPOINT, -_HOMING_MAX), _HOMING_MAX)
            for name, position in positions.items()
        }
        for name, motor_id in self.motors.items():
            with self._eeprom(motor_id):
                self._write_verified(motor_id, SetupRegister.HOMING_OFFSET, self._encode_offset(offsets[name]))
        self.verify_homing_offsets(offsets)
        self._verify_homed_positions()
        self.calibration = {}
        return offsets

    def verify_homing_offsets(self, offsets: dict[str, int]) -> None:
        """Check that every recorded offset still matches EEPROM without rewriting it."""
        if offsets.keys() != self.motors.keys():
            raise ValueError("Homing offsets are incomplete. Repeat homing for all joints.")
        encoded = {name: self._encode_offset(offset) for name, offset in offsets.items()}
        for name, motor_id in self.motors.items():
            self._verify_register(motor_id, SetupRegister.HOMING_OFFSET, encoded[name])

    def _verify_homed_positions(self) -> None:
        for attempt in range(3):
            positions = self.read_positions()
            incorrect = {
                name: positions.get(name)
                for name in self.motors
                if name not in positions
                or not math.isfinite(positions[name])
                or abs(positions[name] - HOMING_MIDPOINT) > _HOMING_TOLERANCE
            }
            if not incorrect:
                return
            if attempt == 2:
                raise RuntimeError(
                    f"Homing did not center the encoder positions for {incorrect}; "
                    f"expected {HOMING_MIDPOINT} +/- {_HOMING_TOLERANCE} ticks. "
                    "Keep the joints still, check the power supply, and repeat homing."
                )
            time.sleep(0.02)

    @staticmethod
    def _encode_offset(offset: int) -> int:
        if not -_HOMING_MAX <= offset <= _HOMING_MAX:
            raise ValueError(f"Homing offset {offset} is outside the STS3215 range")
        return abs(offset) | (_HOMING_SIGN if offset < 0 else 0)

    def write_calibration(self, calibration: dict[str, SO101JointCalibration]) -> None:
        """Validate all joints before writing; cache calibration only after verification."""
        validated = self._validate_calibration(calibration)
        self.calibration = {}
        for name, cal in validated.joints.items():
            with self._eeprom(cal.id):
                self._write_verified(cal.id, SetupRegister.HOMING_OFFSET, self._encode_offset(cal.homing_offset))
                self._write_verified(cal.id, SetupRegister.MIN_POSITION, cal.range_min)
                self._write_verified(cal.id, SetupRegister.MAX_POSITION, cal.range_max)
        self.verify_calibration(validated.joints)

    def _validate_calibration(self, calibration: dict[str, SO101JointCalibration]) -> SO101Calibration:
        validated = SO101Calibration.from_dict({name: cal.to_dict() for name, cal in calibration.items()})
        for name, cal in validated.joints.items():
            if cal.id != self.motors[name] or cal.drive_mode != 0:
                raise ValueError(f"Unexpected ID or drive mode for motor '{name}'")
            self._encode_offset(cal.homing_offset)
        return validated

    def verify_calibration(self, calibration: dict[str, SO101JointCalibration]) -> None:
        """Read back all calibration registers after relocking/configuration before caching success."""
        self.calibration = {}
        validated = self._validate_calibration(calibration)
        for cal in validated.joints.values():
            self._verify_register(cal.id, SetupRegister.HOMING_OFFSET, self._encode_offset(cal.homing_offset))
            self._verify_register(cal.id, SetupRegister.MIN_POSITION, cal.range_min)
            self._verify_register(cal.id, SetupRegister.MAX_POSITION, cal.range_max)
            self._verify_register(cal.id, SetupRegister.LOCK, 1)
        self.calibration = validated.joints

    def configure_motors(self) -> None:
        """Apply existing role-aware setup settings without enabling torque."""
        for name, motor_id in self.motors.items():
            with self._eeprom(motor_id):
                for register, value in (
                    (STS3215Addr.RETURN_DELAY_TIME, 0),
                    (STS3215Addr.MAXIMUM_ACCELERATION, 254),
                    (STS3215Addr.ACCELERATION, 254),
                    (STS3215Addr.OPERATING_MODE, 0),
                ):
                    self._write_verified(motor_id, register, value)
                phase = self._read(motor_id, SetupRegister.PHASE)
                self._write_verified(motor_id, SetupRegister.PHASE, phase & ~0x10)
                if self.role == "follower":
                    self._write_verified(motor_id, STS3215Addr.P_COEFFICIENT, 16)
                    self._write_verified(motor_id, STS3215Addr.I_COEFFICIENT, 0)
                    self._write_verified(motor_id, STS3215Addr.D_COEFFICIENT, 32)
                    if name == "gripper":
                        self._write_verified(motor_id, STS3215Addr.MAX_TORQUE_LIMIT, 500)
                        self._write_verified(motor_id, STS3215Addr.PROTECTION_CURRENT, 250)
                        self._write_verified(motor_id, STS3215Addr.OVERLOAD_TORQUE, 25)
