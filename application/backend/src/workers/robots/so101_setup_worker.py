"""SO101 Setup Worker — websocket-driven state machine for robot setup.

Guides the user through:
  1. Voltage check — verify power source matches leader/follower selection
  2. Motor probe — check all 6 motors are present with correct model numbers
  3. Motor setup — if motors are missing, guide per-motor ID assignment
  4. Calibration — homing offsets + range-of-motion recording

All steps are driven by websocket commands from the frontend. The worker holds its own
setup-only Feetech session using the SO101 plugin's calibration contract and never touches the DB.
"""

import asyncio
import math
import time
from collections.abc import Callable
from contextlib import ExitStack
from enum import StrEnum
from typing import Any
from uuid import uuid4

from loguru import logger
from physicalai.robot import device_id_from_serial_port
from physicalai_so101_plugin import SO101JointCalibration
from physicalai_so101_plugin.constants import TICKS_PER_REVOLUTION
from physicalai_so101_plugin.studio_catalog import find_so101_port

from exceptions import RobotDeviceAlreadyOwnedError
from robots.so101_setup import HOMING_MIDPOINT, SO101_MOTOR_IDS, STS3215_MODEL_NUMBER, SO101SetupSession
from schemas import SerialPortInfo
from utils.serial_errors import is_serial_permission_error
from utils.serial_robot_tools import RobotConnectionManager
from workers.robot_worker import claim_devices
from workers.transport.worker_transport import WorkerTransport
from workers.transport_worker import TransportWorker, WorkerState

# ---------------------------------------------------------------------------
# Setup voltage thresholds and streaming rate
# ---------------------------------------------------------------------------

VOLTAGE_THRESHOLD_RAW = 70  # 7.0V in register units (0.1V per unit)
VOLTAGE_UNIT = 0.1
FPS = 30  # Streaming rate for position reads (calibration + 3D preview)


async def _bus_thread_call[**P, R](function: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
    """Drain cancelled bus I/O before the caller releases its lock or device claim."""
    task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    return await _shield_bus_task(task)


async def _shield_bus_task[R](task: asyncio.Task[R]) -> R:
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # Cancelling to_thread does not stop its thread. Even repeated shutdown
        # cancellation must not let cleanup close a port while EEPROM I/O runs.
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not task.cancelled():
            task.exception()
        raise


# ---------------------------------------------------------------------------
# Setup phases
# ---------------------------------------------------------------------------


class SetupPhase(StrEnum):
    """Phases of the setup wizard state machine.

    The broadcast loop uses this to decide what to stream:
      - CALIBRATION_INSTRUCTIONS / CALIBRATION_HOMING → raw positions
        (``normalized=False``) with change detection (skip unchanged frames)
      - CALIBRATION_RECORDING → raw positions (``normalized=False``) AND
        track per-motor min/max for range-of-motion calibration
      - VERIFICATION → normalized positions (``normalized=True``)
      - Everything else → no streaming (idle sleep)

    During CALIBRATION_RECORDING the broadcast loop additionally tracks
    per-motor min/max values for range-of-motion calibration.
    """

    CONNECTING = "connecting"
    VOLTAGE_CHECK = "voltage_check"
    MOTOR_PROBE = "motor_probe"
    MOTOR_SETUP = "motor_setup"  # Only entered if motors are missing
    CALIBRATION_INSTRUCTIONS = "calibration_instructions"
    CALIBRATION_HOMING = "calibration_homing"
    CALIBRATION_RECORDING = "calibration_recording"
    CONFIGURE = "configure"
    VERIFICATION = "verification"


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------


class SO101SetupWorker(TransportWorker):
    """Websocket worker that drives the SO101 setup wizard.

    Architecture mirrors ``RobotWorker``: two concurrent asyncio tasks —
    a *broadcast loop* that reads the motor bus and pushes events to the
    client, and a *command loop* that receives commands from the client.

    Streaming behaviour is controlled entirely by ``self.phase``:

      - ``CALIBRATION_INSTRUCTIONS`` / ``CALIBRATION_HOMING`` → stream
        raw positions (``normalized=False``) with change detection.
      - ``CALIBRATION_RECORDING`` → stream raw positions AND track
        per-motor min/max for range-of-motion calibration.
      - ``VERIFICATION`` → stream normalized positions
        (``normalized=True``), sending ``state_was_updated`` events that
        match the format used by the standard ``RobotWorker`` broadcast.
      - All other phases → no streaming (the loop idles).

    Commands:
        {"command": "ping"}
        {"command": "start_motor_setup"}
        {"command": "motor_connected", "motor": "shoulder_pan"}
        {"command": "finish_motor_setup"}
        {"command": "enter_calibration"}
        {"command": "start_homing"}
        {"command": "start_recording"}
        {"command": "stop_recording"}
        {"command": "enter_verification"}
        {"command": "re_probe"}

    Events sent to client:
        {"event": "status", "state": ..., "phase": ..., "message": ...}
        {"event": "voltage_result", ...}
        {"event": "motor_probe_result", ...}
        {"event": "motor_setup_progress", ...}
        {"event": "homing_result", ...}
        {"event": "positions", ...}
        {"event": "state_was_updated", "state": {...}}
        {"event": "calibration_result", ...}
        {"event": "error", "message": ..., "error_code": ...}
    """

    def __init__(
        self,
        transport: WorkerTransport,
        robot_type: str,
        serial_port: SerialPortInfo,
        robot_manager: RobotConnectionManager,
    ) -> None:
        super().__init__(transport)
        self.robot_type = robot_type  # "SO101_Follower" or "SO101_Leader"
        self.serial_port = serial_port
        self.robot_manager = robot_manager
        self.phase = SetupPhase.CONNECTING

        self.bus: SO101SetupSession | None = None
        # Held while the bus is open, so no session or other wizard opens the same device.
        self._device_claim = ExitStack()
        self.port: str | None = None  # Resolved device path (e.g. /dev/ttyACM0)
        self.motors = SO101_MOTOR_IDS.copy()

        # Serialize all bus I/O — the Feetech SDK has no internal locking,
        # so concurrent asyncio.to_thread(bus.*) calls from the broadcast
        # loop and command handlers would collide on the serial port,
        # causing "[TxRxResult] Port is in use!" errors.
        self._bus_lock = asyncio.Lock()

        # Results accumulated during the flow
        self.voltage_result: dict[str, Any] | None = None
        self.probe_result: dict[str, Any] | None = None
        self.homing_offsets: dict[str, int] | None = None
        self._calibration_in_progress = False

        # Range recording state (used by broadcast loop during CALIBRATION_RECORDING)
        self._range_mins: dict[str, int] = {}
        self._range_maxes: dict[str, int] = {}
        self._recording_last_positions: dict[str, int] | None = None
        self._recording_error: str | None = None

    # ------------------------------------------------------------------
    # Helpers — bus / homing guard
    # ------------------------------------------------------------------

    @staticmethod
    def _classify_error(exc: Exception) -> str:
        """Map an exception to a frontend-friendly error code."""
        if isinstance(exc, RobotDeviceAlreadyOwnedError):
            return exc.error_code
        if is_serial_permission_error(exc):
            return "permission_denied"
        if isinstance(exc, ConnectionError):
            return "device_not_found"
        return "connection_failed"

    def _require_bus(self) -> SO101SetupSession:
        """Return the motor bus, raising if not connected."""
        if self.bus is None:
            raise RuntimeError("Motor bus is not connected")
        return self.bus

    def _require_homing_offsets(self) -> dict[str, int]:
        """Return homing offsets, raising if not yet computed."""
        if self.homing_offsets is None:
            raise RuntimeError("Apply and verify homing offsets before recording calibration")
        return self.homing_offsets

    def _reset_calibration_recording(self) -> None:
        self.homing_offsets = None
        self._calibration_in_progress = True
        self._range_mins = {}
        self._range_maxes = {}
        self._recording_last_positions = None
        self._recording_error = None

    def _track_recording_positions(self, positions: dict[str, int | float]) -> None:
        if self._recording_error is not None:
            raise ValueError(self._recording_error)
        if positions.keys() != self.motors.keys():
            self._recording_error = "Incomplete joint readings. Check the connection and repeat homing and recording."
        else:
            invalid = [
                name
                for name, position in positions.items()
                if not math.isfinite(position) or not 0 <= position < TICKS_PER_REVOLUTION or position != int(position)
            ]
            if invalid:
                self._recording_error = (
                    f"Encoder positions outside the single-turn range for {invalid}. "
                    "Recenter the joints and repeat homing and recording."
                )
            elif self._recording_last_positions is not None:
                jumps = {
                    name: (self._recording_last_positions[name], int(position))
                    for name, position in positions.items()
                    if abs(position - self._recording_last_positions[name]) >= TICKS_PER_REVOLUTION // 2
                }
                if jumps:
                    self._recording_error = (
                        f"Encoder position wrapped or jumped unexpectedly for {jumps}. "
                        "Calibration was not saved. Recenter the joints and repeat homing and recording."
                    )
        if self._recording_error is not None:
            raise ValueError(self._recording_error)
        self._recording_last_positions = {name: int(position) for name, position in positions.items()}
        for name, position in self._recording_last_positions.items():
            self._range_mins[name] = min(self._range_mins.get(name, position), position)
            self._range_maxes[name] = max(self._range_maxes.get(name, position), position)

    # ------------------------------------------------------------------
    # Main run loop
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """Main worker lifecycle.

        Connects to the motor bus, runs initial diagnostics (voltage +
        motor probe), then starts two concurrent tasks:
          - ``_broadcast_loop`` — reads the bus and pushes events
          - ``_command_loop`` — receives and dispatches frontend commands
        """
        try:
            await self.transport.connect()
            self.state = WorkerState.RUNNING

            # Phase 1: Connect to the bus
            await self._connect_bus()

            # Phase 2: Voltage check (automatic)
            await self._run_voltage_check()

            # Phase 3: Motor probe (automatic)
            await self._run_motor_probe()

            # Two concurrent tasks — mirrors RobotWorker architecture
            await self.run_concurrent(
                asyncio.create_task(self._broadcast_loop()),
                asyncio.create_task(self._command_loop()),
            )

        except Exception as e:
            self.state = WorkerState.ERROR
            self.error_message = str(e)
            logger.exception(f"Setup worker error: {e}")

            await self._send_event(
                "error",
                message=str(e),
                error_code=SO101SetupWorker._classify_error(e),
                port=self.port,
            )
        finally:
            try:
                await self._cleanup()
            finally:
                await self.shutdown()

    # ------------------------------------------------------------------
    # Phase: Connect
    # ------------------------------------------------------------------

    async def _connect_bus(self) -> None:
        """Resolve the device path and open the motor bus."""
        self.phase = SetupPhase.CONNECTING
        await self._send_phase_status("Resolving connection port...")

        port = await find_so101_port(self.robot_manager, self.serial_port)
        if port is None:
            if self.serial_port.serial_number:
                raise ConnectionError(f"No USB device found with serial number '{self.serial_port.serial_number}'")
            raise ConnectionError(f"No USB device found at '{self.serial_port.connection_string or ''}'")

        self.port = port
        logger.info(f"Setup worker: connecting to {port} (serial={self.serial_port.serial_number})")

        self._device_claim.enter_context(
            claim_devices(f"studio-setup-{uuid4().hex}", (device_id_from_serial_port(port),))
        )
        self.bus = SO101SetupSession(port=port, role="follower" if self.robot_type == "SO101_Follower" else "leader")
        try:
            async with self._bus_lock:
                await _bus_thread_call(self.bus.connect)
        except OSError as e:
            if is_serial_permission_error(e):
                raise PermissionError(f"Permission denied for port {port}") from e
            raise ConnectionError(f"Could not open port {port}: {e}") from e

        await self._send_phase_status(f"Connected to {port}")

    # ------------------------------------------------------------------
    # Phase: Voltage check
    # ------------------------------------------------------------------

    async def _run_voltage_check(self) -> None:
        """Read voltage from motors and check against expected power source."""
        self.phase = SetupPhase.VOLTAGE_CHECK
        await self._send_phase_status("Checking supply voltage...")

        bus = self._require_bus()

        readings = []
        for name, motor_id in bus.motors.items():
            raw: int | None = None
            try:
                async with self._bus_lock:
                    raw = await _bus_thread_call(bus.read_voltage, name)
            except Exception:
                logger.debug(f"Failed to read voltage for motor '{name}'", exc_info=True)
            readings.append({"name": name, "motor_id": motor_id, "raw": raw})

        # Compute average
        raw_values = [int(r["raw"]) for r in readings if isinstance(r.get("raw"), int)]
        avg_raw = sum(raw_values) / len(raw_values) if raw_values else None
        avg_voltage = avg_raw * VOLTAGE_UNIT if avg_raw is not None else None

        is_follower = self.robot_type == "SO101_Follower"
        if avg_raw is not None:
            voltage_ok = avg_raw >= VOLTAGE_THRESHOLD_RAW if is_follower else avg_raw < VOLTAGE_THRESHOLD_RAW
        else:
            voltage_ok = True  # Can't determine — don't block

        expected_source = "external power supply (>= 7V)" if is_follower else "USB only (< 7V)"

        self.voltage_result = {
            "event": "voltage_result",
            "readings": readings,
            "avg_voltage": avg_voltage,
            "voltage_ok": voltage_ok,
            "expected_source": expected_source,
            "robot_type": self.robot_type,
        }

        await self.transport.send_json(self.voltage_result)

    # ------------------------------------------------------------------
    # Phase: Motor probe
    # ------------------------------------------------------------------

    async def _run_motor_probe(self) -> None:
        """Ping each expected motor and report status."""
        self.phase = SetupPhase.MOTOR_PROBE
        await self._send_phase_status("Probing motors...")

        bus = self._require_bus()

        motors_found = []
        for name, motor_id in bus.motors.items():
            async with self._bus_lock:
                model_nb = await _bus_thread_call(bus.ping, motor_id)
            found = model_nb is not None
            model_correct = model_nb == STS3215_MODEL_NUMBER if found else False
            motors_found.append(
                {
                    "name": name,
                    "motor_id": motor_id,
                    "found": found,
                    "model_number": model_nb,
                    "model_correct": model_correct,
                }
            )

        all_ok = all(m["found"] and m["model_correct"] for m in motors_found)
        found_count = sum(1 for m in motors_found if m["found"] and m["model_correct"])

        # Also check if already calibrated
        calibration_status = None
        if all_ok:
            calibration_status = await self._check_calibration()

        self.probe_result = {
            "event": "motor_probe_result",
            "motors": motors_found,
            "all_motors_ok": all_ok,
            "found_count": found_count,
            "total_count": len(self.motors),
            "calibration": calibration_status,
        }

        await self.transport.send_json(self.probe_result)

    async def _check_calibration(self) -> dict[str, Any]:
        """Check calibration state of all motors from EEPROM."""
        bus = self._require_bus()

        async with self._bus_lock:
            cal = await _bus_thread_call(bus.read_calibration)
        motors_cal = {}
        all_calibrated = True
        for name, mc in cal.items():
            is_default = mc.homing_offset == 0 and mc.range_min == 0 and mc.range_max == 4095
            motors_cal[name] = {
                "homing_offset": mc.homing_offset,
                "range_min": mc.range_min,
                "range_max": mc.range_max,
                "is_calibrated": not is_default,
            }
            if is_default:
                all_calibrated = False

        return {
            "motors": motors_cal,
            "all_calibrated": all_calibrated,
        }

    # ------------------------------------------------------------------
    # Phase: Motor setup (per-motor ID assignment)
    # ------------------------------------------------------------------

    async def _handle_motor_setup(self, motor_name: str) -> None:
        """Set up a single motor — user has connected only this motor.

        The frontend tells us which motor the user connected via command.
        """
        bus = self._require_bus()

        await self._send_event(
            "motor_setup_progress",
            motor=motor_name,
            status="scanning",
            message=f"Scanning for motor '{motor_name}'...",
        )

        try:
            async with self._bus_lock:
                await _bus_thread_call(bus.setup_motor, motor_name)

            await self._send_event(
                "motor_setup_progress",
                motor=motor_name,
                status="success",
                message=f"Motor '{motor_name}' configured as ID {bus.motors[motor_name]}",
            )
        except Exception as e:
            logger.error(f"Motor setup failed for {motor_name}: {e}")
            await self._send_event(
                "motor_setup_progress",
                motor=motor_name,
                status="error",
                message=str(e),
            )

    # ------------------------------------------------------------------
    # Phase: Calibration — enter (disable torque so user can move arm)
    # ------------------------------------------------------------------

    async def _enter_calibration(self) -> None:
        """Enter calibration phase, disabling torque so the user can move the arm.

        On a follower robot the servos actively hold position (torque enabled
        from a previous session or from the motor-probe phase).  Torque must
        be disabled *before* the user is asked to centre the arm, otherwise
        the joints cannot be moved by hand.
        """
        bus = self._require_bus()

        self.phase = SetupPhase.CALIBRATION_INSTRUCTIONS
        async with self._bus_lock:
            await _bus_thread_call(bus.disable_torque)
            self._reset_calibration_recording()
            bus.calibration = {}

        await self._send_phase_status("Torque disabled — you can now move the arm freely.")

    # ------------------------------------------------------------------
    # Phase: Calibration — homing offsets
    # ------------------------------------------------------------------

    async def _handle_start_homing(self) -> None:
        """User has centered the robot — compute and write homing offsets."""
        self.phase = SetupPhase.CALIBRATION_HOMING
        self._reset_calibration_recording()
        await self._send_phase_status("Applying homing offsets...")

        bus = self._require_bus()

        async with self._bus_lock:
            raw_offsets = await _bus_thread_call(bus.set_half_turn_homings)
        self.homing_offsets = {str(k): int(v) for k, v in raw_offsets.items()}

        result = {
            "event": "homing_result",
            "offsets": {name: int(offset) for name, offset in self.homing_offsets.items()},
        }
        await self.transport.send_json(result)

    # ------------------------------------------------------------------
    # Phase: Calibration — range-of-motion recording
    # ------------------------------------------------------------------

    async def _handle_start_recording(self) -> None:
        """Start recording range-of-motion.

        Reads the current positions to initialise min/max, then
        transitions to ``CALIBRATION_RECORDING``.  The broadcast loop
        picks up from here — it streams positions AND tracks min/max.
        """
        if self.phase == SetupPhase.CALIBRATION_RECORDING:
            return
        bus = self._require_bus()
        homing_offsets = self._require_homing_offsets()
        if self._recording_error is not None:
            raise ValueError(self._recording_error)

        await self._send_phase_status("Recording range of motion...")

        # Read initial positions to seed min/max
        async with self._bus_lock:
            await _bus_thread_call(bus.verify_homing_offsets, homing_offsets)
            start_positions = await _bus_thread_call(bus.read_positions)
            await _bus_thread_call(bus.verify_homing_offsets, homing_offsets)
            self._range_mins = {}
            self._range_maxes = {}
            self._recording_last_positions = None
            self._track_recording_positions(start_positions)
            self._calibration_in_progress = True

        # The broadcast loop will start tracking min/max on next iteration
        self.phase = SetupPhase.CALIBRATION_RECORDING

    async def _handle_stop_recording(self) -> None:
        """Stop recording and write calibration to motor EEPROM.

        Transitions the phase to ``CONFIGURE`` so the broadcast loop
        stops streaming.  Because the command handler and broadcast loop
        share ``_bus_lock``, the lock acquisition here guarantees no bus
        reads are in flight when we start writing calibration.
        """
        if self._recording_error is not None:
            self.phase = SetupPhase.CONFIGURE
            await self._send_event("error", message=self._recording_error, error_code="command_error")
            return
        if self.phase != SetupPhase.CALIBRATION_RECORDING:
            raise ValueError("Start a new range recording after verified homing before saving calibration")
        self._calibration_in_progress = True
        # Transition phase — broadcast loop will idle on next iteration
        self.phase = SetupPhase.CONFIGURE

        bus = self._require_bus()
        homing_offsets = self._require_homing_offsets()

        async with self._bus_lock:
            if self._recording_error is not None:
                raise ValueError(self._recording_error)
            # Never repair a changed offset here: it would change the frame in
            # which the range was measured and make the saved limits incorrect.
            await _bus_thread_call(bus.verify_homing_offsets, homing_offsets)
            self._track_recording_positions(await _bus_thread_call(bus.read_positions))
            await _bus_thread_call(bus.verify_homing_offsets, homing_offsets)

        # Validate that min != max for all motors
        same_min_max = [m for m in bus.motors if self._range_mins.get(m, 0) == self._range_maxes.get(m, 0)]
        if same_min_max:
            await self._send_event(
                "error",
                message=f"Some motors have the same min and max values: {same_min_max}. "
                "Please move all joints through their full range.",
                error_code="command_error",
            )
            return

        missing_center = [
            name for name in bus.motors if not self._range_mins[name] <= HOMING_MIDPOINT <= self._range_maxes[name]
        ]
        if missing_center:
            raise ValueError(
                f"Recorded ranges do not include the homed center for {missing_center}. "
                "Recenter the joints and repeat homing and full-range recording."
            )

        # Build calibration dict and write to motor EEPROM
        calibration: dict[str, SO101JointCalibration] = {}
        for motor_name, motor_id in bus.motors.items():
            calibration[motor_name] = SO101JointCalibration(
                id=motor_id,
                drive_mode=0,
                homing_offset=homing_offsets[motor_name],
                range_min=self._range_mins[motor_name],
                range_max=self._range_maxes[motor_name],
            )

        async with self._bus_lock:
            await _bus_thread_call(bus.write_calibration, calibration)

        # Now configure the motors (return delay, acceleration, PID, etc.)
        await self._configure_motors()
        async with self._bus_lock:
            await _bus_thread_call(bus.verify_calibration, calibration)
        self._calibration_in_progress = False

        await self._send_phase_status("Calibration complete")

        # Send the final calibration data back
        await self.transport.send_json(
            {
                "event": "calibration_result",
                "calibration": {
                    name: {
                        "id": cal.id,
                        "drive_mode": cal.drive_mode,
                        "homing_offset": cal.homing_offset,
                        "range_min": cal.range_min,
                        "range_max": cal.range_max,
                    }
                    for name, cal in calibration.items()
                },
            }
        )

        # Transition to verification — broadcast loop auto-starts
        # normalized streaming on the next iteration.
        await self._enter_verification()

    async def _enter_verification(self) -> None:
        """Enter VERIFICATION phase, ensuring calibration is loaded on the bus.

        If the user went through the full calibration flow, the bus
        already has ``bus.calibration`` populated from ``write_calibration``.
        If the user skipped calibration (robot was already calibrated from
        a prior session), we load it from motor EEPROM.
        """
        bus = self._require_bus()
        if self._calibration_in_progress:
            raise ValueError("Calibration has not been verified and saved. Repeat homing and recording first.")

        if not bus.calibration:
            logger.info("Loading calibration from motor EEPROM for verification streaming")
            async with self._bus_lock:
                cal = await _bus_thread_call(bus.read_calibration)
                await _bus_thread_call(bus.verify_calibration, cal)
            bus.calibration = cal

            # Send calibration_result so the frontend has calibration data
            # for the save flow, even when calibration was skipped.
            await self.transport.send_json(
                {
                    "event": "calibration_result",
                    "calibration": {
                        name: {
                            "id": mc.id,
                            "drive_mode": mc.drive_mode,
                            "homing_offset": mc.homing_offset,
                            "range_min": mc.range_min,
                            "range_max": mc.range_max,
                        }
                        for name, mc in cal.items()
                    },
                }
            )

        self.phase = SetupPhase.VERIFICATION

    # ------------------------------------------------------------------
    # Configure motors (PID, acceleration, operating mode)
    # ------------------------------------------------------------------

    async def _configure_motors(self) -> None:
        """Apply the session's role-aware motor configuration with torque off."""
        await self._send_phase_status("Configuring motors...")

        bus = self._require_bus()

        async with self._bus_lock:
            await _bus_thread_call(bus.configure_motors)

    # ------------------------------------------------------------------
    # Broadcast loop — phase-driven streaming
    # ------------------------------------------------------------------

    async def _broadcast_loop(self) -> None:
        """Read the motor bus and push events to the client.

        Behaviour depends on the current phase:

          - ``CALIBRATION_INSTRUCTIONS`` / ``CALIBRATION_HOMING`` — stream
            raw positions so the user can see live joint values (while
            centering or while instructions are displayed).
          - ``CALIBRATION_RECORDING`` — stream raw positions AND track
            per-motor min/max for range-of-motion calibration.
          - ``VERIFICATION`` — stream normalized positions using the
            same ``state_was_updated`` event format as ``RobotWorker``.
          - All other phases — idle (no bus reads).
        """
        read_interval = 1.0 / FPS

        # Tracks last-sent raw positions so we can skip unchanged frames
        # during CALIBRATION_HOMING.  Mutable list-of-one so
        # _broadcast_raw_positions can update it.
        last_raw: list[dict[str, int] | None] = [None]

        try:
            while not self._stop_requested:
                start_time = time.perf_counter()

                try:
                    await self._broadcast_tick(last_raw)
                except Exception as e:
                    logger.warning(f"Broadcast loop error: {e}")
                    if self.phase == SetupPhase.CALIBRATION_RECORDING:
                        self._recording_error = self._recording_error or (
                            "Joint readings failed during recording. Check the power and connection, "
                            "then repeat homing and recording."
                        )
                        self.phase = SetupPhase.CONFIGURE
                        await self._send_event("error", message=self._recording_error, error_code="command_error")

                elapsed = time.perf_counter() - start_time
                await asyncio.sleep(max(0.001, read_interval - elapsed))
        except asyncio.CancelledError:
            pass

    async def _broadcast_tick(self, last_raw: list[dict[str, int] | None]) -> None:
        """Single iteration of the broadcast loop, dispatched by phase."""
        match self.phase:
            case SetupPhase.CALIBRATION_INSTRUCTIONS | SetupPhase.CALIBRATION_HOMING:
                await self._broadcast_raw_positions(last_raw, track_range=False)

            case SetupPhase.CALIBRATION_RECORDING:
                await self._broadcast_raw_positions(last_raw, track_range=True)

            case SetupPhase.VERIFICATION:
                await self._broadcast_normalized_positions()

            case _:
                # No streaming needed — the sleep in _broadcast_loop
                # keeps us from busy-spinning.
                pass

    async def _broadcast_raw_positions(self, last_raw: list[dict[str, int] | None], *, track_range: bool) -> None:
        """Read raw positions and send a ``positions`` event.

        When *track_range* is True (``CALIBRATION_RECORDING``), also
        updates ``_range_mins`` / ``_range_maxes`` and includes min/max
        in the event payload.

        *last_raw* is a mutable single-element list so the caller's
        reference is updated in place (used for change-detection).
        """
        bus = self._require_bus()

        async with self._bus_lock:
            if track_range and self.phase != SetupPhase.CALIBRATION_RECORDING:
                return
            try:
                positions = await _bus_thread_call(bus.read_positions)
            except Exception:
                if track_range:
                    self._recording_error = (
                        "Joint readings failed during recording. Check the power and connection, "
                        "then repeat homing and recording."
                    )
                raise
            if track_range:
                # Range updates share the bus lock with stop_recording so a
                # late broadcast cannot change the limits during EEPROM writes.
                self._track_recording_positions(positions)

        current = {name: int(val) for name, val in positions.items()}

        if track_range:
            await self.transport.send_json(
                {
                    "event": "positions",
                    "motors": {
                        name: {
                            "position": pos,
                            "min": self._range_mins[name],
                            "max": self._range_maxes[name],
                        }
                        for name, pos in current.items()
                    },
                }
            )
        elif current != last_raw[0]:
            # Only send when values changed (avoid flooding during idle centering)
            await self.transport.send_json(
                {
                    "event": "positions",
                    "motors": {name: {"position": val} for name, val in current.items()},
                }
            )

        last_raw[0] = current

    async def _broadcast_normalized_positions(self) -> None:
        """Read normalized positions and send a ``state_was_updated`` event.

        Uses the same event format as ``RobotWorker._broadcast_loop`` so
        the frontend can reuse its joint-sync logic.
        """
        bus = self._require_bus()

        async with self._bus_lock:
            state = await _bus_thread_call(bus.read_positions, normalized=True)

        await self.transport.send_json(
            {
                "event": "state_was_updated",
                "state": {f"{name}.pos": float(val) for name, val in state.items()},
            }
        )

    # ------------------------------------------------------------------
    # Command loop
    # ------------------------------------------------------------------

    async def _command_loop(self) -> None:
        """Wait for and handle commands from the frontend."""
        try:
            while not self._stop_requested:
                data = await self.transport.receive_command()
                if data is None:
                    continue

                command = data.get("command", "")
                logger.debug(f"Setup worker received command: {command}")

                try:
                    await self._dispatch_command(command, data)
                except Exception as e:
                    logger.exception(f"Error handling command '{command}': {e}")
                    await self._send_event("error", message=str(e), error_code="command_error")
        except asyncio.CancelledError:
            pass

    async def _dispatch_command(self, command: str, data: dict[str, Any]) -> None:  # noqa: PLR0912
        """Dispatch a single command received from the frontend."""
        match command:
            case "ping":
                await self.transport.send_json({"event": "pong"})

            case "start_motor_setup":
                self.phase = SetupPhase.MOTOR_SETUP
                await self._send_phase_status("Motor setup mode — connect motors one at a time.")

            case "motor_connected":
                motor_name = data.get("motor", "")
                if motor_name not in self.motors:
                    await self._send_event("error", message=f"Unknown motor: {motor_name}", error_code="command_error")
                else:
                    await self._handle_motor_setup(motor_name)

            case "finish_motor_setup":
                # Re-run motor probe after setup
                await self._run_motor_probe()

            case "enter_calibration":
                await self._enter_calibration()

            case "start_homing":
                await self._handle_start_homing()

            case "start_recording":
                await self._handle_start_recording()

            case "stop_recording":
                await self._handle_stop_recording()

            case "enter_verification":
                await self._enter_verification()

            case "re_probe":
                await self._run_voltage_check()
                await self._run_motor_probe()

            case _:
                await self._send_event("error", message=f"Unknown command: {command}", error_code="command_error")

    # ------------------------------------------------------------------
    # Event helpers
    # ------------------------------------------------------------------

    async def _send_phase_status(self, message: str) -> None:
        """Send a status event with current phase info."""
        await self.transport.send_json(
            {
                "event": "status",
                "state": self.state.value,
                "phase": self.phase.value,
                "message": message,
            }
        )

    async def _send_event(self, event: str, **kwargs: Any) -> None:
        """Send a named event with arbitrary payload."""
        await self.transport.send_json({"event": event, **kwargs})

    async def _cleanup(self) -> None:
        """Disconnect the motor bus."""
        await _shield_bus_task(asyncio.create_task(self._disconnect_bus()))

    async def _disconnect_bus(self) -> None:
        try:
            if self.bus is not None:
                try:
                    async with self._bus_lock:
                        await _bus_thread_call(self.bus.disconnect)
                except Exception:
                    logger.warning("Failed to disconnect motor bus; retrying without disabling torque")
                    try:
                        async with self._bus_lock:
                            await _bus_thread_call(self.bus.disconnect, disable_torque=False)
                    except Exception:
                        logger.debug("Failed to close motor bus port", exc_info=True)
        finally:
            self.bus = None
            self._device_claim.close()
