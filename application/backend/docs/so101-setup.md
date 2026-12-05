# SO101 setup and identification

Studio's setup worker uses `robots.so101_setup.SO101SetupSession`, not LeRobot's
motor bus. The session uses the SO101 plugin's joint ordering, hardware constants,
and calibration data types, and the same Feetech SDK as the normal plugin driver.
No plugin API or version change is required.

## Ownership and safety

- The plugin owns normal robot operation and visual identification. Studio converts
  serial permission failures to HTTP 403, and adds conditional motor-setup guidance
  when a single-arm SO101 identification connection fails. A failed connection
  does not prove that the robot has been factory reset.
- Studio owns the interactive setup flow and its WebSocket events. The setup
  session opens the port without requiring configured motor IDs, writing settings,
  or enabling torque. It must not use normal-driver `connect()` for diagnostics.
- The worker owns the device claim and serializes all session calls. Cancellation
  waits for in-flight thread I/O before releasing the lock or closing the port.
- Motor ID assignment requires **only the intended motor** to be connected. The
  session searches supported baud rates and unicast IDs, refuses multiple
  responding IDs or an incorrect model, and verifies the assigned ID and baud
  rate. Motors sharing an ID cannot always be distinguished electrically; the
  user's isolation step is essential.
- Calibration keeps torque off, resets old limits before homing, and encodes
  Feetech offsets as signed magnitude with bit 11. Position reads are already
  hardware-homed: normalized preview must not apply the offset a second time.
  Homing only succeeds after the stored offsets match and the reported positions
  settle within 16 ticks (about 1.4 degrees) of encoder midpoint 2047. Keep the
  joints still during this check; it does not command movement.
- Recording rejects out-of-bounds or incomplete positions and jumps of half an
  encoder turn or more between samples, including a 4095-to-0 wrap. It does not
  unwrap or apply modulo to the stored range. A failed read or invalid sample
  invalidates the recording until the user repeats homing. Final ranges must
  include the homed center and each joint must have moved.
- The worker checks that homing offsets have not changed before recording and
  before saving limits. It never silently repairs a changed offset after measuring
  the range: that would change the coordinate frame and invalidate the limits.
- EEPROM writes are read back and motors are relocked. Readback retries are
  bounded and do not repeat EEPROM writes. The complete calibration and lock
  registers are checked again after writing and configuration before reporting
  success. Failed writes do not cache a completed calibration or enable the save
  flow. Cleanup still closes the port after a torque failure.
  EEPROM updates across motors are not atomic: after interrupted homing or a
  failed save, repeat calibration before normal operation rather than assuming
  an older calibration file still matches the hardware.
- Configuration preserves the existing setup distinction: follower arms get PID
  and gripper protection settings; leader arms get bus timing and position mode
  without those follower-specific settings. Neither configuration enables torque.

## Verification

Run the hardware-isolated regression tests from `application/backend/`:

```bash
uv run pytest tests/unit/robots/test_so101_setup.py tests/unit/workers/test_so101_setup_worker.py tests/robots/test_so101_identify.py tests/api/test_hardware.py tests/unit/utils/test_serial_errors.py
```

The tests compare setup registers against LeRobot's STS3215 definition and
normalized observations against the plugin driver. LeRobot is a compatibility
oracle in tests, not the production setup implementation.

Before releasing the setup migration, perform a hardware smoke test with an
appropriately powered, supported SO101 arm and clear space around it. Support the
arm before disabling torque. Do not factory reset an existing calibrated robot
just to test this change; use an already-reset test device and back up calibration.

1. Confirm that denied serial access shows permission guidance in both Identify
   and the wizard, and that granting the backend user access allows retrying.
2. On an already-reset arm, confirm that Identify gives motor-setup guidance and
   that diagnostics can proceed with missing/default motor IDs.
3. Isolate each motor as instructed, assign its ID, reconnect the complete arm,
   and verify all six IDs/models.
4. Complete homing and range recording. Confirm torque remains off and the saved
   calibration survives reconnecting. Check homing failure and encoder-wrap
   recovery with mocked data; do not force a real joint into an obstruction.
5. Verify normalized preview and normal plugin operation using the saved
   calibration. Also test skipping recalibration on an already-calibrated arm.
6. Close the wizard during a bus operation and verify the port and device claim
   are released after the operation completes.

Readback verifies the current EEPROM state, not persistence across a power cycle.
The hardware smoke test must still check reconnect/power-cycle persistence with
the correct rated power supply. These checks do not certify a joint's full
mechanical travel or diagnose the original anecdotal command-time jump.
