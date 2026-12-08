import errno

import pytest
from serial.serialutil import SerialException

from utils.serial_errors import is_serial_permission_error


@pytest.mark.parametrize(
    "error", [PermissionError("denied"), SerialException(errno.EACCES, "denied"), OSError(errno.EPERM, "denied")]
)
def test_recognizes_permission_errors(error: Exception) -> None:
    assert is_serial_permission_error(error)


def test_recognizes_nested_causes() -> None:
    error = ConnectionError("connect failed")
    wrapper = OSError("open failed")
    wrapper.__cause__ = SerialException(errno.EACCES, "denied")
    error.__cause__ = wrapper
    assert is_serial_permission_error(error)


def test_does_not_classify_missing_devices_or_messages_as_permissions() -> None:
    assert not is_serial_permission_error(SerialException(errno.ENOENT, "missing"))
    assert not is_serial_permission_error(ConnectionError("Permission denied"))


def test_ignores_suppressed_context_and_handles_cycles() -> None:
    error = ConnectionError("connect failed")
    error.__context__ = PermissionError("denied")
    error.__suppress_context__ = True
    assert not is_serial_permission_error(error)
    error.__cause__ = error
    assert not is_serial_permission_error(error)
