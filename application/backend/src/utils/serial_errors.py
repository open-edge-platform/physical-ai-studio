"""Classify serial permissions without depending on a particular driver's wrapping."""

import errno


def is_serial_permission_error(error: Exception) -> bool:
    """Recognize direct and chained permission errors, including PySerial exceptions."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, PermissionError) or (
            isinstance(current, OSError) and current.errno in {errno.EACCES, errno.EPERM}
        ):
            return True
        current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
    return False
