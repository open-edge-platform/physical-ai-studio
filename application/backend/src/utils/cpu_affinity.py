# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""CPU affinity helpers."""

from __future__ import annotations

import os
from pathlib import Path

from loguru import logger

_ISOLATED_CPUS = Path("/sys/devices/system/cpu/isolated")


def _cpu_list(text: str) -> set[int]:
    """Parse a kernel CPU list such as ``2,24-27``."""
    cpus: set[int] = set()
    for part in text.split(","):
        if part.strip():
            first, _, last = part.partition("-")
            cpus.update(range(int(first), int(last or first) + 1))
    return cpus


def leave_isolated_cpus(isolated_cpus: Path = _ISOLATED_CPUS) -> None:
    """Keep this process, and the workers it starts, off the CPUs the kernel isolates from its scheduler.

    The kernel leaves those CPUs (``isolcpus``) to tasks pinned to them on purpose, such as a robot's control
    loop, and never moves a task off one by itself. A process may still be allowed to run on them, and a library
    that visits every CPU it may use when it loads, as torch does, leaves the process on the last one. Everything
    it starts afterwards then shares that single CPU.

    A thread that may only run on isolated CPUs was put there on purpose and is left alone. A process started
    later can still pin itself to an isolated CPU.
    """
    if not hasattr(os, "sched_setaffinity"):
        return
    try:
        isolated = _cpu_list(isolated_cpus.read_text(encoding="ascii"))
        threads = [int(task.name) for task in Path("/proc/self/task").iterdir()]
    except (OSError, ValueError):
        return
    left: set[int] = set()
    for thread in threads:
        try:
            allowed = os.sched_getaffinity(thread)
            if allowed & isolated and allowed - isolated:
                os.sched_setaffinity(thread, allowed - isolated)
                left |= allowed & isolated
        except OSError:  # a thread that ended meanwhile
            continue
    if left:
        logger.info("Left isolated CPUs {} to the tasks pinned to them", sorted(left))
