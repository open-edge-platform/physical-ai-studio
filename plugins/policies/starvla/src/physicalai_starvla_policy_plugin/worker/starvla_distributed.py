# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Multi-GPU ``torchrun`` supervision for isolated StarVLA training workers.

One isolated worker keeps the host protocol (handshake, progress events,
cancellation) and launches ``torchrun`` with one rank per visible GPU. Rank 0
appends progress events to a JSONL file the supervisor relays; cancellation is
a shared flag file agreed across ranks via ``all_reduce(MAX)`` at step
boundaries so no rank deadlocks in a collective. Each rank asks Linux
(``PR_SET_PDEATHSIG``) to kill it if ``torchrun`` dies unexpectedly.

Python 3.10+ standard library only at top level; zero ``physicalai`` imports.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess  # ruff: ignore[suspicious-subprocess-import]  # Fixed torchrun argv, shell disabled.  # nosec B404
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from threading import Event

# Folder holding rank 0's events and the cancellation flag in each rank's environment.
DISTRIBUTED_DIR_VARIABLE = "PHYSICALAI_DISTRIBUTED_DIR"
EVENTS = "events.jsonl"
CANCEL = "cancel"
# The engine terminates a worker 5 s after cancelling it; stop the ranks before that.
CANCEL_GRACE_SECONDS = 3.0
TERMINATE_GRACE_SECONDS = 10.0
_POLL_SECONDS = 0.1
_PR_SET_PDEATHSIG = 1


class FileChannel:
    """Rank 0's events, appended to the file the supervisor relays; other ranks send nothing."""

    def __init__(self, directory: Path, rank: int) -> None:
        """Write events only on rank 0."""
        self._path = directory / EVENTS if rank == 0 else None

    @property
    def enabled(self) -> bool:
        """Whether this rank reports events."""
        return self._path is not None

    def send(self, message: dict[str, Any]) -> None:
        """Append one JSON event line."""
        if self._path is None:
            return
        with self._path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(message, allow_nan=False) + "\n")


class SharedCancellation:
    """A cancellation every rank sees at the same training step.

    Ranks may observe the supervisor's flag file at different moments; stopping
    on different steps would leave peer ranks blocked in a collective. Each
    check takes the maximum across ranks so every rank stops together.
    """

    def __init__(self, directory: Path) -> None:
        """Watch the supervisor's flag file."""
        self._flag = directory / CANCEL

    def is_set(self) -> bool:
        """Whether any rank has seen the cancellation flag; collective across ranks.

        Returns:
            ``True`` on every rank once any rank observes the flag.
        """
        import torch
        from torch import distributed

        seen = self._flag.exists()
        if not distributed.is_available() or not distributed.is_initialized():
            return seen
        value = torch.tensor([int(seen)], device=torch.device("cuda", torch.cuda.current_device()))
        distributed.all_reduce(value, op=distributed.ReduceOp.MAX)
        return bool(value.item())


def die_with_parent() -> None:
    """Ask Linux to send SIGKILL to this rank when its parent ``torchrun`` dies.

    ``torchrun`` starts ranks in their own sessions, outside the worker's
    process group; without ``PR_SET_PDEATHSIG`` a rank can outlive a killed
    worker and retain GPU memory. No-op on non-Linux platforms.

    Raises:
        OSError: If the kernel refuses ``prctl``.
    """
    if not sys.platform.startswith("linux"):
        return
    import ctypes

    parent = os.getppid()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    if os.getppid() != parent:  # Parent died before the request took effect.
        os._exit(1)


def rank_hooks(directory: Path) -> tuple[FileChannel, SharedCancellation]:
    """Return the event channel and shared cancellation for the current ``torchrun`` rank.

    Returns:
        Rank 0's event file (disabled on other ranks) and the shared cancellation.
    """
    return FileChannel(directory, int(os.environ.get("RANK", "0"))), SharedCancellation(directory)


def leave_process_group() -> None:
    """Destroy the torch distributed process group before a cancelled rank exits."""
    from torch import distributed

    if distributed.is_available() and distributed.is_initialized():
        distributed.destroy_process_group()


def visible_gpus() -> int:
    """Count CUDA devices visible to this worker.

    Returns:
        Number of visible CUDA devices.
    """
    import torch

    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def torchrun_command(worker: Path, arguments: Sequence[str], processes: int) -> list[str]:
    """Build the ``torchrun`` command line launching one rank per GPU on this node.

    Returns:
        Command argv using the worker environment's Python interpreter.
    """
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={processes}",
        str(worker),
        *arguments,
    ]


def _build_pythonpath(existing: str | None, *, worker_dir: str | os.PathLike[str] | None) -> str | None:
    entries: list[str] = []
    if worker_dir is not None:
        entries.append(str(Path(worker_dir).resolve()))
    if existing:
        entries.extend(part for part in existing.split(os.pathsep) if part)
    deduped = list(dict.fromkeys(entries))
    return os.pathsep.join(deduped) if deduped else None


def supervise(
    command: Sequence[str],
    *,
    send: Callable[[dict[str, Any]], None],
    cancelled: Event,
    worker_dir: str | os.PathLike[str] | None = None,
    dir_variable: str = DISTRIBUTED_DIR_VARIABLE,
    cancel_grace: float = CANCEL_GRACE_SECONDS,
    terminate_grace: float = TERMINATE_GRACE_SECONDS,
) -> bool:
    """Run ``torchrun`` ranks, relay rank 0's events, and propagate cancellation.

    Forwards *worker_dir* ahead on ``PYTHONPATH`` so rank subprocesses can import sibling worker modules.

    Returns:
        ``True`` if the host cancelled training, regardless of rank exit status.

    Raises:
        RuntimeError: If the ranks exited non-zero without cancellation.
    """
    with tempfile.TemporaryDirectory(prefix="physicalai-ranks-") as temporary:
        directory = Path(temporary)
        events = directory / EVENTS
        events.touch()
        environment = dict(os.environ)
        environment[dir_variable] = str(directory)
        pythonpath = _build_pythonpath(environment.get("PYTHONPATH"), worker_dir=worker_dir)
        if pythonpath is not None:
            environment["PYTHONPATH"] = pythonpath
        process = subprocess.Popen(  # ruff: ignore[subprocess-without-shell-equals-true]  # No shell.  # nosec B603
            list(command),
            env=environment,
            stdin=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            shell=False,
        )
        requested_at: float | None = None
        terminated_at: float | None = None
        try:
            with events.open("rb") as stream:
                pending = b""
                while True:
                    finished = process.poll() is not None
                    pending = _relay(stream, pending, send)
                    if finished:
                        break
                    now = time.monotonic()
                    if requested_at is None and cancelled.is_set():
                        (directory / CANCEL).touch()
                        requested_at = now
                    if requested_at is not None and terminated_at is None and now - requested_at >= cancel_grace:
                        process.send_signal(signal.SIGTERM)
                        terminated_at = now
                    elif terminated_at is not None and now - terminated_at >= terminate_grace:
                        process.kill()
                    time.sleep(_POLL_SECONDS)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
    if requested_at is not None:
        return True
    if process.returncode != 0:
        msg = f"Distributed training exited with status {process.returncode}; the rank logs above give the cause."
        raise RuntimeError(msg)
    return False


def _relay(stream: Any, pending: bytes, send: Callable[[dict[str, Any]], None]) -> bytes:  # ruff: ignore[any-type]
    """Forward complete JSONL event lines and keep any incomplete tail.

    Returns:
        Incomplete trailing bytes.
    """
    pending += stream.read()
    *lines, pending = pending.split(b"\n")
    for line in lines:
        if line.strip():
            send(json.loads(line))
    return pending


__all__ = [
    "CANCEL",
    "CANCEL_GRACE_SECONDS",
    "DISTRIBUTED_DIR_VARIABLE",
    "EVENTS",
    "TERMINATE_GRACE_SECONDS",
    "FileChannel",
    "SharedCancellation",
    "die_with_parent",
    "leave_process_group",
    "rank_hooks",
    "supervise",
    "torchrun_command",
    "visible_gpus",
]
