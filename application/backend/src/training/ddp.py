# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared ``torchrun`` process lifecycle and event log for multi-device (DDP) training.

Used by both the standalone remote trainer (:mod:`trainer.queue_worker` /
:mod:`trainer.ddp_entry`) and local Studio (:mod:`services.training_backends.local` /
:mod:`training.ddp_entry`).

Each DDP job runs under ``torchrun --standalone --nproc_per_node=<N>`` in its
own session so every rank is an independent process and Lightning does not
re-execute the host process. Ranks communicate progress, completion, and
failures back through an append-only JSON-lines events file (:class:`EventLog`
/ :class:`EventReader`).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import signal
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

DDP_POLL_S = 0.5
"""How often a running multi-device job's events file is polled."""

DDP_TERMINATE_GRACE_S = 30.0
"""How long a canceled multi-device job gets to exit after SIGTERM before SIGKILL."""

_PROC_ROOT = Path("/proc")


def _never() -> bool:
    return False


class EventLog:
    """Append-only JSON-lines sink for a job's events; ranks append to it concurrently."""

    def __init__(self, path: Path) -> None:
        """Bind the log to ``path``; the file is created on the first event."""
        self._path = path

    def _write(self, event: dict[str, Any]) -> None:
        # One short append per line, so a reader polling the file never sees a
        # partial line and lines from different ranks never interleave.
        with self._path.open("a", encoding="utf-8") as events:
            events.write(json.dumps(event, default=str) + "\n")

    def progress(self, progress: int, message: str | None, extra_info: dict[str, Any] | None) -> None:
        """Record a progress update."""
        self._write({"type": "progress", "progress": progress, "message": message, "extra_info": extra_info})

    def completed(self, archive: Path | None = None) -> None:
        """Record that the job finished, optionally attaching its model archive path."""
        event: dict[str, Any] = {"type": "completed"}
        if archive is not None:
            event["archive"] = str(archive)
        self._write(event)

    def failed(self, error: str, *, rank: int) -> None:
        """Record that global rank ``rank`` failed with ``error``."""
        self._write({"type": "failed", "error": error, "rank": rank})


class EventReader:
    """Incrementally read the events an :class:`EventLog` appended, from the launching process."""

    def __init__(self, path: Path) -> None:
        """Start reading ``path`` from its beginning; the file may not exist yet."""
        self._path = path
        self._offset = 0

    def read_new(self) -> list[dict[str, Any]]:
        """Return the events appended since the last call.

        Only complete lines are consumed: a line still being written is left
        for the next call. A line that is not valid JSON is logged and skipped.
        """
        try:
            with self._path.open("rb") as events:
                events.seek(self._offset)
                chunk = events.read()
        except FileNotFoundError:
            return []
        complete, _, _partial = chunk.rpartition(b"\n")
        if not complete and not chunk.endswith(b"\n"):
            return []
        self._offset += len(complete) + 1
        parsed = []
        for line in complete.splitlines():
            try:
                parsed.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("Skipping malformed DDP event line: {!r}", line[:200])
        return parsed


def visible_devices_for(indices: Sequence[int], parent: str | None) -> str:
    """Return the ``CUDA_VISIBLE_DEVICES`` value that exposes exactly ``indices`` to a child process.

    ``indices`` are the indices this process reports (torch's numbering). When
    this process itself runs with ``CUDA_VISIBLE_DEVICES`` set, those indices
    point into that list, so they are mapped through it; its entries may be
    numbers or ``GPU-…``/``MIG-…`` UUIDs and are passed on as is.

    Args:
        indices: The devices the child may use, in the order it should number them.
        parent: This process's ``CUDA_VISIBLE_DEVICES``, or None when unset.

    Returns:
        A comma-separated device list for the child's environment.

    Raises:
        ValueError: If an index is outside the parent's visible devices.

    Example:
        >>> visible_devices_for([0, 2], None)
        '0,2'
        >>> visible_devices_for([0, 1], "4,5,6,7")
        '4,5'
    """
    if parent is None:
        return ",".join(str(index) for index in indices)
    entries = [entry.strip() for entry in parent.split(",") if entry.strip()]
    missing = [index for index in indices if not 0 <= index < len(entries)]
    if missing:
        msg = f"CUDA device {missing[0]} is not among this process's visible devices ({parent!r})"
        raise ValueError(msg)
    return ",".join(entries[index] for index in indices)


def build_torchrun_command(
    entry_module: str,
    job_id: str,
    request_path: Path,
    events_path: Path,
    *,
    nproc: int,
    keep_stop_path: Path | None = None,
) -> list[str]:
    """Return the ``torchrun`` command line that runs ``entry_module`` on ``nproc`` local devices."""
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={nproc}",
        "-m",
        entry_module,
        "--job-id",
        job_id,
        "--request",
        str(request_path),
        "--events",
        str(events_path),
    ]
    if keep_stop_path is not None:
        command.extend(["--keep-stop-file", str(keep_stop_path)])
    return command


def job_processes(job_id: str, *, entry_module: str) -> dict[int, int]:
    """Return ``{pid: process group id}`` for every live process of multi-device job ``job_id``.

    ``torchrun`` starts each rank in a session of its own, so a job spans one
    process group per rank besides ``torchrun``'s. What they all share, forked
    dataloader workers included, is the ``<entry_module> --job-id <job_id>``
    command line, and the job id is a UUID no other process carries.

    Returns an empty dict on platforms without ``/proc`` (callers fall back to
    signaling ``torchrun``'s process group / process directly).
    """
    if not _PROC_ROOT.is_dir():
        return {}
    marker, job = entry_module.encode(), job_id.encode()
    found: dict[int, int] = {}
    for proc in _PROC_ROOT.glob("[0-9]*"):
        try:
            argv = (proc / "cmdline").read_bytes().split(b"\0")
            if marker not in argv or job not in argv:
                continue
            stat = (proc / "stat").read_text(encoding="utf-8")
            found[int(proc.name)] = int(stat.rsplit(")", 1)[1].split()[2])
        except (OSError, IndexError, ValueError):
            continue
    found.pop(os.getpid(), None)
    return found


def kill_job(job_id: str, *, entry_module: str) -> bool:
    """SIGKILL every process of multi-device job ``job_id``; return whether there were any.

    Groups led by one of the job's processes are killed whole, so a rank's
    children go with it even when their command line differs.
    """
    processes = job_processes(job_id, entry_module=entry_module)
    kill_sig = getattr(signal, "SIGKILL", signal.SIGTERM)
    if hasattr(os, "killpg"):
        for pgid in set(processes.values()) & processes.keys():
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(pgid, kill_sig)
    for pid in processes:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.kill(pid, kill_sig)
    return bool(processes)


def _signal_process_tree(process: asyncio.subprocess.Process, sig: int) -> None:
    """Send ``sig`` to ``process``'s process group where supported, falling back to the process."""
    if hasattr(os, "killpg"):
        try:
            os.killpg(process.pid, sig)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        if sig == getattr(signal, "SIGKILL", -1):
            process.kill()
        else:
            process.terminate()


async def terminate_job(
    process: asyncio.subprocess.Process,
    job_id: str,
    *,
    entry_module: str,
    grace_s: float = DDP_TERMINATE_GRACE_S,
    poll_s: float = DDP_POLL_S,
) -> None:
    """Stop multi-device job ``job_id``: ``torchrun``, every rank, and their dataloader workers.

    ``torchrun`` gets SIGTERM and passes it on to each rank's session; whatever
    is left of the job after ``grace_s`` gets SIGKILL. ``torchrun`` exiting is
    not enough: a rank it failed to stop, or that outlived it, would keep its
    GPU after the job's reservation is released.
    """
    if process.returncode is None:
        _signal_process_tree(process, signal.SIGTERM)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + grace_s
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(process.wait(), grace_s)
    # Nothing signals when the last rank exits, so poll.
    while job_processes(job_id, entry_module=entry_module) and loop.time() < deadline:  # noqa: ASYNC110
        await asyncio.sleep(poll_s)
    killed = kill_job(job_id, entry_module=entry_module)
    if process.returncode is None:
        # Fallback for platforms without /proc where job_processes() cannot enumerate ranks.
        _signal_process_tree(process, getattr(signal, "SIGKILL", signal.SIGTERM))
        killed = True
    if killed:
        logger.warning("Multi-device job {} did not exit within {}s of SIGTERM; killed it", job_id, grace_s)
    await process.wait()


def reap_orphaned_ddp_jobs(
    ddp_dir: Path,
    *,
    entry_module: str,
    on_reap: Callable[[str], None] | None = None,
) -> list[str]:
    """Stop multi-device jobs a previous process left running, and remove their job directories.

    A multi-device job runs in a session of its own, so it outlives a crashed
    parent process. Left alone it would hold every GPU until it finished, for a
    result nobody collects. Each job's directory only exists while the job runs,
    so any directory found under ``ddp_dir`` at startup is an orphan.
    """
    if not ddp_dir.is_dir():
        return []
    reaped: list[str] = []
    for job_dir in ddp_dir.iterdir():
        if not job_dir.is_dir():
            continue
        job_id = job_dir.name
        if kill_job(job_id, entry_module=entry_module):
            logger.warning("Killed multi-device job {} left running by a previous process", job_id)
        shutil.rmtree(job_dir, ignore_errors=True)
        if on_reap is not None:
            on_reap(job_id)
        reaped.append(job_id)
    return reaped


async def _forward_stderr(stream: asyncio.StreamReader) -> None:
    """Drain a child's stderr into loguru so tracebacks appear in the active job log."""
    while raw := await stream.readline():
        line = raw.decode("utf-8", errors="replace").rstrip()
        if line:
            logger.warning("{}", line)


async def _drain_stderr(stderr_task: asyncio.Task[None] | None) -> None:
    """Wait briefly for stderr forwarding to flush, canceling it if it lingers."""
    if stderr_task is None:
        return
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(stderr_task, timeout=2.0)
    if not stderr_task.done():
        stderr_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await stderr_task


def _prepare_keep_stop(keep_stop_path: Path | None, should_keep_checkpoints: Callable[[], bool]) -> bool:
    """Reset any stale keep-stop sentinel and touch it upfront if keep was already requested."""
    if keep_stop_path is None:
        return False
    keep_stop_path.unlink(missing_ok=True)
    if should_keep_checkpoints():
        keep_stop_path.touch()
        return True
    return False


@dataclass(frozen=True)
class DdpRunConfig:
    """Process configuration for one ``torchrun`` multi-device job."""

    job_id: str
    entry_module: str
    command: list[str]
    events_path: Path
    env: dict[str, str]
    keep_stop_path: Path | None = None
    poll_s: float = DDP_POLL_S
    grace_s: float = DDP_TERMINATE_GRACE_S
    forward_stderr: bool = False


async def run_ddp_subprocess(
    config: DdpRunConfig,
    *,
    report: Callable[[int, str | None, dict[str, Any] | None], None],
    should_stop: Callable[[], bool],
    canceled_error: type[Exception],
    should_keep_checkpoints: Callable[[], bool] = _never,
) -> dict[str, Any]:
    """Launch a ``torchrun`` subprocess, mirror its events, and enforce cleanup on exit or cancel.

    Discard cancellation (``should_stop``) always takes precedence and terminates
    ``torchrun`` and every rank. Keeping checkpoints (``should_keep_checkpoints``)
    instead touches ``config.keep_stop_path`` so every rank can agree on a
    stopping step and finalize checkpoints before exiting cleanly.

    Returns:
        The ``completed`` event dictionary emitted by rank 0.

    Raises:
        canceled_error: When ``should_stop()`` triggers cancellation.
        RuntimeError: When any rank reports failure or ``torchrun`` exits without completing.
    """
    process: asyncio.subprocess.Process | None = None
    stderr_task: asyncio.Task[None] | None = None
    completed: dict[str, Any] | None = None
    error: str | None = None

    def handle(new_events: list[dict[str, Any]]) -> None:
        nonlocal completed, error
        for event in new_events:
            event_type = event.get("type")
            if event_type == "progress":
                report(event.get("progress", 0), event.get("message"), event.get("extra_info"))
            elif event_type == "completed":
                completed = event
            elif event_type == "failed" and error is None:
                # The first failure is the cause; later ones are ranks torn down after it.
                rank, reason = event.get("rank"), event.get("error")
                error = f"GPU rank {rank}: {reason}" if rank not in {None, 0} else reason

    keep_signaled = _prepare_keep_stop(config.keep_stop_path, should_keep_checkpoints)

    try:
        process = await asyncio.create_subprocess_exec(
            *config.command,
            env=config.env,
            start_new_session=True,
            stderr=asyncio.subprocess.PIPE if config.forward_stderr else None,
        )
        if config.forward_stderr and process.stderr is not None:
            stderr_task = asyncio.create_task(_forward_stderr(process.stderr))
        events = EventReader(config.events_path)

        while process.returncode is None:
            if should_stop():
                await terminate_job(
                    process,
                    config.job_id,
                    entry_module=config.entry_module,
                    grace_s=config.grace_s,
                    poll_s=config.poll_s,
                )
                raise canceled_error("Training canceled")
            if not keep_signaled and config.keep_stop_path is not None and should_keep_checkpoints():
                config.keep_stop_path.touch()
                keep_signaled = True
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(process.wait(), config.poll_s)
            handle(events.read_new())
        handle(events.read_new())
        if should_stop():
            raise canceled_error("Training canceled")
        if process.returncode == 0 and completed is not None:
            return completed
        msg = error or f"Multi-device training exited with code {process.returncode}"
        raise RuntimeError(msg)
    finally:
        # Also stops ranks that outlived torchrun.
        if process is not None:
            await terminate_job(
                process,
                config.job_id,
                entry_module=config.entry_module,
                grace_s=config.grace_s,
                poll_s=config.poll_s,
            )
        await _drain_stderr(stderr_task)
