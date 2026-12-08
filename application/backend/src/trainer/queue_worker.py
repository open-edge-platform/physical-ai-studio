# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Background queue worker that dispatches training jobs.

A single asyncio loop polls the store for queued jobs and reserves each GPU for
one job. Parallel training runs in separate processes so process-global state
(including HF_TOKEN) cannot leak between jobs. A multi-device job reserves the
GPUs it trains on (or every GPU) and runs as its own ``torchrun`` process group
(see :mod:`trainer.ddp_entry`).
"""

from __future__ import annotations

import asyncio
import contextlib
import multiprocessing as mp
import os
import shutil
import signal
from pathlib import Path
from queue import Empty
from typing import Any

from loguru import logger

from trainer import ddp_entry
from trainer.devices import get_training_devices, gpu_busy, visible_devices_for
from trainer.runner import JobCanceledError, TrainerRunner
from trainer.schemas import SubmitJobRequest, TrainerJobStatus
from trainer.settings import get_settings
from trainer.store import JobStore

_DDP_POLL_S = 0.5
"""How often a running multi-device job's events file is polled."""

_DDP_TERMINATE_GRACE_S = 30.0
"""How long a canceled multi-device job gets to exit after SIGTERM before SIGKILL."""


DeviceSet = frozenset[tuple[str, int]]
"""The ``(device_type, index)`` GPUs a running or queued job holds."""


def _job_devices(request: SubmitJobRequest | None) -> DeviceSet | None:
    """Return the GPUs a job trains on, or None when it may use (or uses) every device."""
    if request is None or request.spec.all_devices or request.spec.device_type not in {"cuda", "xpu"}:
        return None
    if request.spec.device_indices is not None:
        return frozenset((request.spec.device_type, index) for index in request.spec.device_indices)
    return frozenset({(request.spec.device_type, request.spec.device_index or 0)})


def _overlaps(first: DeviceSet | None, second: DeviceSet | None) -> bool:
    """Whether two jobs would share a GPU; None (the whole trainer) overlaps everything."""
    return first is None or second is None or not first.isdisjoint(second)


def _describe(devices: DeviceSet) -> str:
    """Name a set of GPUs for a queue message, e.g. ``CUDA 0, 2, 3``."""
    by_type: dict[str, list[int]] = {}
    for device_type, index in sorted(devices):
        by_type.setdefault(device_type, []).append(index)
    return " and ".join(
        f"{device_type.upper()} {', '.join(str(index) for index in indices)}"
        for device_type, indices in by_type.items()
    )


def _ddp_launch(request: SubmitJobRequest) -> tuple[int, dict[str, str]]:
    """Return the process count and environment for a multi-device job's ``torchrun``.

    An ``all_devices`` job gets one process per CUDA device. A ``device_indices``
    job gets one per chosen device, and ``CUDA_VISIBLE_DEVICES`` hides the rest.

    Raises:
        RuntimeError: If the trainer reports no CUDA device, or not every
            chosen one.
    """
    reported = sorted(
        device.index for device in get_training_devices() if device.type == "cuda" and device.index is not None
    )
    env = dict(os.environ)
    indices = request.spec.device_indices
    if indices is None:
        if not reported:
            msg = "Multi-device training needs CUDA devices, but the trainer reports none"
            raise RuntimeError(msg)
        return len(reported), env
    missing = [index for index in indices if index not in reported]
    if missing:
        msg = (
            f"The trainer has no CUDA device {', '.join(str(index) for index in missing)} "
            f"(it reports {', '.join(str(index) for index in reported) or 'none'})"
        )
        raise RuntimeError(msg)
    try:
        env["CUDA_VISIBLE_DEVICES"] = visible_devices_for(indices, os.environ.get("CUDA_VISIBLE_DEVICES"))
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    return len(indices), env


def _job_processes(job_id: str) -> dict[int, int]:
    """Return ``{pid: process group id}`` for every live process of multi-device job ``job_id``.

    ``torchrun`` starts each rank in a session of its own, so a job spans one
    process group per rank besides ``torchrun``'s. What they all share, forked
    dataloader workers included, is the ``trainer.ddp_entry --job-id`` command
    line, and the job id is a UUID no other process carries.
    """
    marker, job = b"trainer.ddp_entry", job_id.encode()
    found: dict[int, int] = {}
    for proc in Path("/proc").glob("[0-9]*"):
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


def _kill_job(job_id: str) -> bool:
    """SIGKILL every process of multi-device job ``job_id``; return whether there were any.

    Groups led by one of the job's processes are killed whole, so a rank's
    children go with it even when their command line differs.
    """
    processes = _job_processes(job_id)
    for pgid in set(processes.values()) & processes.keys():
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signal.SIGKILL)
    for pid in processes:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGKILL)
    return bool(processes)


async def _terminate_job(process: asyncio.subprocess.Process, job_id: str, grace_s: float) -> None:
    """Stop multi-device job ``job_id``: ``torchrun``, every rank, and their dataloader workers.

    ``torchrun`` gets SIGTERM and passes it on to each rank's session; whatever
    is left of the job after ``grace_s`` gets SIGKILL. ``torchrun`` exiting is
    not enough: a rank it failed to stop, or that outlived it, would keep its
    GPU after the job's reservation is released.
    """
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + grace_s
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(process.wait(), grace_s)
    # Nothing signals when the last rank exits, so poll.
    while _job_processes(job_id) and loop.time() < deadline:  # noqa: ASYNC110
        await asyncio.sleep(_DDP_POLL_S)
    if _kill_job(job_id):
        logger.warning("Multi-device job {} did not exit within {}s of SIGTERM; killed it", job_id, grace_s)
    await process.wait()


def _train_in_process(job_id: str, request: SubmitJobRequest, updates: Any, stop: Any, keep: Any) -> None:
    """Run one job in an isolated process; communicate progress over a queue."""
    try:
        archive = TrainerRunner().run(
            job_id,
            request,
            should_stop=stop.is_set,
            should_keep_checkpoints=keep.is_set,
            report=lambda progress, message, info: updates.put(("progress", progress, message, info)),
        )
        updates.put(("completed", str(archive)))
    except JobCanceledError:
        updates.put(("canceled",))
    except Exception as exc:
        logger.exception("Training job failed: {}", exc)
        updates.put(("failed", str(exc)))


class QueueManager:
    """Owns the job store and drives the dispatch loop."""

    def __init__(self) -> None:
        """Build the store, runner, and concurrency primitives."""
        settings = get_settings()
        self.store = JobStore(settings.db_path)
        self._runner = TrainerRunner()
        self._max_concurrent_jobs = settings.max_concurrent_jobs
        self._ddp_dir = settings.storage_dir / "ddp"
        self._cancel_requested: set[str] = set()
        self._keep_requested: set[str] = set()
        self._active: dict[str, asyncio.Task] = {}
        self._active_devices: dict[str, DeviceSet | None] = {}
        self._stopped = asyncio.Event()
        self._loop_task: asyncio.Task | None = None

    async def start(self) -> None:
        """Reset orphaned jobs and begin dispatching."""
        self._reap_orphaned_ddp_jobs()
        self.store.reset_orphans()
        self._loop_task = asyncio.create_task(self._dispatch_loop())
        logger.info("Queue manager started")

    async def shutdown(self) -> None:
        """Stop dispatching and let in-flight jobs unwind."""
        self._stopped.set()
        if self._loop_task is not None:
            self._loop_task.cancel()
            await asyncio.gather(self._loop_task, return_exceptions=True)
        for job_id in list(self._active):
            self._cancel_requested.add(job_id)
        await asyncio.gather(*self._active.values(), return_exceptions=True)
        logger.info("Queue manager stopped")

    def _reap_orphaned_ddp_jobs(self) -> None:
        """Stop multi-device jobs a previous trainer process left running, and remove their files.

        A multi-device job runs in a session of its own (see :meth:`_run_ddp`),
        so it outlives a trainer process that dies without the container
        stopping. Left alone it would hold every GPU until it finished, for a
        result nobody collects. Its job directory only exists until
        :meth:`_run_ddp` returns, so any directory found here is an orphan.
        """
        if not self._ddp_dir.is_dir():
            return
        for job_dir in self._ddp_dir.iterdir():
            if not job_dir.is_dir():
                continue
            job_id = job_dir.name
            if _kill_job(job_id):
                logger.warning("Killed multi-device job {} left running by a previous trainer process", job_id)
            shutil.rmtree(job_dir, ignore_errors=True)
            self._runner.cleanup_uploaded_dataset(job_id)
            self._runner.cleanup_job_outputs(job_id)

    def request_cancel(self, job_id: str) -> None:
        """Flag a job for cooperative cancellation."""
        self._cancel_requested.add(job_id)
        state = self.store.get(job_id)
        # A job not yet dispatched (queued, or still awaiting its dataset) is
        # canceled directly since no worker will observe the flag, and its
        # cached HF token (if any) will never be consumed by `_run_job`.
        if state is not None and state.status in {TrainerJobStatus.QUEUED, TrainerJobStatus.AWAITING_DATASET}:
            self.store.update(job_id, status=TrainerJobStatus.CANCELED, message="Canceled before start")
            self.store.discard_secret(job_id)
            self._keep_requested.discard(job_id)

    def request_stop_and_keep(self, job_id: str) -> None:
        """Stop after training has made progress, even if the job is still queued."""
        self._keep_requested.add(job_id)

    def _next_runnable(self) -> tuple[str, DeviceSet | None] | None:
        # Scan the small queue; index by device if queued job counts grow.
        next_job = None
        for job_id in self.store.queued():
            request = self.store.get_request(job_id)
            # Legacy auto-selection may use any GPU, and an all-device job uses
            # every GPU: both reserve the entire trainer. Other jobs hold a set
            # of GPUs and may run alongside any job whose set is disjoint.
            devices = _job_devices(request)
            all_devices = request is not None and request.spec.all_devices
            reserved = (devices is None and bool(self._active)) or any(
                _overlaps(active_devices, devices) for active_devices in self._active_devices.values()
            )
            # Unknown telemetry is not treated as busy; older setups still work.
            busy = reserved or (
                any(gpu_busy(*device) for device in sorted(devices))
                if devices is not None
                else any(gpu.busy for gpu in get_training_devices())
            )
            message = (
                "Waiting for all GPUs to become available"
                if busy and all_devices
                else f"Waiting for {_describe(devices)} to become available"
                if busy and devices is not None
                else "Waiting for a training slot to become available"
                if busy and reserved
                else "Waiting for a GPU to become available"
                if busy
                else "Queued"
            )
            state = self.store.get(job_id)
            if state is not None and state.status == TrainerJobStatus.QUEUED and state.message != message:
                self.store.update(job_id, message=message)
            if not busy and next_job is None:
                next_job = job_id, devices
        return next_job

    async def _dispatch_loop(self) -> None:
        while not self._stopped.is_set():
            while len(self._active) < self._max_concurrent_jobs:
                next_job = self._next_runnable()
                if next_job is None:
                    break
                job_id, devices = next_job
                state = self.store.get(job_id)
                if state is None or state.status != TrainerJobStatus.QUEUED:
                    continue
                self.store.update(job_id, status=TrainerJobStatus.RUNNING, progress=0, message="Starting")
                task = asyncio.create_task(self._run_job(job_id))
                self._active[job_id] = task
                self._active_devices[job_id] = devices
            # Keep queued-job reasons current even when all training slots are occupied.
            if len(self._active) >= self._max_concurrent_jobs:
                self._next_runnable()
            await asyncio.sleep(0.5)

    async def _run_job(self, job_id: str) -> None:
        try:
            request = self.store.get_request(job_id)
            if request is None:
                self.store.update(job_id, status=TrainerJobStatus.FAILED, message="Missing job request")
                return

            # The HF token was never persisted with the request (see
            # `trainer.schemas.SubmitJobRequest.hf_token`); re-attach the
            # in-memory copy stashed at submission time before training runs.
            request.spec.run_options.hf_token = self.store.take_secret(job_id)

            def _report(progress: int, message: str | None, extra_info: dict | None) -> None:
                self.store.update(job_id, progress=progress, message=message, extra_info=extra_info)

            def _should_stop() -> bool:
                return job_id in self._cancel_requested or self._stopped.is_set()

            def _should_keep_checkpoints() -> bool:
                return job_id in self._keep_requested

            if request.spec.is_multi_device:
                archive_path = await self._run_ddp(job_id, request, _report, _should_stop, _should_keep_checkpoints)
            elif self._max_concurrent_jobs == 1:
                archive_path = await asyncio.to_thread(
                    self._runner.run,
                    job_id,
                    request,
                    should_stop=_should_stop,
                    should_keep_checkpoints=_should_keep_checkpoints,
                    report=_report,
                )
            else:
                archive_path = await self._run_isolated(
                    job_id, request, _report, _should_stop, _should_keep_checkpoints
                )
            if job_id in self._cancel_requested:
                self.store.update(job_id, status=TrainerJobStatus.CANCELED, message="Canceled")
            else:
                self.store.update(
                    job_id,
                    status=TrainerJobStatus.COMPLETED,
                    progress=100,
                    message="Training finished",
                    artifact=str(archive_path),
                )
        except JobCanceledError:
            logger.info("Training job canceled")
            self.store.update(job_id, status=TrainerJobStatus.CANCELED, message="Canceled")
        except Exception as exc:  # surface any training failure as a FAILED job, never crash the loop
            logger.exception("Training job failed: {}", exc)
            status = TrainerJobStatus.CANCELED if job_id in self._cancel_requested else TrainerJobStatus.FAILED
            self.store.update(job_id, status=status, message=f"Training failed: {exc}")
        finally:
            self._cancel_requested.discard(job_id)
            self._keep_requested.discard(job_id)
            self._active.pop(job_id, None)
            self._active_devices.pop(job_id, None)
            self._cleanup_if_not_completed(job_id)

    async def _run_isolated(
        self, job_id: str, request: SubmitJobRequest, report: Any, should_stop: Any, should_keep_checkpoints: Any
    ) -> Path:
        context = mp.get_context("spawn")
        updates = context.Queue()
        stop = context.Event()
        keep = context.Event()
        process = context.Process(target=_train_in_process, args=(job_id, request, updates, stop, keep))
        process.start()
        try:
            while True:
                if should_stop():
                    stop.set()
                if should_keep_checkpoints():
                    keep.set()
                try:
                    message = await asyncio.to_thread(updates.get, True, 0.2)
                except Empty:
                    if not process.is_alive():
                        raise RuntimeError(f"Trainer process exited unexpectedly ({process.exitcode})")
                    continue
                if message[0] == "progress":
                    report(message[1], message[2], message[3])
                elif message[0] == "completed":
                    return Path(message[1])
                elif message[0] == "canceled":
                    raise JobCanceledError("Training canceled")
                else:
                    raise RuntimeError(message[1])
        finally:
            stop.set()
            await asyncio.to_thread(process.join)
            updates.close()
            updates.join_thread()

    @staticmethod
    def _prepare_ddp_job_dir(
        job_dir: Path, request: SubmitJobRequest, env: dict[str, str], *, keep_requested: bool
    ) -> tuple[Path, Path, Path]:
        """Create a DDP job's control directory, serialized request, and child HF token."""
        job_dir.mkdir(parents=True, exist_ok=True)
        request_path, events_path, keep_stop_path = (
            job_dir / "request.json",
            job_dir / "events.jsonl",
            job_dir / "keep_stop",
        )
        request_path.write_text(
            request.model_dump_json(exclude={"spec": {"run_options": {"hf_token"}}}), encoding="utf-8"
        )
        events_path.unlink(missing_ok=True)
        keep_stop_path.unlink(missing_ok=True)
        if keep_requested:
            keep_stop_path.touch()
        if request.spec.run_options.hf_token is not None:
            env["HF_TOKEN"] = request.spec.run_options.hf_token.get_secret_value()
        return request_path, events_path, keep_stop_path

    async def _run_ddp(
        self,
        job_id: str,
        request: SubmitJobRequest,
        report: Any,
        should_stop: Any,
        should_keep_checkpoints: Any = lambda: False,
    ) -> Path:
        """Run a multi-device job as a ``torchrun`` process group and mirror its events.

        See :mod:`trainer.ddp_entry` for why DDP cannot run in this process or
        in an ``mp`` child. The request goes to the job's DDP directory without
        its HF token, which travels in the child's environment instead. Every
        rank may record a failure; the first one is the job's failure message.
        Discard cancellation stops torchrun and every rank; keeping checkpoints
        signals a coordinated cooperative stop via a sentinel file.

        An ``all_devices`` job trains on every CUDA device. A ``device_indices``
        job starts one process per chosen device, and ``CUDA_VISIBLE_DEVICES``
        makes only those devices visible to it.

        Raises:
            JobCanceledError: If cancellation was requested.
            RuntimeError: If the trainer lacks the CUDA devices the job needs,
                or the job fails.
        """
        job_dir = self._ddp_dir / job_id
        process: asyncio.subprocess.Process | None = None
        archive: Path | None = None
        error: str | None = None

        def handle(new_events: list[dict[str, Any]]) -> None:
            nonlocal archive, error
            for event in new_events:
                if event.get("type") == "progress":
                    report(event.get("progress", 0), event.get("message"), event.get("extra_info"))
                elif event.get("type") == "completed":
                    archive = Path(event["archive"])
                elif event.get("type") == "failed" and error is None:
                    # The first failure is the cause; later ones are ranks torn down after it.
                    rank, reason = event.get("rank"), event.get("error")
                    error = f"GPU rank {rank}: {reason}" if rank not in {None, 0} else reason

        try:
            nproc, env = _ddp_launch(request)
            keep_signaled = should_keep_checkpoints()
            request_path, events_path, keep_stop_path = self._prepare_ddp_job_dir(
                job_dir, request, env, keep_requested=keep_signaled
            )
            command = ddp_entry.build_command(
                job_id, request_path, events_path, nproc=nproc, keep_stop_path=keep_stop_path
            )
            logger.info(
                "Starting multi-device job on {} CUDA devices{}",
                nproc,
                f" (CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']})"
                if request.spec.device_indices is not None
                else "",
            )
            process = await asyncio.create_subprocess_exec(*command, env=env, start_new_session=True)
            events = ddp_entry.EventReader(events_path)

            while process.returncode is None:
                if should_stop():
                    await _terminate_job(process, job_id, _DDP_TERMINATE_GRACE_S)
                    raise JobCanceledError("Training canceled")
                if not keep_signaled and should_keep_checkpoints():
                    keep_stop_path.touch()
                    keep_signaled = True
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(process.wait(), _DDP_POLL_S)
                handle(events.read_new())
            handle(events.read_new())
            if process.returncode == 0 and archive is not None:
                return archive
            msg = error or f"Multi-device training exited with code {process.returncode}"
            raise RuntimeError(msg)
        finally:
            # Also stops ranks that outlived torchrun.
            if process is not None:
                await _terminate_job(process, job_id, _DDP_TERMINATE_GRACE_S)
            shutil.rmtree(job_dir, ignore_errors=True)
            # Rank 0 normally removes it; a killed or failed rank 0 may not have.
            self._runner.cleanup_uploaded_dataset(job_id)

    def _cleanup_if_not_completed(self, job_id: str) -> None:
        """Remove any leftover model/cache output for a job that didn't complete.

        A COMPLETED job's archive and model directory are kept until the studio
        backend explicitly deletes them after downloading the artifact (see
        the ``DELETE /jobs/{id}`` endpoint); every other terminal outcome has
        nothing worth keeping.
        """
        state = self.store.get(job_id)
        if state is not None and state.status != TrainerJobStatus.COMPLETED:
            self._runner.cleanup_job_outputs(job_id)
