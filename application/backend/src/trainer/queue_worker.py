# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Background queue worker that dispatches training jobs.

A single asyncio loop polls the store for queued jobs and reserves each GPU for
one job. Parallel training runs in separate processes so process-global state
(including HF_TOKEN) cannot leak between jobs.
"""

from __future__ import annotations

import asyncio
import multiprocessing as mp
from pathlib import Path
from queue import Empty
from typing import Any

from loguru import logger

from trainer.devices import get_training_devices, gpu_busy
from trainer.runner import JobCanceledError, TrainerRunner
from trainer.schemas import SubmitJobRequest, TrainerJobStatus
from trainer.settings import get_settings
from trainer.store import JobStore

DeviceReservation = tuple[str, int | tuple[int, ...]]


def _device_reservation(
    device_type: str | None,
    device_index: int | list[int] | None,
) -> DeviceReservation | None:
    """Normalize a device selection into a hashable queue reservation."""
    if device_type not in {"cuda", "xpu"}:
        return None
    if isinstance(device_index, list):
        return device_type, tuple(device_index)
    return device_type, device_index or 0


def _reservation_indices(reservation: DeviceReservation) -> tuple[int, ...]:
    """Return every physical index covered by a device reservation."""
    _, index = reservation
    return index if isinstance(index, tuple) else (index,)


def _reservations_overlap(left: DeviceReservation | None, right: DeviceReservation | None) -> bool:
    """Return whether two jobs claim the same device or all-device slot."""
    if left is None or right is None:
        return True
    if left[0] != right[0]:
        return False
    return bool(set(_reservation_indices(left)) & set(_reservation_indices(right)))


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
        self._cancel_requested: set[str] = set()
        self._keep_requested: set[str] = set()
        self._active: dict[str, asyncio.Task] = {}
        self._active_devices: dict[str, DeviceReservation | None] = {}
        self._stopped = asyncio.Event()
        self._loop_task: asyncio.Task | None = None

    async def start(self) -> None:
        """Reset orphaned jobs and begin dispatching."""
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

    def _next_runnable(self) -> tuple[str, DeviceReservation | None] | None:
        # Scan the small queue; index by device if queued job counts grow.
        next_job = None
        for job_id in self.store.queued():
            request = self.store.get_request(job_id)
            # Legacy auto-selection may use any GPU: reserve the entire trainer.
            reservation = (
                _device_reservation(request.spec.device_type, request.spec.device_index)
                if request is not None
                else None
            )
            reserved = (reservation is None and bool(self._active)) or any(
                _reservations_overlap(active_reservation, reservation)
                for active_reservation in self._active_devices.values()
            )
            # Unknown telemetry is not treated as busy; older setups still work.
            busy = reserved or (
                any(gpu_busy(reservation[0], index) for index in _reservation_indices(reservation))
                if reservation is not None
                else any(device.busy for device in get_training_devices())
            )
            indices = (
                ", ".join(str(index) for index in _reservation_indices(reservation)) if reservation is not None else ""
            )
            message = (
                f"Waiting for {reservation[0].upper()} {indices} to become available"
                if busy and reservation is not None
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
                next_job = job_id, reservation
        return next_job

    async def _dispatch_loop(self) -> None:
        while not self._stopped.is_set():
            while len(self._active) < self._max_concurrent_jobs:
                next_job = self._next_runnable()
                if next_job is None:
                    break
                job_id, reservation = next_job
                state = self.store.get(job_id)
                if state is None or state.status != TrainerJobStatus.QUEUED:
                    continue
                self.store.update(job_id, status=TrainerJobStatus.RUNNING, progress=0, message="Starting")
                task = asyncio.create_task(self._run_job(job_id))
                self._active[job_id] = task
                self._active_devices[job_id] = reservation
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

            request.spec.run_options.hf_token = self.store.take_secret(job_id, "hf_token")
            request.spec.run_options.wandb_api_key = self.store.take_secret(job_id, "wandb_api_key")

            def _report(progress: int, message: str | None, extra_info: dict | None) -> None:
                self.store.update(job_id, progress=progress, message=message, extra_info=extra_info)

            def _should_stop() -> bool:
                return job_id in self._cancel_requested or self._stopped.is_set()

            def _should_keep_checkpoints() -> bool:
                return job_id in self._keep_requested

            if self._max_concurrent_jobs == 1:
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
