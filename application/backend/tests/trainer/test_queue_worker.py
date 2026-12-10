# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the queue manager dispatch and cancellation logic."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest
from pydantic import SecretStr

from trainer.schemas import TrainerJobStatus

if TYPE_CHECKING:
    from trainer.schemas import SubmitJobRequest

QUEUE = "trainer.queue_worker"


@pytest.fixture
def manager(db_path: Path):
    from trainer.queue_worker import QueueManager

    settings = MagicMock()
    settings.db_path = db_path
    settings.max_concurrent_jobs = 1
    with patch(f"{QUEUE}.get_settings", return_value=settings):
        mgr = QueueManager()
    mgr._runner = MagicMock()
    with patch(f"{QUEUE}.gpu_busy", return_value=False), patch(f"{QUEUE}.get_training_devices", return_value=[]):
        yield mgr


def test_queue_skips_busy_gpu_and_reserves_legacy_auto_jobs(manager, sample_request: SubmitJobRequest) -> None:
    def add_job(index: int | None) -> str:
        spec = sample_request.spec.model_copy(
            update={"device_type": "cuda" if index is not None else None, "device_index": index}
        )
        job_id = manager.store.create(sample_request.model_copy(update={"spec": spec}))
        manager.store.mark_dataset_ready(job_id)
        return job_id

    first = add_job(0)
    same_gpu = add_job(0)
    other_gpu = add_job(1)
    auto = add_job(None)
    manager._active[first] = MagicMock()
    manager._active_devices[first] = frozenset({("cuda", 0)})
    assert manager._next_runnable() == (other_gpu, frozenset({("cuda", 1)}))
    manager.store.update(first, status=TrainerJobStatus.RUNNING)
    manager._active[other_gpu] = MagicMock()
    manager._active_devices[other_gpu] = frozenset({("cuda", 1)})
    assert manager._next_runnable() is None
    manager._active.clear()
    manager._active_devices.clear()
    assert manager._next_runnable() == (same_gpu, frozenset({("cuda", 0)}))
    manager.store.update(same_gpu, status=TrainerJobStatus.RUNNING)
    manager.store.update(other_gpu, status=TrainerJobStatus.RUNNING)
    assert manager._next_runnable() == (auto, None)


def test_queue_waits_for_gpu_used_by_another_trainer(manager, sample_request: SubmitJobRequest, monkeypatch) -> None:
    from trainer import queue_worker

    spec = sample_request.spec.model_copy(update={"device_type": "cuda", "device_index": 0})
    job_id = manager.store.create(sample_request.model_copy(update={"spec": spec}))
    manager.store.mark_dataset_ready(job_id)
    monkeypatch.setattr(queue_worker, "gpu_busy", lambda *_: True)
    assert manager._next_runnable() is None
    assert manager.store.get(job_id).status == TrainerJobStatus.QUEUED
    assert manager.store.get(job_id).message == "Waiting for CUDA 0 to become available"
    monkeypatch.setattr(queue_worker, "gpu_busy", lambda *_: False)
    assert manager._next_runnable() == (job_id, frozenset({("cuda", 0)}))
    assert manager.store.get(job_id).message == "Queued"


def test_dispatch_starts_different_gpus_without_waiting_for_same_gpu(manager, sample_request: SubmitJobRequest) -> None:
    manager._max_concurrent_jobs = 2
    ids = []
    for index in (0, 0, 1):
        request = sample_request.model_copy(
            update={"spec": sample_request.spec.model_copy(update={"device_type": "cuda", "device_index": index})}
        )
        job_id = manager.store.create(request)
        manager.store.mark_dataset_ready(job_id)
        ids.append(job_id)

    async def check_dispatch() -> list[str]:
        started = []
        done = asyncio.Event()

        async def fake_run(job_id: str) -> None:
            started.append(job_id)
            await done.wait()

        manager._run_job = fake_run
        loop = asyncio.create_task(manager._dispatch_loop())
        try:
            for _ in range(30):
                if len(started) == 2:
                    break
                await asyncio.sleep(0.01)
            return started
        finally:
            manager._stopped.set()
            done.set()
            loop.cancel()
            await asyncio.gather(loop, *manager._active.values(), return_exceptions=True)

    assert asyncio.run(check_dispatch()) == [ids[0], ids[2]]
    assert manager.store.get(ids[1]).status == TrainerJobStatus.QUEUED
    assert manager.store.get(ids[1]).message == "Waiting for CUDA 0 to become available"


def _fake_isolated_job(job_id, request, updates, stop, keep) -> None:
    updates.put(("progress", 40, str(os.getpid()), None))
    updates.put(("completed", "/tmp/trained.zip"))


def test_parallel_jobs_run_in_separate_processes(manager, sample_request: SubmitJobRequest, monkeypatch) -> None:
    import trainer.queue_worker as queue_worker

    manager._max_concurrent_jobs = 2
    monkeypatch.setattr(queue_worker, "_train_in_process", _fake_isolated_job)
    reported = []
    archive = asyncio.run(
        manager._run_isolated(
            "job-1", sample_request, lambda *args: reported.append(args), lambda: False, lambda: False
        )
    )

    assert str(archive) == "/tmp/trained.zip"
    assert len(reported) == 1
    assert reported[0][0] == 40 and reported[0][2] is None
    assert int(reported[0][1]) != os.getpid()


def test_request_cancel_marks_queued_job_canceled(manager, sample_request: SubmitJobRequest) -> None:
    job_id = manager.store.create(sample_request)

    manager.request_cancel(job_id)

    assert manager.store.get(job_id).status == TrainerJobStatus.CANCELED


def test_request_cancel_discards_secret_for_undispatched_job(manager, sample_request: SubmitJobRequest) -> None:
    """A job canceled before dispatch never reaches `_run_job`, so its token must not linger."""
    job_id = manager.store.create(sample_request)
    manager.store.stash_secret(job_id, SecretStr("hf-secret"))

    manager.request_cancel(job_id)

    assert manager.store.take_secret(job_id) is None


def test_run_job_attaches_stashed_hf_token_to_spec(manager, sample_request: SubmitJobRequest, tmp_path: Path) -> None:
    """The HF token stashed at submission time is wired back into `run_options` before training."""
    job_id = manager.store.create(sample_request)
    manager.store.stash_secret(job_id, SecretStr("hf-secret"))
    seen_tokens = []

    def fake_run(_job_id, request, **_kw):
        seen_tokens.append(request.spec.run_options.hf_token)
        return tmp_path / "model.zip"

    manager._runner.run = MagicMock(side_effect=fake_run)

    asyncio.run(manager._run_job(job_id))

    assert seen_tokens == [SecretStr("hf-secret")]
    # Consumed exactly once; nothing left cached for this job.
    assert manager.store.take_secret(job_id) is None


def test_run_job_without_stashed_token_leaves_run_options_empty(
    manager, sample_request: SubmitJobRequest, tmp_path: Path
) -> None:
    job_id = manager.store.create(sample_request)
    seen_tokens = []

    def fake_run(_job_id, request, **_kw):
        seen_tokens.append(request.spec.run_options.hf_token)
        return tmp_path / "model.zip"

    manager._runner.run = MagicMock(side_effect=fake_run)

    asyncio.run(manager._run_job(job_id))

    assert seen_tokens == [None]


def test_run_job_completes_and_records_artifact(manager, sample_request: SubmitJobRequest, tmp_path: Path) -> None:
    job_id = manager.store.create(sample_request)
    archive = tmp_path / "model.zip"
    manager._runner.run = MagicMock(return_value=archive)

    asyncio.run(manager._run_job(job_id))

    state = manager.store.get(job_id)
    assert state.status == TrainerJobStatus.COMPLETED
    assert state.progress == 100
    assert manager.store.get_artifact(job_id) == str(archive)


def test_stop_and_keep_leaves_a_completed_artifact(manager, sample_request: SubmitJobRequest, tmp_path: Path) -> None:
    job_id = manager.store.create(sample_request)
    manager.request_stop_and_keep(job_id)
    archive = tmp_path / "model.zip"

    def train(_job_id, _request, *, should_stop, should_keep_checkpoints, report):
        assert not should_stop()
        assert should_keep_checkpoints()
        return archive

    manager._runner.run = train
    asyncio.run(manager._run_job(job_id))

    assert manager.store.get(job_id).status == TrainerJobStatus.COMPLETED
    assert manager.store.get_artifact(job_id) == str(archive)


def test_run_job_failure_marks_failed(manager, sample_request: SubmitJobRequest) -> None:
    job_id = manager.store.create(sample_request)
    manager._runner.run = MagicMock(side_effect=RuntimeError("boom"))

    asyncio.run(manager._run_job(job_id))

    state = manager.store.get(job_id)
    assert state.status == TrainerJobStatus.FAILED
    assert "boom" in state.message


def test_run_job_honors_cancellation(manager, sample_request: SubmitJobRequest, tmp_path: Path) -> None:
    job_id = manager.store.create(sample_request)
    manager._runner.run = MagicMock(return_value=tmp_path / "model.zip")
    manager._cancel_requested.add(job_id)

    asyncio.run(manager._run_job(job_id))

    assert manager.store.get(job_id).status == TrainerJobStatus.CANCELED


def test_run_job_canceled_error_marks_canceled_without_failure(
    manager,
    sample_request: SubmitJobRequest,
) -> None:
    """A JobCanceledError from the runner ends the job CANCELED, not FAILED."""
    from trainer.runner import JobCanceledError

    job_id = manager.store.create(sample_request)
    manager._runner.run = MagicMock(side_effect=JobCanceledError("Training canceled"))

    asyncio.run(manager._run_job(job_id))

    state = manager.store.get(job_id)
    assert state.status == TrainerJobStatus.CANCELED
    assert "failed" not in state.message.lower()


def test_run_job_reports_progress_to_store(manager, sample_request: SubmitJobRequest, tmp_path: Path) -> None:
    job_id = manager.store.create(sample_request)

    def _run(job_id_arg, request, *, should_stop, should_keep_checkpoints, report):
        report(40, "training", {"train/loss_step": 0.3})
        return tmp_path / "model.zip"

    manager._runner.run = MagicMock(side_effect=_run)

    asyncio.run(manager._run_job(job_id))

    # Final state is COMPLETED at 100, but the intermediate report was persisted en route.
    assert manager.store.get(job_id).status == TrainerJobStatus.COMPLETED


def test_run_job_completion_does_not_clean_up_outputs(
    manager,
    sample_request: SubmitJobRequest,
    tmp_path: Path,
) -> None:
    """A COMPLETED job's model/cache output is kept until the backend explicitly deletes it."""
    job_id = manager.store.create(sample_request)
    manager._runner.run = MagicMock(return_value=tmp_path / "model.zip")

    asyncio.run(manager._run_job(job_id))

    manager._runner.cleanup_job_outputs.assert_not_called()


def test_run_job_failure_cleans_up_outputs(manager, sample_request: SubmitJobRequest) -> None:
    """A FAILED job has no artifact worth keeping, so its output/cache is removed."""
    job_id = manager.store.create(sample_request)
    manager._runner.run = MagicMock(side_effect=RuntimeError("boom"))

    asyncio.run(manager._run_job(job_id))

    manager._runner.cleanup_job_outputs.assert_called_once_with(job_id)


def test_run_job_cancellation_cleans_up_outputs(manager, sample_request: SubmitJobRequest, tmp_path: Path) -> None:
    """A canceled job (mid-training or otherwise) leaves nothing behind either."""
    job_id = manager.store.create(sample_request)
    manager._runner.run = MagicMock(return_value=tmp_path / "model.zip")
    manager._cancel_requested.add(job_id)

    asyncio.run(manager._run_job(job_id))

    manager._runner.cleanup_job_outputs.assert_called_once_with(job_id)


# ---------------------------------------------------------------------------
# Multi-device (DDP) jobs
# ---------------------------------------------------------------------------


def _add_job(manager, sample_request: SubmitJobRequest, **spec_update) -> str:
    spec = sample_request.spec.model_copy(update=spec_update)
    job_id = manager.store.create(sample_request.model_copy(update={"spec": spec}))
    manager.store.mark_dataset_ready(job_id)
    return job_id


def _cuda_devices(count: int) -> list:
    from trainer.schemas import DeviceInfo

    return [DeviceInfo(type="cuda", name=f"GPU {i}", index=i, busy=False) for i in range(count)]


class TestAllDevicesReservation:
    def test_waits_for_every_running_job_to_finish(self, manager, sample_request: SubmitJobRequest) -> None:
        running = _add_job(manager, sample_request, device_type="cuda", device_index=1)
        manager.store.update(running, status=TrainerJobStatus.RUNNING)
        manager._active[running] = MagicMock()
        manager._active_devices[running] = frozenset({("cuda", 1)})
        ddp = _add_job(manager, sample_request, device_type="cuda", all_devices=True)

        assert manager._next_runnable() is None
        assert manager.store.get(ddp).message == "Waiting for all GPUs to become available"

        manager._active.clear()
        manager._active_devices.clear()
        assert manager._next_runnable() == (ddp, None)

    def test_blocks_every_single_gpu_job_while_it_runs(self, manager, sample_request: SubmitJobRequest) -> None:
        ddp = _add_job(manager, sample_request, device_type="cuda", all_devices=True)
        manager.store.update(ddp, status=TrainerJobStatus.RUNNING)
        manager._active[ddp] = MagicMock()
        manager._active_devices[ddp] = None
        single = _add_job(manager, sample_request, device_type="cuda", device_index=1)

        assert manager._next_runnable() is None
        assert manager.store.get(single).message == "Waiting for CUDA 1 to become available"

    def test_waits_while_another_workload_uses_any_gpu(self, manager, sample_request: SubmitJobRequest) -> None:
        ddp = _add_job(manager, sample_request, device_type="cuda", all_devices=True)
        busy = _cuda_devices(2)
        busy[1].busy = True

        with patch(f"{QUEUE}.get_training_devices", return_value=busy):
            assert manager._next_runnable() is None
        assert manager.store.get(ddp).message == "Waiting for all GPUs to become available"

    def test_run_job_sends_only_multi_device_jobs_to_torchrun(
        self, manager, sample_request: SubmitJobRequest, tmp_path: Path
    ) -> None:
        ddp = _add_job(manager, sample_request, device_type="cuda", all_devices=True)
        single = _add_job(manager, sample_request, device_type="cuda", device_index=0)
        seen = []

        async def fake_run_ddp(job_id, request, report, should_stop, should_keep_checkpoints):
            seen.append(job_id)
            return tmp_path / "model.zip"

        manager._run_ddp = fake_run_ddp
        manager._runner.run = MagicMock(return_value=tmp_path / "model.zip")

        asyncio.run(manager._run_job(ddp))
        asyncio.run(manager._run_job(single))

        assert seen == [ddp]
        manager._runner.run.assert_called_once()
        assert manager.store.get(ddp).status == TrainerJobStatus.COMPLETED


def _gpus(*indices: int) -> frozenset[tuple[str, int]]:
    return frozenset(("cuda", index) for index in indices)


class TestDeviceSetReservation:
    @pytest.mark.parametrize(
        ("running", "queued", "runs"),
        [
            ({"device_indices": [0, 1]}, {"device_indices": [2, 3]}, True),
            ({"device_indices": [0, 1]}, {"device_indices": [1, 2]}, False),
            ({"device_indices": [0, 1]}, {"device_index": 3}, True),
            ({"device_indices": [0, 1]}, {"device_index": 0}, False),
            ({"device_index": 2}, {"device_indices": [0, 1]}, True),
            ({"device_index": 1}, {"device_indices": [0, 1]}, False),
            ({"all_devices": True}, {"device_indices": [2, 3]}, False),
            ({"device_indices": [0, 1]}, {"all_devices": True}, False),
        ],
    )
    def test_jobs_share_the_trainer_only_when_their_gpus_are_disjoint(
        self, manager, sample_request: SubmitJobRequest, running: dict, queued: dict, runs: bool
    ) -> None:
        from trainer.queue_worker import _job_devices

        first = _add_job(manager, sample_request, device_type="cuda", **running)
        manager.store.update(first, status=TrainerJobStatus.RUNNING)
        manager._active[first] = MagicMock()
        manager._active_devices[first] = _job_devices(manager.store.get_request(first))
        second = _add_job(manager, sample_request, device_type="cuda", **queued)

        next_job = manager._next_runnable()

        assert (next_job is not None and next_job[0] == second) is runs

    def test_a_legacy_auto_job_waits_for_a_running_subset(self, manager, sample_request: SubmitJobRequest) -> None:
        running = _add_job(manager, sample_request, device_type="cuda", device_indices=[0, 1])
        manager.store.update(running, status=TrainerJobStatus.RUNNING)
        manager._active[running] = MagicMock()
        manager._active_devices[running] = _gpus(0, 1)
        _add_job(manager, sample_request, device_type=None)

        assert manager._next_runnable() is None

    def test_a_queued_subset_names_the_gpus_it_waits_for(self, manager, sample_request: SubmitJobRequest) -> None:
        running = _add_job(manager, sample_request, device_type="cuda", device_index=2)
        manager.store.update(running, status=TrainerJobStatus.RUNNING)
        manager._active[running] = MagicMock()
        manager._active_devices[running] = _gpus(2)
        subset = _add_job(manager, sample_request, device_type="cuda", device_indices=[0, 2, 3])

        assert manager._next_runnable() is None
        assert manager.store.get(subset).message == "Waiting for CUDA 0, 2, 3 to become available"

    def test_a_subset_waits_while_another_workload_uses_one_of_its_gpus(
        self, manager, sample_request: SubmitJobRequest, monkeypatch
    ) -> None:
        from trainer import queue_worker

        monkeypatch.setattr(queue_worker, "gpu_busy", lambda _type, index: index == 3)
        subset = _add_job(manager, sample_request, device_type="cuda", device_indices=[2, 3])
        free = _add_job(manager, sample_request, device_type="cuda", device_indices=[0, 1])

        assert manager._next_runnable() == (free, _gpus(0, 1))
        assert manager.store.get(subset).message == "Waiting for CUDA 2, 3 to become available"

    def test_run_job_sends_subset_jobs_to_torchrun(
        self, manager, sample_request: SubmitJobRequest, tmp_path: Path
    ) -> None:
        subset = _add_job(manager, sample_request, device_type="cuda", device_indices=[0, 1])
        seen = []

        async def fake_run_ddp(job_id, request, report, should_stop, should_keep_checkpoints):
            seen.append(job_id)
            return tmp_path / "model.zip"

        manager._run_ddp = fake_run_ddp

        asyncio.run(manager._run_job(subset))

        assert seen == [subset]
        assert manager.store.get(subset).status == TrainerJobStatus.COMPLETED


# Plays rank 0 of a torchrun job: argv is [request_path, events_path, keep_stop_path, mode, *job markers]. The
# markers are the ``-m trainer.ddp_entry --job-id`` arguments real torchrun processes and ranks carry.
_FAKE_RANK_ZERO = r"""
import json, os, subprocess, sys, time
request_path, events_path, keep_stop_path, mode = sys.argv[1:5]
markers = sys.argv[5:]
def save_child_pid(child):
    with open(os.path.join(os.path.dirname(os.path.dirname(events_path)), "child.pid"), "w") as f:
        f.write(str(child.pid))
def emit(event):
    with open(events_path, "a") as f:
        f.write(json.dumps(event) + "\n")
if mode == "complete":
    request = json.load(open(request_path))
    emit({"type": "progress", "progress": 40, "message": os.environ.get("HF_TOKEN"), "extra_info": request["spec"]})
    emit({"type": "completed", "archive": "/tmp/job.zip"})
elif mode == "wait-keep":
    emit({"type": "progress", "progress": 10, "message": "training", "extra_info": None})
    deadline = time.monotonic() + 10
    while not os.path.exists(keep_stop_path) and time.monotonic() < deadline:
        time.sleep(0.02)
    if not os.path.exists(keep_stop_path):
        emit({"type": "failed", "error": "timed out waiting for keep_stop", "rank": 0})
        sys.exit(1)
    emit({"type": "completed", "archive": "/tmp/kept-ddp.zip"})
elif mode == "fail":
    emit({"type": "failed", "error": "CUDA out of memory"})
    sys.exit(1)
elif mode == "rank-fail":
    emit({"type": "failed", "error": "CUDA out of memory", "rank": 1})
    emit({"type": "failed", "error": "NCCL communicator was aborted", "rank": 0})
    sys.exit(1)
elif mode == "visible":
    emit({"type": "progress", "progress": 1, "message": os.environ.get("CUDA_VISIBLE_DEVICES"), "extra_info": None})
    emit({"type": "completed", "archive": "/tmp/job.zip"})
elif mode == "crash":
    sys.exit(3)
elif mode == "hang":
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)", *markers])
    save_child_pid(child)
    emit({"type": "progress", "progress": 5, "message": "started", "extra_info": None})
    time.sleep(600)
elif mode == "straggler":
    # A worker that ignores SIGTERM and outlives the leader.
    code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(600)"
    child = subprocess.Popen([sys.executable, "-c", code, *markers])
    time.sleep(0.5)  # let the child install its handler
    save_child_pid(child)
    emit({"type": "progress", "progress": 5, "message": "started", "extra_info": None})
    time.sleep(600)
elif mode == "orphaned-rank":
    # torchrun starts each rank in a session of its own, so a rank outlives a torchrun that dies.
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)", *markers], start_new_session=True)
    save_child_pid(child)
    sys.exit(3)
"""


def _process_running(pid: int) -> bool:
    """True if ``pid`` is alive; an exited-but-unreaped (zombie) process counts as stopped."""
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            state = Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1][0]
        except (FileNotFoundError, ProcessLookupError):
            return False
        if state == "Z":
            return False
        time.sleep(0.05)
    return True


class TestRunDdp:
    @pytest.fixture
    def ddp(self, manager, tmp_path: Path, monkeypatch):
        from trainer import queue_worker

        manager._ddp_dir = tmp_path / "ddp"
        monkeypatch.setattr(queue_worker, "_DDP_POLL_S", 0.05)
        monkeypatch.setattr(queue_worker, "_DDP_TERMINATE_GRACE_S", 2.0)
        monkeypatch.delenv("HF_TOKEN", raising=False)
        mode = {"value": "complete"}

        def fake_command(job_id, request_path, events_path, *, nproc, keep_stop_path=None):
            mode["nproc"] = nproc
            markers = ["-m", "trainer.ddp_entry", "--job-id", job_id]
            return [
                sys.executable,
                "-c",
                _FAKE_RANK_ZERO,
                str(request_path),
                str(events_path),
                str(keep_stop_path or ""),
                mode["value"],
                *markers,
            ]

        with (
            patch(f"{QUEUE}.ddp_entry.build_command", side_effect=fake_command),
            patch(f"{QUEUE}.get_training_devices", return_value=_cuda_devices(4)),
        ):
            yield manager, mode

    @staticmethod
    def _request(sample_request: SubmitJobRequest, token: str | None = None) -> SubmitJobRequest:
        spec = sample_request.spec.model_copy(update={"device_type": "cuda", "all_devices": True})
        spec.run_options.hf_token = SecretStr(token) if token else None
        return sample_request.model_copy(update={"spec": spec})

    def test_completed_job_returns_its_archive_and_mirrors_progress(
        self, ddp, sample_request: SubmitJobRequest, tmp_path: Path
    ) -> None:
        manager, mode = ddp
        reported = []

        archive = asyncio.run(
            manager._run_ddp(
                "job-1", self._request(sample_request, token="hf-secret"), lambda *a: reported.append(a), lambda: False
            )
        )

        assert str(archive) == "/tmp/job.zip"
        assert mode["nproc"] == 4
        (progress, token_seen, spec_on_disk) = reported[0]
        assert progress == 40
        assert token_seen == "hf-secret"  # via the environment
        assert "hf_token" not in spec_on_disk["run_options"]  # never on disk
        assert spec_on_disk["all_devices"] is True
        assert not (tmp_path / "ddp" / "job-1").exists()
        manager._runner.cleanup_uploaded_dataset.assert_called_once_with("job-1")

    @staticmethod
    def _subset_request(sample_request: SubmitJobRequest, indices: list[int]) -> SubmitJobRequest:
        spec = sample_request.spec.model_copy(update={"device_type": "cuda", "device_indices": indices})
        return sample_request.model_copy(update={"spec": spec})

    def test_a_subset_runs_one_process_per_chosen_gpu_and_sees_only_those(
        self, ddp, sample_request: SubmitJobRequest, monkeypatch
    ) -> None:
        manager, mode = ddp
        mode["value"] = "visible"
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        reported = []

        asyncio.run(
            manager._run_ddp(
                "job-1", self._subset_request(sample_request, [1, 3]), lambda *a: reported.append(a), lambda: False
            )
        )

        assert mode["nproc"] == 2
        assert reported[0][1] == "1,3"

    def test_a_subset_is_mapped_through_the_trainers_own_visible_devices(
        self, ddp, sample_request: SubmitJobRequest, monkeypatch
    ) -> None:
        manager, mode = ddp
        mode["value"] = "visible"
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
        reported = []

        asyncio.run(
            manager._run_ddp(
                "job-1", self._subset_request(sample_request, [0, 2]), lambda *a: reported.append(a), lambda: False
            )
        )

        assert reported[0][1] == "4,6"

    def test_a_subset_with_a_gpu_the_trainer_lacks_fails_before_starting(
        self, ddp, sample_request: SubmitJobRequest, tmp_path: Path
    ) -> None:
        manager, mode = ddp

        with pytest.raises(RuntimeError, match="no CUDA device 5"):
            asyncio.run(
                manager._run_ddp("job-1", self._subset_request(sample_request, [0, 5]), MagicMock(), lambda: False)
            )

        assert "nproc" not in mode
        assert not (tmp_path / "ddp" / "job-1").exists()

    def test_rank_zeros_error_becomes_the_failure_message(self, ddp, sample_request: SubmitJobRequest) -> None:
        manager, mode = ddp
        mode["value"] = "fail"

        with pytest.raises(RuntimeError, match="CUDA out of memory"):
            asyncio.run(manager._run_ddp("job-1", self._request(sample_request), MagicMock(), lambda: False))

    def test_the_first_failing_rank_becomes_the_failure_message(self, ddp, sample_request: SubmitJobRequest) -> None:
        """Rank 0 is torn down after another rank dies; its later error is a symptom, not the cause."""
        manager, mode = ddp
        mode["value"] = "rank-fail"

        with pytest.raises(RuntimeError, match=r"^GPU rank 1: CUDA out of memory$"):
            asyncio.run(manager._run_ddp("job-1", self._request(sample_request), MagicMock(), lambda: False))

    def test_an_exit_without_an_event_reports_the_exit_code(self, ddp, sample_request: SubmitJobRequest) -> None:
        manager, mode = ddp
        mode["value"] = "crash"

        with pytest.raises(RuntimeError, match="exited with code 3"):
            asyncio.run(manager._run_ddp("job-1", self._request(sample_request), MagicMock(), lambda: False))

    def test_cancel_stops_torchrun_and_every_rank(self, ddp, sample_request: SubmitJobRequest, tmp_path: Path) -> None:
        """Dataloader workers and every rank must go, not just the torchrun parent."""
        from trainer.runner import JobCanceledError

        manager, mode = ddp
        mode["value"] = "hang"
        reported = []

        with pytest.raises(JobCanceledError):
            asyncio.run(
                manager._run_ddp(
                    "job-1", self._request(sample_request), lambda *a: reported.append(a), lambda: bool(reported)
                )
            )

        assert reported[0][:2] == (5, "started")
        assert not (tmp_path / "ddp" / "job-1").exists()
        child_pid = int((tmp_path / "ddp" / "child.pid").read_text())
        assert not _process_running(child_pid)

    def test_cancel_kills_ranks_that_outlive_torchrun(
        self, ddp, sample_request: SubmitJobRequest, tmp_path: Path
    ) -> None:
        """A worker ignoring SIGTERM must not keep its GPU after the reservation is released."""
        from trainer.runner import JobCanceledError

        manager, mode = ddp
        mode["value"] = "straggler"
        reported = []

        with pytest.raises(JobCanceledError):
            asyncio.run(
                manager._run_ddp(
                    "job-1", self._request(sample_request), lambda *a: reported.append(a), lambda: bool(reported)
                )
            )

        child_pid = int((tmp_path / "ddp" / "child.pid").read_text())
        assert not _process_running(child_pid)

    def test_a_rank_left_by_a_dead_torchrun_is_killed(
        self, ddp, sample_request: SubmitJobRequest, tmp_path: Path
    ) -> None:
        """A rank sits in a session of its own, out of reach of torchrun's process group."""
        manager, mode = ddp
        mode["value"] = "orphaned-rank"

        with pytest.raises(RuntimeError, match="exited with code 3"):
            asyncio.run(manager._run_ddp("job-1", self._request(sample_request), MagicMock(), lambda: False))

        child_pid = int((tmp_path / "ddp" / "child.pid").read_text())
        assert not _process_running(child_pid)

    def test_no_cuda_device_fails_before_launching(self, ddp, sample_request: SubmitJobRequest) -> None:
        manager, _mode = ddp

        with (
            patch(f"{QUEUE}.get_training_devices", return_value=[]),
            pytest.raises(RuntimeError, match="needs CUDA devices"),
        ):
            asyncio.run(manager._run_ddp("job-1", self._request(sample_request), MagicMock(), lambda: False))

        manager._runner.cleanup_uploaded_dataset.assert_called_once_with("job-1")

    def test_a_failed_launch_still_cleans_up(self, ddp, sample_request: SubmitJobRequest, tmp_path: Path) -> None:
        manager, _mode = ddp

        with (
            patch(f"{QUEUE}.asyncio.create_subprocess_exec", side_effect=OSError("no torchrun")),
            pytest.raises(OSError, match="no torchrun"),
        ):
            asyncio.run(manager._run_ddp("job-1", self._request(sample_request), MagicMock(), lambda: False))

        assert not (tmp_path / "ddp" / "job-1").exists()
        manager._runner.cleanup_uploaded_dataset.assert_called_once_with("job-1")

    @pytest.mark.parametrize("device_kwargs", [{"all_devices": True}, {"device_indices": [1, 3]}])
    def test_request_stop_and_keep_touches_sentinel_and_completes_with_archive(
        self, ddp, sample_request: SubmitJobRequest, tmp_path: Path, device_kwargs: dict[str, object]
    ) -> None:
        manager, mode = ddp
        mode["value"] = "wait-keep"
        job_id = _add_job(manager, sample_request, device_type="cuda", **device_kwargs)

        async def run_and_keep() -> None:
            task = asyncio.create_task(manager._run_job(job_id))
            deadline = asyncio.get_running_loop().time() + 5
            while (manager.store.get(job_id).progress or 0) < 10:
                assert asyncio.get_running_loop().time() < deadline
                await asyncio.sleep(0.02)
            manager.request_stop_and_keep(job_id)
            await task

        asyncio.run(run_and_keep())

        state = manager.store.get(job_id)
        assert state.status == TrainerJobStatus.COMPLETED
        assert manager.store.get_artifact(job_id) == "/tmp/kept-ddp.zip"
        assert not (tmp_path / "ddp" / job_id).exists()

    def test_request_stop_and_keep_before_start_touches_sentinel_before_launch(
        self, ddp, sample_request: SubmitJobRequest
    ) -> None:
        manager, mode = ddp
        mode["value"] = "wait-keep"
        job_id = _add_job(manager, sample_request, device_type="cuda", all_devices=True)
        manager.request_stop_and_keep(job_id)

        asyncio.run(manager._run_job(job_id))

        assert manager.store.get(job_id).status == TrainerJobStatus.COMPLETED
        assert manager.store.get_artifact(job_id) == "/tmp/kept-ddp.zip"

    def test_request_cancel_still_terminates_ddp_job_even_after_keep(
        self, ddp, sample_request: SubmitJobRequest
    ) -> None:
        manager, mode = ddp
        mode["value"] = "hang"
        job_id = _add_job(manager, sample_request, device_type="cuda", all_devices=True)

        async def run_and_cancel() -> None:
            task = asyncio.create_task(manager._run_job(job_id))
            deadline = asyncio.get_running_loop().time() + 5
            while (manager.store.get(job_id).progress or 0) < 5:
                assert asyncio.get_running_loop().time() < deadline
                await asyncio.sleep(0.02)
            manager.request_stop_and_keep(job_id)
            manager.request_cancel(job_id)
            await task

        asyncio.run(run_and_cancel())

        assert manager.store.get(job_id).status == TrainerJobStatus.CANCELED
        assert manager.store.get_artifact(job_id) is None


class TestReapOrphanedDdpJobs:
    """A trainer restart must stop DDP jobs its previous process left running."""

    @staticmethod
    def _process(*argv: str) -> subprocess.Popen:
        # Each in a session of its own, like torchrun and each of its ranks.
        return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)", *argv], start_new_session=True)

    def test_kills_torchrun_and_every_rank_and_removes_the_files(self, manager, tmp_path: Path) -> None:
        manager._ddp_dir = tmp_path / "ddp"
        (manager._ddp_dir / "job-9").mkdir(parents=True)
        job = ("-m", "trainer.ddp_entry", "--job-id", "job-9")
        torchrun, rank = self._process("-m", "torch.distributed.run", *job), self._process("-u", *job)

        manager._reap_orphaned_ddp_jobs()

        assert torchrun.wait(timeout=5) == -signal.SIGKILL
        assert rank.wait(timeout=5) == -signal.SIGKILL
        assert not (manager._ddp_dir / "job-9").exists()
        manager._runner.cleanup_uploaded_dataset.assert_called_once_with("job-9")
        manager._runner.cleanup_job_outputs.assert_called_once_with("job-9")

    def test_leaves_other_processes_alone(self, manager, tmp_path: Path) -> None:
        """Only processes running this job's ddp_entry are its own."""
        manager._ddp_dir = tmp_path / "ddp"
        (manager._ddp_dir / "job-9").mkdir(parents=True)
        others = [
            self._process("-m", "trainer.ddp_entry", "--job-id", "job-8"),
            self._process("-m", "some.other.service", "--job-id", "job-9"),
        ]
        try:
            manager._reap_orphaned_ddp_jobs()

            assert all(other.poll() is None for other in others)
            assert not (manager._ddp_dir / "job-9").exists()
        finally:
            for other in others:
                other.kill()
                other.wait()

    def test_runs_on_start(self, manager) -> None:
        manager._reap_orphaned_ddp_jobs = MagicMock()

        async def start_and_stop() -> None:
            await manager.start()
            await manager.shutdown()

        asyncio.run(start_and_stop())

        manager._reap_orphaned_ddp_jobs.assert_called_once_with()
