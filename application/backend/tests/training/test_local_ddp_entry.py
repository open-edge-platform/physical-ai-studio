# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the local torchrun DDP entry point and shared DDP process helpers."""

from __future__ import annotations

import asyncio
import json
import signal
import sys
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from pydantic import SecretStr

from training import RunOptions, TrainingJobSpec, ddp, ddp_entry
from training.ddp import EventLog, job_processes, reap_orphaned_ddp_jobs, terminate_job, visible_devices_for
from training.ddp_entry import LOCAL_DDP_ENTRY_MODULE, LocalDdpRequest, build_command, load_request

if TYPE_CHECKING:
    from pathlib import Path

ENTRY = "training.ddp_entry"
_JOB_ID = "3f6c1c1e-0e5a-4f10-9d0f-2b8b3a4c5d6e"


def _ddp_request(tmp_path: Path) -> LocalDdpRequest:
    return LocalDdpRequest(
        spec=TrainingJobSpec(policy="act", device_type="cuda", all_devices=True),
        dataset_root=tmp_path / "dataset",
        output_dir=tmp_path / "output",
        cache_dir=tmp_path / "cache",
    )


def _events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.fixture
def request_file(tmp_path: Path) -> Path:
    path = tmp_path / "request.json"
    path.write_text(_ddp_request(tmp_path).model_dump_json())
    return path


class TestRankZero:
    def test_progress_and_completion_are_written_as_events(self, tmp_path: Path) -> None:
        def fake_run(spec, *, dataset_root, output_dir, cache_dir, report, should_stop, should_keep_checkpoints):
            assert spec.all_devices is True
            assert dataset_root == tmp_path / "dataset"
            assert output_dir == tmp_path / "output"
            assert cache_dir == tmp_path / "cache"
            assert should_stop() is False
            assert should_keep_checkpoints() is False
            report(0, "Training model", {})
            report(50, None, {"train/loss_step": 1.25})

        events_path = tmp_path / "events.jsonl"
        with patch("training.run_training_job", side_effect=fake_run):
            ddp_entry.run(_ddp_request(tmp_path), EventLog(events_path), rank=0)

        assert _events(events_path) == [
            {"type": "progress", "progress": 0, "message": "Training model", "extra_info": {}},
            {"type": "progress", "progress": 50, "message": None, "extra_info": {"train/loss_step": 1.25}},
            {"type": "completed"},
        ]

    def test_keep_stop_file_drives_should_keep_checkpoints_on_rank_zero(self, tmp_path: Path) -> None:
        keep_stop_file = tmp_path / "keep_stop"
        seen: list[bool] = []

        def fake_run(_spec, *, should_keep_checkpoints, **_kwargs):
            seen.append(should_keep_checkpoints())
            keep_stop_file.touch()
            seen.append(should_keep_checkpoints())

        events_path = tmp_path / "events.jsonl"
        with patch("training.run_training_job", side_effect=fake_run):
            ddp_entry.run(_ddp_request(tmp_path), EventLog(events_path), rank=0, keep_stop_file=keep_stop_file)

        assert seen == [False, True]
        assert _events(events_path) == [{"type": "completed"}]

    def test_a_failure_is_recorded_before_it_propagates(self, tmp_path: Path) -> None:
        events_path = tmp_path / "events.jsonl"
        with (
            patch("training.run_training_job", side_effect=RuntimeError("CUDA out of memory")),
            pytest.raises(RuntimeError, match="CUDA out of memory"),
        ):
            ddp_entry.run(_ddp_request(tmp_path), EventLog(events_path), rank=0)

        assert _events(events_path) == [{"type": "failed", "error": "CUDA out of memory", "rank": 0}]


class TestOtherRanks:
    def test_train_without_emitting_events(self, tmp_path: Path) -> None:
        def fake_run(_spec, *, report, should_keep_checkpoints, **_kwargs):
            assert should_keep_checkpoints() is False
            report(50, "ignored", {})

        events_path = tmp_path / "events.jsonl"
        with patch("training.run_training_job", side_effect=fake_run) as mock_run:
            ddp_entry.run(_ddp_request(tmp_path), EventLog(events_path), rank=1)

        mock_run.assert_called_once()
        assert not events_path.exists()

    def test_keep_stop_file_drives_should_keep_checkpoints_on_worker_rank(self, tmp_path: Path) -> None:
        keep_stop_file = tmp_path / "keep_stop"
        seen: list[bool] = []

        def fake_run(_spec, *, should_keep_checkpoints, **_kwargs):
            seen.append(should_keep_checkpoints())
            keep_stop_file.touch()
            seen.append(should_keep_checkpoints())

        events_path = tmp_path / "events.jsonl"
        with patch("training.run_training_job", side_effect=fake_run):
            ddp_entry.run(_ddp_request(tmp_path), EventLog(events_path), rank=1, keep_stop_file=keep_stop_file)

        assert seen == [False, True]
        assert not events_path.exists()

    def test_a_failure_is_recorded_with_its_rank(self, tmp_path: Path) -> None:
        events_path = tmp_path / "events.jsonl"
        with (
            patch("training.run_training_job", side_effect=RuntimeError("CUDA out of memory")),
            pytest.raises(RuntimeError, match="CUDA out of memory"),
        ):
            ddp_entry.run(_ddp_request(tmp_path), EventLog(events_path), rank=1)

        assert _events(events_path) == [{"type": "failed", "error": "CUDA out of memory", "rank": 1}]


class TestLoadRequest:
    def test_hf_token_comes_from_environment(self, request_file: Path, monkeypatch) -> None:
        monkeypatch.setenv("HF_TOKEN", "hf-secret")

        request = load_request(request_file)

        assert request.spec.run_options.hf_token is not None
        assert request.spec.run_options.hf_token.get_secret_value() == "hf-secret"
        assert request.spec.all_devices is True

    def test_masked_token_in_file_never_reaches_training(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.delenv("HF_TOKEN", raising=False)
        request = _ddp_request(tmp_path)
        request.spec.run_options = RunOptions(hf_token=SecretStr("hf-secret"))
        path = tmp_path / "request.json"
        path.write_text(request.model_dump_json())
        assert "hf-secret" not in path.read_text()

        assert load_request(path).spec.run_options.hf_token is None


class TestMain:
    def test_rank_and_keep_stop_file_come_from_torchrun_and_cli(
        self, request_file: Path, tmp_path: Path, monkeypatch
    ) -> None:
        monkeypatch.setenv("RANK", "1")
        keep_stop = tmp_path / "keep_stop"
        with patch(f"{ENTRY}.run") as run_fn, patch(f"{ENTRY}._setup_logging"):
            ddp_entry.main(
                [
                    "--job-id",
                    _JOB_ID,
                    "--request",
                    str(request_file),
                    "--events",
                    str(tmp_path / "e.jsonl"),
                    "--keep-stop-file",
                    str(keep_stop),
                ]
            )

        assert run_fn.call_args.kwargs["rank"] == 1
        assert run_fn.call_args.kwargs["keep_stop_file"] == keep_stop

    def test_failed_rank_exits_without_interpreter_shutdown(self, request_file: Path, tmp_path: Path) -> None:
        argv = ["--job-id", _JOB_ID, "--request", str(request_file), "--events", str(tmp_path / "e.jsonl")]
        with (
            patch(f"{ENTRY}.run", side_effect=RuntimeError("CUDA out of memory")),
            patch(f"{ENTRY}._setup_logging"),
            patch(f"{ENTRY}.os._exit", side_effect=SystemExit) as exit_now,
            pytest.raises(SystemExit),
        ):
            ddp_entry.main(argv)

        exit_now.assert_called_once_with(1)


def test_build_command_launches_local_entry_under_torchrun(tmp_path: Path) -> None:
    keep_stop = tmp_path / "keep_stop"
    command = build_command(
        _JOB_ID,
        tmp_path / "request.json",
        tmp_path / "events.jsonl",
        nproc=4,
        keep_stop_path=keep_stop,
    )

    assert command == [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=4",
        "-m",
        LOCAL_DDP_ENTRY_MODULE,
        "--job-id",
        _JOB_ID,
        "--request",
        str(tmp_path / "request.json"),
        "--events",
        str(tmp_path / "events.jsonl"),
        "--keep-stop-file",
        str(keep_stop),
    ]


def test_visible_devices_for_maps_indices() -> None:
    assert visible_devices_for([0, 2], None) == "0,2"
    assert visible_devices_for([1, 3], "4,5,6,7") == "5,7"
    with pytest.raises(ValueError, match="CUDA device 2"):
        visible_devices_for([0, 2], "4,5")


class TestNonLinuxFallback:
    def test_job_processes_returns_empty_without_proc(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr(ddp, "_PROC_ROOT", tmp_path / "no-such-proc")

        assert job_processes(_JOB_ID, entry_module=LOCAL_DDP_ENTRY_MODULE) == {}

    def test_terminate_job_kills_process_group_without_proc(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr(ddp, "_PROC_ROOT", tmp_path / "no-such-proc")

        async def _run() -> int | None:
            # Ignore SIGTERM so the fallback SIGKILL path is exercised.
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(600)",
                start_new_session=True,
            )
            await asyncio.sleep(0.2)
            await terminate_job(proc, _JOB_ID, entry_module=LOCAL_DDP_ENTRY_MODULE, grace_s=0.2, poll_s=0.05)
            return proc.returncode

        returncode = asyncio.run(_run())
        assert returncode == -signal.SIGKILL

    def test_reap_orphaned_ddp_jobs_cleans_dirs_without_proc(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.setattr(ddp, "_PROC_ROOT", tmp_path / "no-such-proc")
        ddp_dir = tmp_path / "ddp"
        (ddp_dir / _JOB_ID).mkdir(parents=True)

        reaped = reap_orphaned_ddp_jobs(ddp_dir, entry_module=LOCAL_DDP_ENTRY_MODULE)

        assert reaped == [_JOB_ID]
        assert not (ddp_dir / _JOB_ID).exists()
