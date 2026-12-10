# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the local training backend's spec adapter.

The backend is an adapter over ``training.run_training_job``: what it must get
right is the spec it builds and the paths it passes, so the runner itself is
patched out here. Training behaviour is covered by ``training``'s own tests
instead of being re-asserted through a mock Trainer.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from loguru import logger
from pydantic import SecretStr

from schemas.dataset import Snapshot
from schemas.hardware import DeviceInfo, DeviceType
from schemas.job import (
    _DEFAULT_MAX_EPOCHS,
    LocalTrainJobPayload,
    RemoteTrainJobPayload,
    TrainingDevice,
    TrainingPrecision,
    TrainJobPayload,
)
from schemas.model import Model
from services.training_backends import local as local_backend
from services.training_backends.base import TrainingCanceledError, TrainingContext
from services.training_backends.local import LocalTrainingBackend, build_spec
from training import TrainingJobSpec
from training.ddp_entry import LOCAL_DDP_ENTRY_MODULE
from training.job import CHECKPOINT_NAME

LOCAL = "services.training_backends.local"


def _payload(**overrides) -> TrainJobPayload:
    return LocalTrainJobPayload.model_validate(
        {
            "project_id": uuid4(),
            "dataset_id": uuid4(),
            "policy": "act",
            "model_name": "m",
            "max_steps": 100,
            "batch_size": 8,
            "num_workers": 0,
            "auto_scale_batch_size": False,
            "compile_model": False,
            "precision": TrainingPrecision.BF16_MIXED,
        }
        | overrides
    )


def _model(path: Path, *, policy: str = "act") -> Model:
    return Model(
        id=uuid4(),
        project_id=uuid4(),
        dataset_id=uuid4(),
        path=str(path),
        name="m",
        snapshot_id=uuid4(),
        policy=policy,
        properties={},
        train_job_id=uuid4(),
        version=1,
        created_at=None,
    )


def _context(
    tmp_path: Path,
    payload: TrainJobPayload,
    *,
    base_model: Model | None = None,
    model_policy: str = "act",
    model: Model | None = None,
) -> TrainingContext:
    model_dir = tmp_path / "models" / str(uuid4())
    snap_dir = tmp_path / "snap"
    snap_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = tmp_path / "cache" / "job"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return TrainingContext(
        job=MagicMock(),
        model=model if model is not None else _model(model_dir, policy=model_policy),
        snapshot=Snapshot(id=uuid4(), dataset_id=uuid4(), path=str(snap_dir)),
        payload=payload,
        base_model=base_model,
        output_dir=model_dir,
        cache_dir=cache_dir,
        progress=MagicMock(),
        should_stop=lambda: False,
    )


class TestBuildSpec:
    """The payload -> spec translation shared by the local and remote backends."""

    def test_all_devices_is_carried_into_the_spec(self, tmp_path):
        """Both local and remote payloads forward all_devices into the shared spec."""
        for payload in (
            _payload(device={"type": "cuda", "all_devices": True}),
            RemoteTrainJobPayload.model_validate(
                _payload().model_dump(exclude={"training_target"})
                | {"remote_trainer_id": uuid4(), "device": {"type": "cuda", "all_devices": True}}
            ),
        ):
            spec = build_spec(_context(tmp_path, payload))
            assert (spec.device_type, spec.device_index, spec.all_devices) == ("cuda", None, True)

    def test_device_indices_are_carried_into_the_spec(self, tmp_path):
        """Both local and remote payloads forward device_indices into the shared spec."""
        for payload in (
            _payload(device={"type": "cuda", "indices": [2, 0]}),
            RemoteTrainJobPayload.model_validate(
                _payload().model_dump(exclude={"training_target"})
                | {"remote_trainer_id": uuid4(), "device": {"type": "cuda", "indices": [2, 0]}}
            ),
        ):
            spec = build_spec(_context(tmp_path, payload))
            assert (spec.device_type, spec.device_index, spec.all_devices, spec.device_indices) == (
                "cuda",
                None,
                False,
                [0, 2],
            )

    def test_training_parameters_are_forwarded(self, tmp_path):
        payload = _payload(max_steps=500, batch_size=16, num_workers="auto", val_split=0.2)
        spec = build_spec(_context(tmp_path, payload))

        assert spec == TrainingJobSpec(
            policy="act",
            max_epochs=_DEFAULT_MAX_EPOCHS,
            batch_size=16,
            num_workers="auto",
            val_split=0.2,
            precision="bf16-mixed",
        )

    @pytest.mark.parametrize(
        ("precision", "expected"),
        [(TrainingPrecision.FP32, "32-true"), (TrainingPrecision.BF16_MIXED, "bf16-mixed")],
    )
    def test_precision_is_passed_as_a_lightning_string(self, tmp_path, precision, expected):
        spec = build_spec(_context(tmp_path, _payload(precision=precision)))

        assert spec.precision == expected

    def test_device_selection_is_forwarded(self, tmp_path):
        payload = _payload(device=TrainingDevice(type="cuda", index=1))
        spec = build_spec(_context(tmp_path, payload))

        assert (spec.device_type, spec.device_index) == ("cuda", 1)

    def test_device_is_left_unset_when_the_job_does_not_choose_one(self, tmp_path):
        spec = build_spec(_context(tmp_path, _payload()))

        assert (spec.device_type, spec.device_index) == (None, None)

    def test_camera_mapping_is_forwarded(self, tmp_path):
        payload = _payload(
            policy="smolvla",
            image_key_reorder_map={"observation.images.top": 0, "observation.images.wrist": 1},
            num_cameras=3,
        )
        spec = build_spec(_context(tmp_path, payload))

        # The execution spec normalizes feature keys without changing saved configuration.
        assert spec.image_key_reorder_map == {"images.top": 0, "images.wrist": 1}
        assert payload.image_key_reorder_map == {"observation.images.top": 0, "observation.images.wrist": 1}
        assert spec.num_cameras == 3

    def test_export_backends_are_forwarded_as_plain_names(self, tmp_path):
        """The spec is a wire format shared with the trainer service, so no enums ride along."""
        spec = build_spec(_context(tmp_path, _payload(export_backends=["openvino", "torch"])))

        assert spec.export_backends == ["openvino", "torch"]

    def test_every_supported_format_is_exported_when_none_is_requested(self, tmp_path):
        spec = build_spec(_context(tmp_path, _payload()))

        assert spec.export_backends is None
        assert (spec.image_key_reorder_map, spec.num_cameras) == ({}, 0)

    @pytest.mark.parametrize("augment_images", [True, False])
    def test_image_augmentation_choice_is_forwarded(self, tmp_path, augment_images):
        spec = build_spec(_context(tmp_path, _payload(augment_images=augment_images)))

        assert spec.augment_images is augment_images

    def test_lora_fields_are_forwarded(self, tmp_path):
        payload = _payload(
            policy="pi05",
            lora_enabled=True,
            lora_rank=16,
            lora_alpha=32,
            lora_dropout=0.1,
            lora_use_dora=True,
        )
        spec = build_spec(_context(tmp_path, payload, model_policy="pi05"))

        assert (spec.lora_enabled, spec.lora_rank, spec.lora_alpha) == (True, 16, 32)
        assert (spec.lora_dropout, spec.lora_use_dora) == (0.1, True)

    def test_resumed_run_trains_the_base_model_policy(self, tmp_path):
        """A resumed run's architecture comes from the checkpoint, not the request."""
        base_model = _model(tmp_path / "base", policy="pi05")
        context = _context(tmp_path, _payload(base_model_id=base_model.id), base_model=base_model)

        assert build_spec(context).policy == "pi05"

    def test_a_flow_matching_run_carries_no_distillation_boundary(self, tmp_path):
        assert build_spec(_context(tmp_path, _payload())).snapflow_start_epoch is None

    def test_the_distillation_budget_becomes_an_absolute_phase_boundary(self, tmp_path):
        """Distillation is additive: the boundary is max_epochs, and the spec's
        max_epochs grows to include the distillation phase."""
        payload = _payload(policy="pi05", max_epochs=8, snapflow_enabled=True, snapflow_distill_epochs=3)
        context = _context(tmp_path, payload, model=_model(tmp_path / "m", policy="pi05"))

        spec = build_spec(context)
        assert spec.snapflow_start_epoch == 8
        assert spec.max_epochs == 11


class TestLocalTrainingBackend:
    @pytest.mark.anyio
    async def test_train_runs_the_shared_job_with_the_jobs_paths(self, tmp_path):
        context = _context(tmp_path, _payload())

        with patch("training.run_training_job") as mock_run:
            await LocalTrainingBackend().train(context)

        mock_run.assert_called_once()
        spec, kwargs = mock_run.call_args.args[0], mock_run.call_args.kwargs
        assert spec.model_dump(exclude={"run_options"}) == build_spec(context).model_dump(exclude={"run_options"})
        assert kwargs["dataset_root"] == context.snapshot.path
        assert kwargs["output_dir"] == context.output_dir
        assert kwargs["cache_dir"] == context.cache_dir
        assert spec.run_options.resume_from is None

    @pytest.mark.anyio
    async def test_train_resumes_from_the_base_models_checkpoint(self, tmp_path):
        base_dir = tmp_path / "base"
        base_dir.mkdir()
        base_model = _model(base_dir, policy="act")
        context = _context(tmp_path, _payload(base_model_id=base_model.id), base_model=base_model)

        with patch("training.run_training_job") as mock_run:
            await LocalTrainingBackend().train(context)

        assert mock_run.call_args.args[0].run_options.resume_from == base_dir / CHECKPOINT_NAME

    @pytest.mark.anyio
    async def test_train_passes_the_persisted_huggingface_token(self, tmp_path):
        context = _context(tmp_path, _payload())
        settings = MagicMock()
        settings.huggingface.hf_token = SecretStr("hf-secret")

        with (
            patch("training.run_training_job") as mock_run,
            patch(f"{LOCAL}.get_settings", return_value=settings),
        ):
            await LocalTrainingBackend().train(context)

        token = mock_run.call_args.args[0].run_options.hf_token
        assert token is not None
        assert token.get_secret_value() == "hf-secret"

    @pytest.mark.anyio
    @pytest.mark.parametrize("configured_token", [None, SecretStr("")])
    async def test_train_falls_back_to_huggingface_token_environment_variable(
        self, tmp_path, monkeypatch, configured_token
    ):
        context = _context(tmp_path, _payload())
        settings = MagicMock()
        settings.huggingface.hf_token = configured_token
        monkeypatch.setenv("HF_TOKEN", "hf-legacy")

        with (
            patch("training.run_training_job") as mock_run,
            patch(f"{LOCAL}.get_settings", return_value=settings),
        ):
            await LocalTrainingBackend().train(context)

        token = mock_run.call_args.args[0].run_options.hf_token
        assert token is not None
        assert token.get_secret_value() == "hf-legacy"

    @pytest.mark.anyio
    async def test_train_without_a_snapshot_is_rejected(self, tmp_path):
        context = _context(tmp_path, _payload())
        context.snapshot = None

        with pytest.raises(ValueError, match="snapshot"):
            await LocalTrainingBackend().train(context)

    @pytest.mark.anyio
    async def test_progress_is_capped_below_completion(self, tmp_path):
        """The worker owns the final 100, so a running report must stay under it."""
        context = _context(tmp_path, _payload())

        with patch("training.run_training_job") as mock_run:
            await LocalTrainingBackend().train(context)
        mock_run.call_args.kwargs["report"](100, "Exporting", {})

        context.progress.assert_called_once_with(99, message="Exporting", extra_info={})


_FAKE_LOCAL_DDP = r"""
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
    emit({"type": "progress", "progress": 100, "message": os.environ.get("HF_TOKEN"), "extra_info": request})
    emit({"type": "completed"})
elif mode == "visible":
    emit({"type": "progress", "progress": 50, "message": os.environ.get("CUDA_VISIBLE_DEVICES"), "extra_info": {}})
    emit({"type": "completed"})
elif mode == "wait-keep":
    emit({"type": "progress", "progress": 10, "message": "training", "extra_info": {}})
    deadline = time.monotonic() + 5
    while not (keep_stop_path and os.path.exists(keep_stop_path)):
        if time.monotonic() >= deadline:
            emit({"type": "failed", "error": "timed out waiting for keep_stop", "rank": 0})
            sys.exit(1)
        time.sleep(0.02)
    emit({"type": "progress", "progress": 80, "message": "kept", "extra_info": {}})
    emit({"type": "completed"})
elif mode == "fail":
    sys.stderr.write("Traceback (most recent call last):\nRuntimeError: CUDA out of memory\n")
    sys.stderr.flush()
    emit({"type": "failed", "error": "CUDA out of memory", "rank": 0})
    sys.exit(1)
elif mode == "rank-fail":
    emit({"type": "failed", "error": "CUDA out of memory", "rank": 1})
    emit({"type": "failed", "error": "NCCL communicator was aborted", "rank": 0})
    sys.exit(1)
elif mode == "crash":
    sys.exit(3)
elif mode == "straggler":
    code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(600)"
    child = subprocess.Popen([sys.executable, "-c", code, *markers], start_new_session=True)
    time.sleep(0.5)
    save_child_pid(child)
    emit({"type": "progress", "progress": 5, "message": "started", "extra_info": {}})
    time.sleep(600)
"""


def _process_running(pid: int) -> bool:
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


def _cuda_devices(count: int) -> list[DeviceInfo]:
    return [DeviceInfo(type=DeviceType.CUDA, name=f"GPU {i}", memory=24_000_000_000, index=i) for i in range(count)]


class TestLocalDdp:
    @pytest.fixture
    def ddp_env(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(local_backend, "_DDP_POLL_S", 0.05)
        monkeypatch.setattr(local_backend, "_DDP_TERMINATE_GRACE_S", 1.5)
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        settings = MagicMock()
        settings.cache_dir = tmp_path / "cache"
        settings.huggingface.hf_token = SecretStr("hf-local-secret")
        mode: dict[str, object] = {"value": "complete"}

        def fake_command(job_id, request_path, events_path, *, nproc, keep_stop_path=None):
            mode["nproc"] = nproc
            markers = ["-m", LOCAL_DDP_ENTRY_MODULE, "--job-id", job_id]
            return [
                sys.executable,
                "-c",
                _FAKE_LOCAL_DDP,
                str(request_path),
                str(events_path),
                str(keep_stop_path or ""),
                str(mode["value"]),
                *markers,
            ]

        with (
            patch(f"{LOCAL}.get_settings", return_value=settings),
            patch(f"{LOCAL}.ddp_entry.build_command", side_effect=fake_command),
            patch("services.system_service.SystemService.get_training_devices", return_value=_cuda_devices(4)),
        ):
            yield settings, mode

    @staticmethod
    def _ddp_context(
        tmp_path: Path,
        *,
        device: dict | None = None,
        should_stop=lambda: False,
        should_keep_checkpoints=lambda: False,
    ) -> TrainingContext:
        ctx = _context(tmp_path, _payload(device=device or {"type": "cuda", "all_devices": True}))
        ctx.job = MagicMock(id=uuid4())
        ctx.should_stop = should_stop
        ctx.should_keep_checkpoints = should_keep_checkpoints
        return ctx

    @pytest.mark.anyio
    async def test_all_devices_runs_under_torchrun_and_keeps_token_off_disk(self, tmp_path: Path, ddp_env) -> None:
        settings, mode = ddp_env
        context = self._ddp_context(tmp_path)

        with patch("training.run_training_job") as in_process_run:
            await LocalTrainingBackend().train(context)

        in_process_run.assert_not_called()
        assert mode["nproc"] == 4
        # Progress is capped at 99 by _reporter, HF_TOKEN arrives via env, never on disk.
        context.progress.assert_called_once()
        progress_val = context.progress.call_args.args[0]
        message = context.progress.call_args.kwargs["message"]
        request_on_disk = context.progress.call_args.kwargs["extra_info"]
        assert progress_val == 99
        assert message == "hf-local-secret"
        assert "hf_token" not in request_on_disk["spec"]["run_options"]
        assert request_on_disk["spec"]["all_devices"] is True
        assert request_on_disk["dataset_root"] == str(context.snapshot.path)
        assert request_on_disk["output_dir"] == str(context.output_dir)
        assert request_on_disk["cache_dir"] == str(context.cache_dir)
        assert not (settings.cache_dir / "ddp" / str(context.job.id)).exists()

    @pytest.mark.anyio
    async def test_device_indices_sets_cuda_visible_devices_and_nproc(self, tmp_path: Path, ddp_env) -> None:
        _settings, mode = ddp_env
        mode["value"] = "visible"
        context = self._ddp_context(tmp_path, device={"type": "cuda", "indices": [1, 3]})

        await LocalTrainingBackend().train(context)

        assert mode["nproc"] == 2
        assert context.progress.call_args.kwargs["message"] == "1,3"

    @pytest.mark.anyio
    async def test_device_indices_maps_through_parent_cuda_visible_devices(
        self, tmp_path: Path, ddp_env, monkeypatch
    ) -> None:
        _settings, mode = ddp_env
        mode["value"] = "visible"
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
        context = self._ddp_context(tmp_path, device={"type": "cuda", "indices": [0, 2]})

        await LocalTrainingBackend().train(context)

        assert mode["nproc"] == 2
        assert context.progress.call_args.kwargs["message"] == "4,6"

    @pytest.mark.anyio
    async def test_device_indices_with_missing_gpu_fails_before_launch(self, tmp_path: Path, ddp_env) -> None:
        settings, mode = ddp_env
        context = self._ddp_context(tmp_path, device={"type": "cuda", "indices": [0, 5]})

        with pytest.raises(RuntimeError, match="no CUDA device 5"):
            await LocalTrainingBackend().train(context)

        assert "nproc" not in mode
        assert not (settings.cache_dir / "ddp" / str(context.job.id)).exists()

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        "device",
        [{"type": "cuda", "all_devices": True}, {"type": "cuda", "indices": [1, 3]}],
    )
    async def test_keep_checkpoints_touches_sentinel_and_completes_cleanly(
        self, tmp_path: Path, ddp_env, device: dict
    ) -> None:
        settings, mode = ddp_env
        mode["value"] = "wait-keep"
        seen: list[tuple[int, str | None]] = []
        context = self._ddp_context(
            tmp_path,
            device=device,
            should_keep_checkpoints=lambda: bool(seen),
        )
        context.progress = lambda p, *, message=None, **_kw: seen.append((p, message))

        await LocalTrainingBackend().train(context)

        assert (80, "kept") in seen
        assert not (settings.cache_dir / "ddp" / str(context.job.id)).exists()

    @pytest.mark.anyio
    async def test_keep_checkpoints_requested_before_launch_touches_sentinel_immediately(
        self, tmp_path: Path, ddp_env
    ) -> None:
        _settings, mode = ddp_env
        mode["value"] = "wait-keep"
        context = self._ddp_context(tmp_path, should_keep_checkpoints=lambda: True)

        await LocalTrainingBackend().train(context)

        assert any(call.kwargs.get("message") == "kept" for call in context.progress.call_args_list)

    @pytest.mark.anyio
    async def test_rank_failure_and_stderr_traceback_are_surfaced(self, tmp_path: Path, ddp_env) -> None:
        _settings, mode = ddp_env
        mode["value"] = "fail"
        captured: list[str] = []
        sink_id = logger.add(lambda msg: captured.append(str(msg)), level="WARNING")
        try:
            with pytest.raises(RuntimeError, match=r"^CUDA out of memory$"):
                await LocalTrainingBackend().train(self._ddp_context(tmp_path))
        finally:
            logger.remove(sink_id)

        assert any("Traceback (most recent call last):" in line for line in captured)

    @pytest.mark.anyio
    async def test_non_zero_rank_failure_includes_rank_number(self, tmp_path: Path, ddp_env) -> None:
        _settings, mode = ddp_env
        mode["value"] = "rank-fail"

        with pytest.raises(RuntimeError, match=r"^GPU rank 1: CUDA out of memory$"):
            await LocalTrainingBackend().train(self._ddp_context(tmp_path))

    @pytest.mark.anyio
    async def test_exit_without_event_reports_exit_code(self, tmp_path: Path, ddp_env) -> None:
        _settings, mode = ddp_env
        mode["value"] = "crash"

        with pytest.raises(RuntimeError, match="exited with code 3"):
            await LocalTrainingBackend().train(self._ddp_context(tmp_path))

    @pytest.mark.anyio
    async def test_cancel_kills_straggler_rank_in_its_own_session(self, tmp_path: Path, ddp_env) -> None:
        settings, mode = ddp_env
        mode["value"] = "straggler"
        seen_progress: list[int] = []
        context = self._ddp_context(
            tmp_path,
            should_stop=lambda: bool(seen_progress),
            should_keep_checkpoints=lambda: bool(seen_progress),
        )
        context.progress = lambda p, **_kw: seen_progress.append(p)

        with pytest.raises(TrainingCanceledError):
            await LocalTrainingBackend().train(context)

        assert not (settings.cache_dir / "ddp" / str(context.job.id)).exists()
        child_pid = int((settings.cache_dir / "ddp" / "child.pid").read_text())
        assert not _process_running(child_pid)

    @pytest.mark.anyio
    async def test_fewer_than_two_cuda_devices_fails_before_launch(self, tmp_path: Path, ddp_env) -> None:
        with (
            patch("services.system_service.SystemService.get_training_devices", return_value=_cuda_devices(1)),
            pytest.raises(RuntimeError, match="at least 2 CUDA devices"),
        ):
            await LocalTrainingBackend().train(self._ddp_context(tmp_path))
