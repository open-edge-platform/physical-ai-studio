# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""In-process training backend using torch/Lightning.

This is an adapter, not a training implementation: it maps a `TrainingContext`
onto a `training.TrainingJobSpec` and hands it to `training.run_training_job`,
the same runner the trainer service uses. Keeping the training logic in one
place is what stops the local and remote paths from drifting apart.

Imports of `physicalai`, torch, and Lightning are deferred to call time so this
module can be imported in environments without the `[train]` extra installed.
"""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger
from pydantic import SecretStr

from schemas.hardware import DeviceType
from services.training_backends.base import TrainingCanceledError
from settings import get_settings
from training import ddp_entry
from training.ddp import DDP_POLL_S, DDP_TERMINATE_GRACE_S, DdpRunConfig, run_ddp_subprocess, visible_devices_for
from training.log_format import render_progress_log

if TYPE_CHECKING:
    from collections.abc import Callable

    from services.training_backends.base import TrainingContext
    from training import TrainingJobSpec

_DDP_POLL_S = DDP_POLL_S
_DDP_TERMINATE_GRACE_S = DDP_TERMINATE_GRACE_S


def _ddp_launch(spec: TrainingJobSpec) -> tuple[int, dict[str, str]]:
    """Return the process count and environment for a local multi-device job's ``torchrun``.

    An ``all_devices`` job gets one process per local CUDA device. A
    ``device_indices`` job gets one per chosen device, and ``CUDA_VISIBLE_DEVICES``
    hides the rest.

    Raises:
        RuntimeError: If this machine lacks the CUDA devices the job needs.
    """
    from services.system_service import SystemService

    reported = sorted(
        device.index
        for device in SystemService.get_training_devices()
        if device.type == DeviceType.CUDA and device.index is not None
    )
    env = dict(os.environ)
    indices = spec.device_indices
    if indices is None:
        if len(reported) < 2:
            msg = f"Multi-device training needs at least 2 CUDA devices, but this machine reports {len(reported)}"
            raise RuntimeError(msg)
        return len(reported), env
    missing = [index for index in indices if index not in reported]
    if missing:
        msg = (
            f"This machine has no CUDA device {', '.join(str(index) for index in missing)} "
            f"(it reports {', '.join(str(index) for index in reported) or 'none'})"
        )
        raise RuntimeError(msg)
    try:
        env["CUDA_VISIBLE_DEVICES"] = visible_devices_for(indices, os.environ.get("CUDA_VISIBLE_DEVICES"))
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    return len(indices), env


class LocalTrainingBackend:
    """Train in the worker process with Lightning, or via ``torchrun`` for local DDP."""

    async def train(self, context: TrainingContext) -> None:
        """Run Lightning training, save, and export into the model directory."""
        from training import RunOptions, run_training_job

        if context.snapshot is None:
            raise ValueError("Local training requires a dataset snapshot")

        spec = build_spec(context)
        spec.run_options = RunOptions(
            resume_from=_resume_checkpoint(context),
            hf_token=resolve_hf_token(),
        )
        if spec.is_multi_device:
            await self._run_ddp(context, spec, dataset_root=Path(context.snapshot.path))
            return
        await asyncio.to_thread(
            run_training_job,
            spec,
            dataset_root=context.snapshot.path,
            output_dir=context.output_dir,
            cache_dir=context.cache_dir,
            report=self._reporter(context),
            should_stop=context.should_stop,
            should_keep_checkpoints=context.should_keep_checkpoints,
        )

    async def _run_ddp(self, context: TrainingContext, spec: TrainingJobSpec, *, dataset_root: Path) -> None:
        """Run a multi-device local job under ``torchrun`` and mirror its events."""
        job_id = str(context.job.id)
        job_dir = get_settings().cache_dir / "ddp" / job_id
        try:
            nproc, env = _ddp_launch(spec)

            job_dir.mkdir(parents=True, exist_ok=True)
            request_path, events_path, keep_stop_path = (
                job_dir / "request.json",
                job_dir / "events.jsonl",
                job_dir / "keep_stop",
            )
            request = ddp_entry.LocalDdpRequest(
                spec=spec,
                dataset_root=dataset_root,
                output_dir=context.output_dir,
                cache_dir=context.cache_dir,
            )
            request_path.write_text(
                request.model_dump_json(exclude={"spec": {"run_options": {"hf_token"}}}),
                encoding="utf-8",
            )
            events_path.unlink(missing_ok=True)

            if spec.run_options.hf_token is not None:
                env["HF_TOKEN"] = spec.run_options.hf_token.get_secret_value()
            else:
                env.pop("HF_TOKEN", None)

            command = ddp_entry.build_command(
                job_id, request_path, events_path, nproc=nproc, keep_stop_path=keep_stop_path
            )
            logger.info(
                "Starting local multi-device job {} on {} CUDA devices{}",
                job_id,
                nproc,
                f" (CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']})" if spec.device_indices is not None else "",
            )
            await run_ddp_subprocess(
                DdpRunConfig(
                    job_id=job_id,
                    entry_module=ddp_entry.LOCAL_DDP_ENTRY_MODULE,
                    command=command,
                    events_path=events_path,
                    env=env,
                    keep_stop_path=keep_stop_path,
                    poll_s=_DDP_POLL_S,
                    grace_s=_DDP_TERMINATE_GRACE_S,
                    forward_stderr=True,
                ),
                report=self._reporter(context),
                should_stop=context.should_stop,
                should_keep_checkpoints=context.should_keep_checkpoints,
                canceled_error=TrainingCanceledError,
            )
        finally:
            shutil.rmtree(job_dir, ignore_errors=True)

    @staticmethod
    def _reporter(context: TrainingContext) -> Callable[[int, str | None, dict[str, Any] | None], None]:
        """Wrap the job reporter for `run_training_job`'s telemetry sink.

        Mirrors loggable telemetry to the job log using the shared renderer, so
        local runs produce the same log lines as remote ones, and caps running
        progress at 99 because the worker writes 100 on completion.
        """
        reporter = context.progress

        def report(progress: int, message: str | None, extra_info: dict[str, Any] | None) -> None:
            line = render_progress_log(extra_info) if extra_info else None
            if line is not None:
                logger.info(line)
            reporter(min(99, progress), message=message, extra_info=extra_info)

        return report


def resolve_hf_token() -> SecretStr | None:
    """Return the configured Hugging Face token, falling back to the legacy env var.

    Shared by the local backend (set directly into `RunOptions`), the
    remote/SSH backends (sent to the trainer at job submission time; see
    `services.training_backends.remote.RemoteTrainingBackend.submit_job`), and
    `api.policies.check_training_backend_huggingface_access`, so every caller resolves the same
    token the same way.
    """
    hf_token = get_settings().huggingface.hf_token
    # Fallback to Environment Variable based hf token if settings hasn't been set
    if (hf_token is None or not hf_token.get_secret_value()) and (legacy_hf_token := os.environ.get("HF_TOKEN", "")):
        hf_token = SecretStr(legacy_hf_token)
    return hf_token


def build_spec(context: TrainingContext) -> TrainingJobSpec:
    """Translate a job's payload into the shared training spec.

    Shared with the remote backend, which sends the same spec over the wire, so
    both paths train from one set of defaults instead of two.

    Args:
        context: The training job to describe.

    Returns:
        The spec describing what to train.
    """
    from training import TrainingJobSpec

    payload = context.payload
    device = payload.device
    return TrainingJobSpec(
        # A resumed run's architecture is dictated by the base model's checkpoint.
        policy=(context.base_model or context.model).policy,
        # SnapFlow distillation epochs are additive: the trainer's epoch budget
        # is the teacher run plus the distillation phase, not carved out of it.
        max_epochs=payload.total_epochs,
        batch_size=payload.batch_size,
        num_workers=payload.num_workers,
        val_split=payload.val_split,
        precision=str(payload.precision),
        compile_model=payload.compile_model,
        augment_images=payload.augment_images,
        auto_scale_batch_size=payload.auto_scale_batch_size,
        lora_enabled=payload.lora_enabled,
        lora_rank=payload.lora_rank,
        lora_alpha=payload.lora_alpha,
        lora_dropout=payload.lora_dropout,
        lora_use_dora=payload.lora_use_dora,
        snapflow_start_epoch=payload.snapflow_start_epoch,
        device_type=str(device.type) if device else None,
        device_index=device.index if device else None,
        all_devices=device.all_devices if device else False,
        device_indices=device.indices if device else None,
        # Historical payloads keep their original keys; normalize only the execution spec.
        image_key_reorder_map={
            key.removeprefix("observation."): slot for key, slot in payload.image_key_reorder_map.items()
        },
        num_cameras=payload.num_cameras,
        export_backends=(
            [str(backend) for backend in payload.export_backends] if payload.export_backends is not None else None
        ),
    )


def _resume_checkpoint(context: TrainingContext) -> Path | None:
    """Return the base model's checkpoint to resume from, if the job has one.

    Deliberately always the plain checkpoint, never the SnapFlow one: SnapFlow
    permanently freezes the VLM backbone and switches to 1-step sampling once
    activated, baked into the checkpoint's hparams. Resuming from it would
    silently carry that into a run that never asked for SnapFlow.
    """
    from training.job import CHECKPOINT_NAME

    if context.base_model is None:
        return None
    return Path(context.base_model.path) / CHECKPOINT_NAME
