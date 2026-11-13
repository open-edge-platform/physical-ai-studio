# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Training execution for the trainer service.

Delegates the training run itself to :func:`training.run_training_job`, the
same call the studio uses for in-process training, so a policy trains
identically here and there. This module owns only what is specific to serving
jobs remotely: where the uploaded snapshot lives, cleaning it up afterwards, and
zipping the result for download.
"""

from __future__ import annotations

import shutil
import zipfile
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from trainer.settings import get_settings

if TYPE_CHECKING:
    from pathlib import Path

    from trainer.schemas import SubmitJobRequest


ProgressFn = Callable[[int, str | None, dict[str, Any] | None], None]
StopFn = Callable[[], bool]


class JobCanceledError(Exception):
    """Raised when a job stops because cancellation was requested.

    Distinct from a genuine failure: the queue worker marks the job CANCELED and
    logs at info level instead of dumping an error traceback.
    """


class TrainerRunner:
    """Run a single training job end to end."""

    def run(
        self,
        job_id: str,
        request: SubmitJobRequest,
        *,
        should_stop: StopFn,
        report: ProgressFn,
        should_keep_checkpoints: StopFn = lambda: False,
    ) -> Path:
        """Execute training and return the path to the model archive.

        In a multi-device (DDP) job this is global rank 0's path: it owns the
        uploaded dataset and the model output. Every other rank calls
        :meth:`train_worker_rank` instead.
        """
        snapshot_dir, model_dir, cache_dir = self._job_paths(job_id)
        report(0, "Dataset ready", None)

        try:
            self._train(
                request,
                snapshot_dir,
                model_dir,
                cache_dir,
                should_stop=should_stop,
                should_keep_checkpoints=should_keep_checkpoints,
                report=report,
            )
        finally:
            self._cleanup_uploaded_dataset(job_id)

        return archive_model(job_id, model_dir, report=report)

    def train_worker_rank(
        self,
        job_id: str,
        request: SubmitJobRequest,
        *,
        should_keep_checkpoints: StopFn = lambda: False,
    ) -> None:
        """Take part in a multi-device job as a rank other than 0.

        Trains alongside rank 0 on the same paths, but reports nothing, leaves
        the uploaded dataset in place (rank 0 may still be reading it), and
        never archives: ``run_training_job`` only publishes ``model_dir`` on
        rank 0, so there is nothing here to archive.
        """
        snapshot_dir, model_dir, cache_dir = self._job_paths(job_id)
        self._train(
            request,
            snapshot_dir,
            model_dir,
            cache_dir,
            should_stop=lambda: False,
            should_keep_checkpoints=should_keep_checkpoints,
            report=lambda _progress, _message, _extra: None,
        )

    @staticmethod
    def _job_paths(job_id: str) -> tuple[Path, Path, Path]:
        """Return a job's dataset, model, and checkpoint cache directories, creating the cache."""
        settings = get_settings()
        cache_dir = settings.storage_dir / "cache" / job_id
        cache_dir.mkdir(parents=True, exist_ok=True)
        return settings.datasets_dir / job_id, settings.models_dir / job_id, cache_dir

    @staticmethod
    def _cleanup_uploaded_dataset(job_id: str) -> None:
        """Remove the uploaded dataset once the job no longer needs it."""
        dataset_dir = get_settings().datasets_dir / job_id
        if dataset_dir.exists():
            shutil.rmtree(dataset_dir, ignore_errors=True)

    @staticmethod
    def cleanup_job_outputs(job_id: str) -> None:
        """Remove a job's model output and checkpoint cache from disk.

        Called for jobs that end up FAILED or CANCELED: they have no artifact
        worth keeping, so nothing should be left behind on the trainer's disk.
        A job canceled mid-training in particular can leave its checkpoint
        cache directory unmoved since the move only happens on a successful
        finish, so this must clean up both directories.
        """
        settings = get_settings()
        for path in (settings.models_dir / job_id, settings.storage_dir / "cache" / job_id):
            if path.exists():
                shutil.rmtree(path, ignore_errors=True)

    @staticmethod
    def _train(
        request: SubmitJobRequest,
        snapshot_dir: Path,
        model_dir: Path,
        cache_dir: Path,
        *,
        should_stop: StopFn,
        should_keep_checkpoints: StopFn,
        report: ProgressFn,
    ) -> None:
        """Run the shared training job and translate cancellation into an error.

        ``run_training_job`` reports a canceled run by returning without an
        artifact; the queue worker distinguishes CANCELED from FAILED by
        exception type, so the cancellation is re-raised here.
        """
        from training import run_training_job

        run_training_job(
            request.spec,
            dataset_root=snapshot_dir,
            output_dir=model_dir,
            cache_dir=cache_dir,
            report=report,
            should_stop=should_stop,
            should_keep_checkpoints=should_keep_checkpoints,
        )

        if should_stop():
            msg = "Training canceled"
            raise JobCanceledError(msg)


def archive_model(job_id: str, model_dir: Path, *, report: ProgressFn) -> Path:
    """Zip the model directory, reporting progress as each file is added.

    Uses ``ZIP_STORED`` (no compression) rather than ``ZIP_DEFLATED``:
    checkpoints and exported weights (float32/bf16 tensors, ONNX/OpenVINO
    artifacts) barely compress, so DEFLATE burns single-threaded CPU time
    for negligible size savings — for a large multi-backend export (e.g. a
    VLA policy exporting torch + ONNX + OpenVINO) that can turn a
    multi-minute step into tens of minutes with no visible progress.
    """
    archives_dir = get_settings().archives_dir
    archives_dir.mkdir(parents=True, exist_ok=True)
    archive_path = archives_dir / f"{job_id}.zip"

    files = [path for path in model_dir.rglob("*") if path.is_file()]
    total = len(files) or 1
    with zipfile.ZipFile(archive_path, mode="w", compression=zipfile.ZIP_STORED) as archive:
        for index, path in enumerate(files, start=1):
            archive.write(path, arcname=path.relative_to(model_dir))
            report(100, f"Archiving model ({index}/{total})", None)

    return archive_path
