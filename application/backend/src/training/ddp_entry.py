# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Entry point for one local multi-device (DDP) training job, launched under ``torchrun``.

Studio runs single-device local jobs in a thread inside ``TrainingWorker``. A
DDP job cannot run there: Lightning's default DDP launcher re-executes
``sys.argv`` once per extra device, and ``ddp_spawn`` cannot pickle the
progress and cancel callbacks. Under ``torchrun`` every rank is already its own
process, so Lightning launches nothing and every rank simply calls
:func:`~training.job.run_training_job`.

Global rank 0 reports progress to :class:`~training.ddp.EventLog`, publishes
``output_dir``, exports the policy, and writes ``completed``. Every rank writes
a ``failed`` event with its rank before exiting via ``os._exit(1)`` so NCCL
shutdown cannot hang while other ranks wait in a collective.

Discard cancellation stops ``torchrun`` and every rank directly. Keep-checkpoints
instead touches a sentinel file (``--keep-stop-file``) polled by every rank;
:func:`~training.job.run_training_job` reduces that decision across ranks so all
ranks exit ``fit()`` on the same step before finalizing checkpoints.

The Hugging Face token is read from ``HF_TOKEN`` in the environment, never from
the request file.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from loguru import logger
from pydantic import BaseModel, SecretStr

from training import TrainingJobSpec
from training.ddp import EventLog, build_torchrun_command

LOCAL_DDP_ENTRY_MODULE = "training.ddp_entry"


def _never() -> bool:
    return False


class LocalDdpRequest(BaseModel):
    """Inputs for one local DDP training job, serialized to ``request.json``."""

    spec: TrainingJobSpec
    dataset_root: Path
    output_dir: Path
    cache_dir: Path


def build_command(
    job_id: str,
    request_path: Path,
    events_path: Path,
    *,
    nproc: int,
    keep_stop_path: Path | None = None,
) -> list[str]:
    """Return the ``torchrun`` command line that runs one local DDP job on ``nproc`` devices."""
    return build_torchrun_command(
        LOCAL_DDP_ENTRY_MODULE,
        job_id,
        request_path,
        events_path,
        nproc=nproc,
        keep_stop_path=keep_stop_path,
    )


def load_request(path: Path) -> LocalDdpRequest:
    """Load a local DDP request, taking the Hugging Face token from the environment."""
    request = LocalDdpRequest.model_validate_json(path.read_text(encoding="utf-8"))
    token = os.environ.get("HF_TOKEN") or None
    request.spec.run_options.hf_token = SecretStr(token) if token else None
    return request


def run(
    request: LocalDdpRequest,
    events: EventLog,
    *,
    rank: int,
    keep_stop_file: Path | None = None,
) -> None:
    """Run this rank's share of a local DDP job.

    Raises:
        Exception: Whatever training raised, after a ``failed`` event for this
            rank is written.
    """
    from training import run_training_job

    should_keep = keep_stop_file.exists if keep_stop_file is not None else _never
    report = events.progress if rank == 0 else (lambda _progress, _message, _extra: None)
    try:
        run_training_job(
            request.spec,
            dataset_root=request.dataset_root,
            output_dir=request.output_dir,
            cache_dir=request.cache_dir,
            report=report,
            should_stop=lambda: False,
            should_keep_checkpoints=should_keep,
        )
    except Exception as exc:
        events.failed(str(exc) or type(exc).__name__, rank=rank)
        raise
    if rank == 0:
        events.completed()


def _setup_logging() -> None:
    """Route loguru and stdlib logging to stderr so the parent worker captures them."""
    logger.remove()
    logger.add(sys.stderr, level="INFO")
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, force=True)


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run this rank's share of the local DDP job."""
    parser = argparse.ArgumentParser(description="Run one local multi-device training job (launched by torchrun).")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--keep-stop-file", type=Path, default=None)
    args = parser.parse_args(argv)

    rank = int(os.environ.get("RANK", "0"))
    _setup_logging()
    logger.info("Local DDP job {} rank {}/{} starting", args.job_id, rank, os.environ.get("WORLD_SIZE", "1"))
    try:
        run(
            load_request(args.request),
            EventLog(args.events),
            rank=rank,
            keep_stop_file=args.keep_stop_file,
        )
    except Exception:
        # The failure is in the events file; exit without interpreter shutdown to avoid NCCL hangs.
        logger.exception("Local DDP job {} rank {} failed", args.job_id, rank)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    logger.info("Local DDP job {} rank {} finished", args.job_id, rank)


if __name__ == "__main__":
    main()
