# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Training backend contract shared by local and remote implementations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from schemas import Job, Model, Snapshot
    from schemas.aws_auth import AwsAuthenticationIssue
    from schemas.job import RemoteJobId, TrainJobPayload


class TrainingCanceledError(Exception):
    """Raised by a backend when training stops because cancellation was requested.

    Distinct from a genuine failure: the worker marks the job CANCELED and logs
    at info level instead of dumping an error traceback.
    """


class TrainingSuspendedError(Exception):
    """Raised when a backend stops because the studio is shutting down, not failing.

    The remote trainer keeps running the job, so the worker must leave it
    reattachable (requeue for pickup on the next start) instead of marking it
    FAILED or canceling the remote job. Only meaningful for the remote backend.
    """


class ProgressReporter(Protocol):
    """Report training progress back to the job store and event stream."""

    def __call__(self, progress: int, *, message: str | None = None, extra_info: dict | None = None) -> None:
        """Publish a progress update.

        Args:
            progress: Completion percentage in the range 0-100.
            message: Optional human-readable status line.
            extra_info: Optional telemetry (e.g. step loss). Never used for control flow.
        """
        ...


@dataclass
class TrainingContext:
    """Inputs a backend needs to produce a trained, exported model.

    A backend must leave a fully populated model directory at ``output_dir``
    (checkpoint, logger output, and ``exports/``), report progress through
    ``progress``, and stop promptly when ``should_stop`` returns True.

    Reattach fields (remote backend only): when ``remote_job_id`` is set the
    backend reattaches to an in-flight remote job instead of submitting a new
    one (``snapshot`` may then be ``None`` since it was already delivered).
    ``on_remote_job_id`` is awaited once a fresh remote job id is known so the
    caller can persist it for restart recovery. ``should_suspend`` distinguishes
    an application shutdown (leave the remote job running) from a user
    cancellation (cancel the remote job). ``should_cancel_job`` reports whether
    *this specific job* was canceled by the user, independent of a concurrent
    application shutdown; a backend must check it before ``should_suspend`` so
    a user cancellation that happens to overlap with shutdown still cancels
    the remote job instead of being left running for reattach.
    """

    job: Job
    model: Model
    snapshot: Snapshot | None
    payload: TrainJobPayload
    base_model: Model | None
    output_dir: Path
    cache_dir: Path
    progress: ProgressReporter
    should_stop: Callable[[], bool]
    remote_job_id: RemoteJobId | None = None
    on_remote_job_id: Callable[[RemoteJobId], Awaitable[None]] | None = None
    should_suspend: Callable[[], bool] = field(default=lambda: False)
    should_cancel_job: Callable[[], bool] = field(default=lambda: False)
    should_keep_checkpoints: Callable[[], bool] = field(default=lambda: False)
    on_authentication_issue: Callable[[AwsAuthenticationIssue | None], Awaitable[None]] | None = None


@runtime_checkable
class TrainingBackend(Protocol):
    """Strategy that trains a model described by a `TrainingContext`."""

    async def train(self, context: TrainingContext) -> None:
        """Train and export the model, raising on failure."""
        ...
