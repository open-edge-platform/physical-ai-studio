# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Reattach-aware orphan reconciliation for remote training jobs."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest

from schemas.base_job import JobStatus
from schemas.job import LocalTrainJobPayload, RemoteTrainJobPayload, TrainJobPayload
from services.training_service import TrainingService

MODULE = "services.training_service"


def _payload(*, remote_job_id: UUID | None = None) -> TrainJobPayload:
    return RemoteTrainJobPayload(
        project_id=uuid4(),
        dataset_id=uuid4(),
        policy="act",
        model_name="m",
        remote_trainer_id=uuid4(),
        remote_trainer_url="https://trainer.test",
        remote_job_id=remote_job_id,
    )


def _job(payload: TrainJobPayload) -> MagicMock:
    job = MagicMock()
    job.id = uuid4()
    job.payload = payload
    return job


class TestReattachOrphans:
    @pytest.mark.anyio
    async def test_remote_running_job_with_remote_id_is_requeued(self):
        """A RUNNING remote job that recorded its remote id is requeued, not failed."""
        job = _job(_payload(remote_job_id=uuid4()))

        service = MagicMock()
        service.get_job_list = AsyncMock(return_value=[job])
        service.update_job_status = AsyncMock(return_value=MagicMock())

        reconciled = await TrainingService.abort_orphan_jobs(service)

        assert reconciled == [service.update_job_status.return_value]
        service.update_job_status.assert_awaited_once()
        assert service.update_job_status.call_args.kwargs["status"] == JobStatus.PENDING

    @pytest.mark.anyio
    async def test_remote_running_job_without_remote_id_is_failed(self):
        """A RUNNING remote job that never got a remote id cannot resume and is failed."""
        job = _job(_payload(remote_job_id=None))

        service = MagicMock()
        service.get_job_list = AsyncMock(return_value=[job])
        service.update_job_status = AsyncMock(return_value=MagicMock())

        reconciled = await TrainingService.abort_orphan_jobs(service)

        assert reconciled == [service.update_job_status.return_value]
        assert service.update_job_status.call_args.kwargs["status"] == JobStatus.FAILED

    @pytest.mark.anyio
    async def test_local_job_always_fails_orphans(self):
        """A local job cannot reattach, even if a stale remote id is present."""
        payload = LocalTrainJobPayload(
            project_id=uuid4(),
            dataset_id=uuid4(),
            policy="act",
            model_name="m",
            remote_job_id=uuid4(),
        )
        job = _job(payload)

        service = MagicMock()
        service.get_job_list = AsyncMock(return_value=[job])
        service.update_job_status = AsyncMock(return_value=MagicMock())

        reconciled = await TrainingService.abort_orphan_jobs(service)

        assert reconciled == [service.update_job_status.return_value]
        assert service.update_job_status.call_args.kwargs["status"] == JobStatus.FAILED

    def test_reattachable_remote_job_id_reads_dict_payload(self):
        """Payloads persisted as plain dicts are also understood."""
        job = MagicMock()
        remote_job_id = uuid4()
        job.payload = {"training_target": "remote", "remote_job_id": str(remote_job_id)}
        reference = TrainingService._reattachable_remote_job_id(job)
        assert reference is not None and reference.type == "http" and reference.id == remote_job_id

        job.payload = {"training_target": "remote", "remote_job_id": "not-a-uuid"}
        assert TrainingService._reattachable_remote_job_id(job) is None
        job.payload = {"training_target": "remote", "remote_job_id": None}
        assert TrainingService._reattachable_remote_job_id(job) is None

        job.payload = {"training_target": "local", "remote_job_id": str(remote_job_id)}
        assert TrainingService._reattachable_remote_job_id(job) is None

    @pytest.mark.anyio
    async def test_excluded_job_ids_are_skipped_even_without_a_remote_id(self):
        """A job another recovery pass already handled is never re-judged here."""
        payload = _payload(remote_job_id=None)
        job = _job(payload)

        service = MagicMock()
        service.get_job_list = AsyncMock(return_value=[job])
        service.update_job_status = AsyncMock(return_value=MagicMock())

        reconciled = await TrainingService.abort_orphan_jobs(service, exclude_job_ids={job.id})

        assert reconciled == []
        service.update_job_status.assert_not_awaited()
