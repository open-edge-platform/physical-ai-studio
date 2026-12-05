# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the trainer's job cancellation endpoint."""

from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from trainer.api import router
from trainer.schemas import JobState, TrainerJobStatus


@pytest.mark.parametrize(
    ("payload", "action", "status_code"),
    [
        (None, "request_cancel", 200),
        ({"keep_checkpoints": False}, "request_cancel", 200),
        ({"keep_checkpoints": True}, "request_stop_and_keep", 200),
        ({"keep_checkpoint": True}, None, 422),
        ({"keep_checkpoints": "false"}, None, 422),
    ],
)
def test_cancel_job(payload, action, status_code) -> None:
    job_id = uuid4()
    manager = MagicMock()
    manager.store.get.return_value = JobState(remote_job_id=job_id, status=TrainerJobStatus.RUNNING)
    app = FastAPI()
    app.include_router(router)
    app.state.queue_manager = manager

    response = TestClient(app).post(f"/jobs/{job_id}/cancel", json=payload)

    assert response.status_code == status_code
    for method in ("request_cancel", "request_stop_and_keep"):
        callback = getattr(manager, method)
        if method == action:
            callback.assert_called_once_with(str(job_id))
        else:
            callback.assert_not_called()
