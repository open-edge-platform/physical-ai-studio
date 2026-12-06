# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for trainer request validation."""

from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from trainer.schemas import DatasetTransfer, SubmitJobRequest
from training import TrainingJobSpec


def test_http_request_defaults() -> None:
    request = SubmitJobRequest(spec=TrainingJobSpec(policy="act"))
    assert request.dataset_transfer == DatasetTransfer.HTTP


def test_spec_defaults_come_from_the_library() -> None:
    """The wire format must not restate the library's training defaults."""
    request = SubmitJobRequest.model_validate({"spec": {"policy": "act"}})
    assert request.spec == TrainingJobSpec(policy="act")


def test_policy_name_is_validated_at_submission_not_when_reading_stored_requests() -> None:
    """A new policy can be added without changing the trainer wire schema."""
    assert SubmitJobRequest(spec=TrainingJobSpec(policy="new-policy")).spec.policy == "new-policy"


def test_unknown_spec_field_rejected() -> None:
    """A stray field is a client/server mismatch, not something to ignore."""
    with pytest.raises(ValidationError):
        SubmitJobRequest.model_validate({"spec": {"policy": "act", "learning_rate": 0.1}})


def test_protocol_1_request_rejected() -> None:
    """A protocol-1 body (untyped payload + policy) is no longer accepted."""
    with pytest.raises(ValidationError):
        SubmitJobRequest.model_validate({"payload": {"max_steps": 100}, "policy": "act"})


def test_hf_token_accepted_but_excluded_from_dump() -> None:
    """The token must never be written to the job store's persisted JSON."""
    request = SubmitJobRequest(spec=TrainingJobSpec(policy="act"), hf_token=SecretStr("hf-secret"))

    assert request.hf_token is not None
    assert request.hf_token.get_secret_value() == "hf-secret"
    # `spec.run_options.hf_token` is a distinct field of the same name; only the
    # top-level `SubmitJobRequest.hf_token` is checked here.
    assert "hf_token" not in request.model_dump()
    assert "hf-secret" not in request.model_dump_json()


def test_wandb_api_key_accepted_but_excluded_from_dump() -> None:
    request = SubmitJobRequest(spec=TrainingJobSpec(policy="act"), wandb_api_key=SecretStr("wandb-secret"))

    assert request.wandb_api_key is not None
    assert request.wandb_api_key.get_secret_value() == "wandb-secret"
    assert "wandb_api_key" not in request.model_dump()
    assert "wandb-secret" not in request.model_dump_json()
