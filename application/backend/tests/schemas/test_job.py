# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for strict training requests and backward-compatible saved payloads.

Local training and the direct-URL remote trainer registry (which also covers
an SSH-tunneled trainer) are mutually exclusive targets, each modeled as its
own request class (`LocalTrainJobRequest`, `RemoteTrainJobRequest`). A request
can never express two targets at once: a target's fields simply don't exist
on another target's class, and `extra="forbid"` rejects any attempt to pass
them in anyway.
"""

from uuid import uuid4

import pytest
from pydantic import ValidationError

from schemas.job import LocalTrainJobRequest as LocalTrainJobPayload
from schemas.job import RemoteTrainJobRequest as RemoteTrainJobPayload
from schemas.job import TrainingTarget, TrainJobPayloadAdapter, TrainJobRequestAdapter
from training.budget import TrainingBudget


def _base_kwargs() -> dict:
    return {
        "project_id": uuid4(),
        "dataset_id": uuid4(),
        "policy": "act",
        "model_name": "model",
    }


@pytest.mark.parametrize(
    ("limits", "budget"),
    [
        ({}, TrainingBudget("epochs", 5)),
        ({"max_epochs": 8}, TrainingBudget("epochs", 8)),
        ({"max_steps": 100}, TrainingBudget("steps", 100)),
        ({"max_epochs": 5, "max_steps": 100}, TrainingBudget("epochs", 5)),
    ],
)
def test_training_limit_precedence(limits: dict, budget: TrainingBudget) -> None:
    payload = TrainJobRequestAdapter.validate_python({**_base_kwargs(), **limits, "training_target": "local"})
    assert payload.budget == budget
    assert (payload.max_epochs is None) != (payload.max_steps is None)
    assert TrainJobRequestAdapter.validate_json(payload.model_dump_json()) == payload


def test_remote_step_request_uses_the_same_budget() -> None:
    payload = RemoteTrainJobPayload(**_base_kwargs(), remote_trainer_id=uuid4(), max_steps=100)
    assert payload.budget == TrainingBudget("steps", 100)


@pytest.mark.parametrize("limits", [{"max_steps": 100}, {"max_epochs": 5, "max_steps": 100}, {"max_epochs": None}])
def test_historical_jobs_keep_stored_fields_and_resolve_the_epoch_budget(limits: dict) -> None:
    payload = TrainJobPayloadAdapter.validate_python(
        {**_base_kwargs(), **limits, "policy": "pi05", "training_target": "local", "snapflow_enabled": True}
    )
    assert payload.model_dump(include=set(limits)) == limits
    assert payload.budget == TrainingBudget("epochs", 5, 3)


class TestLocalTarget:
    def test_local_job_accepts_no_remote_fields(self) -> None:
        payload = LocalTrainJobPayload(**_base_kwargs())
        assert payload.training_target is TrainingTarget.LOCAL

    def test_retraining_is_rejected_only_for_new_requests(self) -> None:
        base_model_id = uuid4()
        payload = {**_base_kwargs(), "training_target": "local", "base_model_id": base_model_id}

        with pytest.raises(ValidationError, match="Retraining from a Studio model is disabled"):
            LocalTrainJobPayload(**payload)

        assert TrainJobPayloadAdapter.validate_python(payload).base_model_id == base_model_id

    @pytest.mark.parametrize(
        "extra",
        [
            {"remote_trainer_id": uuid4()},
            {"remote_trainer_url": "https://trainer.test"},
            {"remote_trainer_name": "trainer"},
        ],
    )
    def test_local_job_rejects_any_remote_field(self, extra: dict) -> None:
        with pytest.raises(ValidationError):
            LocalTrainJobPayload(**_base_kwargs(), **extra)


class TestRemoteTarget:
    def test_remote_job_requires_remote_trainer_id(self) -> None:
        with pytest.raises(ValidationError):
            RemoteTrainJobPayload(**_base_kwargs())

    def test_remote_job_accepts_direct_url_fields(self) -> None:
        payload = RemoteTrainJobPayload(
            **_base_kwargs(),
            remote_trainer_id=uuid4(),
            remote_trainer_url="https://trainer.test",
        )
        assert payload.training_target is TrainingTarget.REMOTE


class TestCameraMapping:
    """The mapping is keyed the way the policy reads its images, not the dataset."""

    def test_a_dataset_feature_key_is_reduced_to_what_the_policy_matches(self) -> None:
        """A policy sees `images.<name>` and prefixes `images.` onto the mapping it gets."""
        payload = LocalTrainJobPayload(
            **_base_kwargs(),
            image_key_reorder_map={"observation.images.gripper": 1, "observation.images.overhead": 0},
        )

        assert payload.image_key_reorder_map == {"images.gripper": 1, "images.overhead": 0}

    def test_a_bare_camera_name_is_left_alone(self) -> None:
        payload = LocalTrainJobPayload(**_base_kwargs(), image_key_reorder_map={"gripper": 1, "overhead": 0})

        assert payload.image_key_reorder_map == {"gripper": 1, "overhead": 0}


class TestJepaMode:
    @pytest.mark.parametrize("target", [LocalTrainJobPayload, RemoteTrainJobPayload])
    @pytest.mark.parametrize("enabled", [None, True, False])
    def test_mode_is_accepted_for_vla_jepa(self, target, enabled) -> None:
        kwargs = {**_base_kwargs(), "policy": "vla_jepa", "enable_world_model": enabled}
        if target is RemoteTrainJobPayload:
            kwargs["remote_trainer_id"] = uuid4()
        assert target(**kwargs).enable_world_model is enabled

    @pytest.mark.parametrize("enabled", [True, False])
    def test_mode_is_rejected_for_other_policies(self, enabled) -> None:
        with pytest.raises(ValidationError, match="only supported"):
            LocalTrainJobPayload(**_base_kwargs(), enable_world_model=enabled)


class TestLoraFields:
    def test_lora_disabled_by_default(self) -> None:
        payload = LocalTrainJobPayload(**_base_kwargs())

        assert payload.lora_enabled is False
        assert (payload.lora_rank, payload.lora_alpha, payload.lora_dropout, payload.lora_use_dora) == (
            32,
            None,
            0.05,
            False,
        )

    @pytest.mark.parametrize("policy", ["pi05", "molmoact2", "vla_jepa"])
    def test_lora_is_accepted_for_a_peft_capable_policy(self, policy: str) -> None:
        payload = LocalTrainJobPayload(**{**_base_kwargs(), "policy": policy}, lora_enabled=True, lora_use_dora=True)

        assert (payload.lora_enabled, payload.lora_use_dora) == (True, True)

    def test_lora_is_rejected_for_a_policy_without_peft_support(self) -> None:
        with pytest.raises(ValidationError):
            LocalTrainJobPayload(**_base_kwargs(), lora_enabled=True)

    @pytest.mark.parametrize(
        "extra",
        [
            {"lora_rank": 0},
            {"lora_rank": 257},
            {"lora_alpha": 0},
            {"lora_dropout": 1.0},
            {"lora_dropout": -0.1},
        ],
    )
    def test_lora_out_of_range_values_are_rejected(self, extra: dict) -> None:
        with pytest.raises(ValidationError):
            LocalTrainJobPayload(**{**_base_kwargs(), "policy": "pi05"}, lora_enabled=True, **extra)


class TestSnapFlowDistillation:
    @pytest.mark.parametrize(
        ("limits", "budget", "total"),
        [
            ({"max_steps": 100, "snapflow_distill_steps": 25}, TrainingBudget("steps", 100, 25), 125),
            ({"max_epochs": 3, "snapflow_distill_epochs": 4}, TrainingBudget("epochs", 3, 4), 7),
            ({"snapflow_distill_epochs": 2}, TrainingBudget("epochs", 5, 2), 7),
        ],
    )
    def test_distillation_extends_the_teacher_budget(self, limits: dict, budget: TrainingBudget, total: int) -> None:
        payload = LocalTrainJobPayload(**{**_base_kwargs(), "policy": "pi05"}, snapflow_enabled=True, **limits)
        assert payload.budget == budget
        assert budget.distill_start == budget.teacher_count
        assert budget.total == total

    def test_step_budget_requires_matching_distillation_unit(self) -> None:
        with pytest.raises(ValidationError, match="snapflow_distill_steps"):
            LocalTrainJobPayload(**{**_base_kwargs(), "policy": "pi05"}, max_steps=100, snapflow_enabled=True)

    @pytest.mark.parametrize("policy", ["pi05", "smolvla", "Pi05", "SmolVLA"])
    def test_flow_matching_policies_can_be_distilled(self, policy: str) -> None:
        payload = LocalTrainJobPayload(
            **{**_base_kwargs(), "policy": policy},
            max_epochs=8,
            snapflow_enabled=True,
            snapflow_distill_epochs=3,
        )

        assert payload.budget.distill_count == 3

    @pytest.mark.parametrize("policy", ["act"])
    def test_other_policies_are_rejected_rather_than_silently_trained_without_it(self, policy: str) -> None:
        with pytest.raises(ValidationError, match="not available for policy"):
            LocalTrainJobPayload(**{**_base_kwargs(), "policy": policy}, snapflow_enabled=True)

    def test_a_distillation_budget_on_an_unsupported_policy_is_fine_while_disabled(self) -> None:
        """The field carries a default, so it must not gate an ordinary ACT run."""
        payload = LocalTrainJobPayload(**_base_kwargs(), snapflow_distill_epochs=99)

        assert payload.budget.distill_start is None

    def test_every_target_can_distil(self) -> None:
        remote = RemoteTrainJobPayload(
            **{**_base_kwargs(), "policy": "pi05"},
            remote_trainer_id=uuid4(),
            snapflow_enabled=True,
        )

        assert remote.budget.distill_start == 5


class TestTrainingOptions:
    """Options shared by every target, so they are asserted once on the local one."""

    def test_image_augmentation_is_off_unless_asked_for(self) -> None:
        assert LocalTrainJobPayload(**_base_kwargs()).augment_images is False

    def test_image_augmentation_can_be_enabled(self) -> None:
        assert LocalTrainJobPayload(**_base_kwargs(), augment_images=True).augment_images is True


class TestSavedPayload:
    def test_removed_policy_and_branch_specific_fields_remain_readable(self) -> None:
        data = {
            **_base_kwargs(),
            "policy": "removed_policy",
            "training_target": "local",
            "lora_enabled": True,
            "snapflow_enabled": True,
            "plugin_setting": {"layers": [1, 3]},
        }
        payload = TrainJobPayloadAdapter.validate_python(data)
        assert payload.policy == "removed_policy"
        assert payload.model_dump()["plugin_setting"] == data["plugin_setting"]
        with pytest.raises(ValidationError):
            LocalTrainJobPayload.model_validate(data)

    def test_reads_do_not_normalize_saved_limits_or_camera_mapping(self) -> None:
        payload = TrainJobPayloadAdapter.validate_python(
            {
                **_base_kwargs(),
                "training_target": "local",
                "max_epochs": 8,
                "max_steps": 321,
                "image_key_reorder_map": {"observation.images.front": 0},
            }
        )
        assert payload.max_steps == 321
        assert payload.max_epochs == 8
        assert payload.image_key_reorder_map == {"observation.images.front": 0}

    def test_keep_checkpoints_requested_defaults_false_and_cannot_be_submitted(self) -> None:
        saved = TrainJobPayloadAdapter.validate_python(
            {**_base_kwargs(), "training_target": "local", "keep_checkpoints_requested": True}
        )
        assert saved.keep_checkpoints_requested is True
        assert (
            TrainJobPayloadAdapter.validate_python(
                {**_base_kwargs(), "training_target": "local"}
            ).keep_checkpoints_requested
            is False
        )

        with pytest.raises(ValidationError):
            LocalTrainJobPayload(**_base_kwargs(), keep_checkpoints_requested=True)
        with pytest.raises(ValidationError):
            RemoteTrainJobPayload(**_base_kwargs(), remote_trainer_id=uuid4(), keep_checkpoints_requested=True)
