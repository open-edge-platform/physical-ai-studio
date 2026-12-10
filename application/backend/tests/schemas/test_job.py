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


def _base_kwargs() -> dict:
    return {
        "project_id": uuid4(),
        "dataset_id": uuid4(),
        "policy": "act",
        "model_name": "model",
    }


@pytest.mark.parametrize("target", ["local", "remote"])
@pytest.mark.parametrize(
    ("limits", "epochs", "steps"),
    [
        ({}, 5, None),
        ({"max_epochs": 8}, 8, None),
        ({"max_steps": 100}, None, 100),
        ({"max_epochs": 5, "max_steps": 100}, 5, None),
    ],
)
def test_training_limit_precedence(target: str, limits: dict, epochs: int | None, steps: int | None) -> None:
    request = {**_base_kwargs(), **limits, "training_target": target}
    if target == "remote":
        request["remote_trainer_id"] = uuid4()
    payload = TrainJobRequestAdapter.validate_python(request)
    assert (payload.max_epochs, payload.max_steps) == (epochs, steps)
    assert TrainJobRequestAdapter.validate_json(payload.model_dump_json()) == payload


def test_saved_job_retains_both_limits_but_runs_on_epochs() -> None:
    payload = TrainJobPayloadAdapter.validate_python(
        {
            **_base_kwargs(),
            "policy": "pi05",
            "training_target": "local",
            "max_epochs": 5,
            "max_steps": 100,
            "snapflow_enabled": True,
        }
    )
    assert payload.max_steps == 100
    assert payload.total_epochs == 8
    assert payload.total_steps is None
    assert payload.snapflow_start_epoch == 5
    assert payload.snapflow_start_step is None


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

    def test_lora_is_accepted_for_a_peft_capable_policy(self) -> None:
        payload = LocalTrainJobPayload(**{**_base_kwargs(), "policy": "pi05"}, lora_enabled=True, lora_use_dora=True)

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
    """The payload expresses the distillation budget; the runner needs a boundary.

    Distillation epochs are additive on top of ``max_epochs`` (the teacher
    phase always runs the full budget, then distillation extends the run),
    so `snapflow_start_epoch` is always just `max_epochs`.
    """

    def test_training_is_flow_matching_by_default(self) -> None:
        payload = LocalTrainJobPayload(**_base_kwargs())

        assert payload.snapflow_enabled is False
        assert payload.snapflow_start_epoch is None

    def test_step_budget_adds_distillation_after_the_teacher(self) -> None:
        payload = LocalTrainJobPayload(
            **{**_base_kwargs(), "policy": "pi05"},
            max_steps=100,
            snapflow_enabled=True,
            snapflow_distill_steps=25,
        )
        assert payload.snapflow_start_epoch is None
        assert payload.snapflow_start_step == 100
        assert payload.total_epochs is None
        assert payload.total_steps == 125
        assert payload.snapflow_distill_epochs is None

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

        assert payload.snapflow_start_epoch == 8
        assert payload.total_epochs == 11

    @pytest.mark.parametrize("policy", ["act"])
    def test_other_policies_are_rejected_rather_than_silently_trained_without_it(self, policy: str) -> None:
        with pytest.raises(ValidationError, match="not available for policy"):
            LocalTrainJobPayload(**{**_base_kwargs(), "policy": policy}, snapflow_enabled=True)

    def test_the_distillation_budget_is_not_bounded_by_max_epochs(self) -> None:
        """Distillation is additive, so it may exceed max_epochs without error."""
        payload = LocalTrainJobPayload(
            **{**_base_kwargs(), "policy": "pi05"},
            max_epochs=3,
            snapflow_enabled=True,
            snapflow_distill_epochs=3,
        )

        assert payload.snapflow_start_epoch == 3
        assert payload.total_epochs == 6

    def test_the_boundary_is_measured_against_the_default_epoch_count_when_unset(self) -> None:
        """`max_epochs` is filled in by `resolve_training_limit`, which runs first."""
        payload = LocalTrainJobPayload(
            **{**_base_kwargs(), "policy": "pi05"},
            snapflow_enabled=True,
            snapflow_distill_epochs=2,
        )

        assert payload.snapflow_start_epoch == payload.max_epochs
        assert payload.total_epochs == payload.max_epochs + 2

    def test_a_distillation_budget_on_an_unsupported_policy_is_fine_while_disabled(self) -> None:
        """The field carries a default, so it must not gate an ordinary ACT run."""
        payload = LocalTrainJobPayload(**_base_kwargs(), snapflow_distill_epochs=99)

        assert payload.snapflow_start_epoch is None

    def test_every_target_can_distil(self) -> None:
        remote = RemoteTrainJobPayload(
            **{**_base_kwargs(), "policy": "pi05"},
            remote_trainer_id=uuid4(),
            snapflow_enabled=True,
        )

        assert remote.snapflow_start_epoch == 5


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
