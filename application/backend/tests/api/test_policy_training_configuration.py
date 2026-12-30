"""Studio training defaults are static, documented, and valid training payloads."""

import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import Field, ValidationError

from main import app
from schemas.job import LocalTrainJobPayload, LocalTrainJobRequest
from training.budget import TrainingBudget
from training.job import PRETRAINED_BASE_CHECKPOINTS
from training.policy_catalog import POLICY_TRAINING_CONFIGURATIONS
from training.policy_training_configuration import (
    BatchSize,
    LoraDefaults,
    PolicyTrainingConfiguration,
    PolicyTrainingDefaults,
    SnapflowDefaults,
)


def _default_configuration(policy: str) -> PolicyTrainingConfiguration:
    response = TestClient(app).get(f"/api/policies/{policy}/default-training-config")
    assert response.status_code == 200
    return PolicyTrainingConfiguration.model_validate(response.json())


def test_policy_recipe_overrides() -> None:
    assert set(POLICY_TRAINING_CONFIGURATIONS) == {"act", "smolvla", "pi05", "molmoact2", "rldx1", "xr0"}


@pytest.mark.parametrize(
    ("limits", "error"),
    [
        ({"max_epochs": 5, "max_steps": 100}, "exactly one"),
        ({"max_epochs": -1, "max_steps": 100}, "greater than or equal"),
        ({"max_epochs": None, "max_steps": 100, "snapflow": SnapflowDefaults()}, "same unit"),
    ],
)
def test_recipe_requires_one_matching_budget(limits: dict, error: str) -> None:
    with pytest.raises(ValidationError, match=error):
        PolicyTrainingDefaults(**limits)


def test_policies_without_recipes_use_the_shared_defaults() -> None:
    configuration = _default_configuration("unknown-policy")
    assert configuration.defaults == PolicyTrainingDefaults()
    assert configuration.help == {}


def test_smolvla_camera_slots_are_ordered_and_documented() -> None:
    slots = _default_configuration("smolvla").camera_slots
    assert [(slot.id, slot.name, slot.is_required) for slot in slots] == [
        ("camera1", "Overview", True),
        ("camera2", "Gripper", False),
        ("camera3", "Extra", False),
    ]
    assert all(slot.description for slot in slots)
    assert not _default_configuration("act").camera_slots
    assert not _default_configuration("unknown-policy").camera_slots


def test_pi05_uses_provisional_lora_defaults() -> None:
    configuration = _default_configuration("pi05")
    defaults = configuration.defaults
    assert (defaults.batch_size, defaults.max_epochs, defaults.max_steps) == (16, 25, None)
    assert defaults.compile_model
    assert defaults.lora is not None
    assert (defaults.lora.rank, defaults.lora.alpha) == (32, 32)
    assert configuration.help["lora.rank"]


def test_rldx1_keeps_the_shared_values_and_explains_the_budget() -> None:
    configuration = _default_configuration("rldx1")
    assert configuration.defaults == PolicyTrainingDefaults()
    assert "starting budget" in configuration.help["max_epochs"]


def test_xr0_uses_a_provisional_budget_and_smaller_holdout() -> None:
    configuration = _default_configuration("xr0")
    defaults = configuration.defaults
    assert (defaults.max_epochs, defaults.max_steps) == (5, None)
    assert defaults.validation.split == 0.05
    assert "30,000 optimizer steps" in configuration.help["max_epochs"]


@pytest.mark.parametrize("policy", [*POLICY_TRAINING_CONFIGURATIONS, "unknown-policy"])
def test_defaults_are_valid_persistable_payloads(policy: str) -> None:
    defaults = _default_configuration(policy).defaults
    values = defaults.model_dump(exclude={"validation", "lora", "snapflow", "precision"})
    lora = defaults.lora or LoraDefaults()
    request = LocalTrainJobRequest(
        project_id=uuid4(),
        dataset_id=uuid4(),
        policy=policy,
        model_name=policy,
        **values,
        **({"precision": defaults.precision} if defaults.precision is not None else {}),
        val_split=defaults.validation.split,
        lora_enabled=defaults.lora is not None,
        lora_rank=lora.rank,
        lora_alpha=lora.alpha,
        lora_dropout=lora.dropout,
        lora_use_dora=lora.use_dora,
        snapflow_enabled=defaults.snapflow is not None,
        snapflow_distill_epochs=defaults.snapflow.distill_epochs if defaults.snapflow else 3,
        snapflow_distill_steps=defaults.snapflow.distill_steps if defaults.snapflow else None,
    )
    payload = LocalTrainJobPayload.model_validate_json(request.model_dump_json())
    assert payload.model_dump() == request.model_dump()
    assert (payload.max_epochs, payload.max_steps) == (defaults.max_epochs, defaults.max_steps)


def test_step_budgeted_defaults_are_valid_persistable_payloads() -> None:
    defaults = PolicyTrainingDefaults(
        max_epochs=None, max_steps=250, snapflow=SnapflowDefaults(distill_epochs=None, distill_steps=50)
    )
    values = defaults.model_dump(exclude={"validation", "lora", "snapflow", "precision"})
    request = LocalTrainJobRequest(
        project_id=uuid4(),
        dataset_id=uuid4(),
        policy="pi05",
        model_name="pi05",
        **values,
        val_split=defaults.validation.split,
        snapflow_enabled=True,
        snapflow_distill_epochs=None,
        snapflow_distill_steps=defaults.snapflow.distill_steps,
    )
    payload = LocalTrainJobPayload.model_validate_json(request.model_dump_json())
    assert payload.budget == TrainingBudget("steps", 250, 50)


def test_lookup_does_not_load_policy_dependencies() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import asyncio, sys; from api.policies import get_default_training_configuration; "
                "assert asyncio.run(get_default_training_configuration('smolvla')).defaults.max_steps == 20_000; "
                "assert 'physicalai.policies' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("policy", "recipe"),
    [
        ("act", "act/so101/default.yaml"),
        ("smolvla", "smolvla/so100/default.yaml"),
        ("molmoact2", "molmoact2/single_robot.yaml"),
    ],
)
def test_single_robot_recipe_matches_studio_defaults(policy: str, recipe: str) -> None:
    root = Path(__file__).resolve().parents[4] / "library/configs/physicalai"
    yaml_recipe = yaml.safe_load((root / recipe).read_text())
    configuration = _default_configuration(policy)
    defaults = configuration.defaults
    model = yaml_recipe["model"]["init_args"]
    data = yaml_recipe["data"]["init_args"]
    trainer = yaml_recipe["trainer"]

    assert model.get("pretrained_name_or_path") == PRETRAINED_BASE_CHECKPOINTS.get(policy)
    assert defaults.batch_size == data["train_batch_size"]
    assert defaults.num_workers == data["num_workers"]
    assert defaults.max_epochs == trainer.get("max_epochs")
    assert defaults.max_steps == trainer.get("max_steps")
    assert configuration.help["max_steps" if defaults.max_steps is not None else "max_epochs"]
    if defaults.precision is not None:
        assert defaults.precision == trainer["precision"]
    assert defaults.validation.split == data["val_split"]
    assert defaults.compile_model == model["compile_model"]
    assert defaults.augment_images == ("image_transforms" in data)
    assert (defaults.lora is not None) == model.get("lora_enabled", False)
    if defaults.lora is not None:
        assert configuration.help["lora.rank"]
        assert defaults.lora.model_dump() == {key: model[f"lora_{key}"] for key in defaults.lora.model_dump()}
    assert defaults.snapflow is None


def test_help_is_derived_from_overridden_field_descriptions() -> None:
    class LoraDefaultsWithHelp(LoraDefaults):
        rank: int = Field(default=16, ge=1, le=256, description="Start with a smaller adapter.")

    class DefaultsWithHelp(PolicyTrainingDefaults):
        batch_size: BatchSize = Field(default=16, description="This policy prefers a larger batch.")
        lora: LoraDefaultsWithHelp | None = Field(
            default_factory=LoraDefaultsWithHelp, description="This policy uses adapters."
        )

    configuration = PolicyTrainingConfiguration.from_defaults(DefaultsWithHelp())
    assert configuration.help == {
        "batch_size": "This policy prefers a larger batch.",
        "lora": "This policy uses adapters.",
        "lora.rank": "Start with a smaller adapter.",
    }


@pytest.mark.parametrize("model", ["PolicyTrainingDefaults", "LoraDefaults", "SnapflowDefaults", "ValidationDefaults"])
def test_openapi_documents_defaults(model: str) -> None:
    schema = app.openapi()["components"]["schemas"][model]
    assert all(field.get("description") for field in schema["properties"].values())
    assert set(schema["required"]) == set(schema["properties"])


def test_optional_methods_are_disabled_by_null_not_an_enabled_flag() -> None:
    defaults = PolicyTrainingDefaults()
    assert defaults.lora is None
    assert defaults.snapflow is None
    with pytest.raises(ValidationError):
        LoraDefaults(enabled=False)
