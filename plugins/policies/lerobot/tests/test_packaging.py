# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""LeRobot package and loader trust boundaries.

Export, load, actions and reset with a real checkpoint are covered by
``library/tests/regression/test_plugin.py``.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from physicalai_lerobot_policy_plugin.engine import LeRobotEngine
from physicalai_lerobot_policy_plugin.validation import validate_processor_configs

if TYPE_CHECKING:
    from pathlib import Path


def _write_native_checkpoint(model_dir: Path, policy: str = "act") -> None:
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(json.dumps({"type": policy}), encoding="utf-8")
    (model_dir / "train_config.json").write_text(
        json.dumps({"policy": {"type": policy}, "steps": 1}),
        encoding="utf-8",
    )
    (model_dir / "model.safetensors").write_bytes(b"native weights")
    _write_processors(model_dir)


def _write_processors(model_dir: Path, **step_overrides: object) -> None:
    """Write processor configs shaped like LeRobot's, with one registered step and its state."""
    state_file = "policy_preprocessor_step_0_normalizer_processor.safetensors"
    (model_dir / state_file).write_bytes(b"stats")
    step: dict[str, object] = {"registry_name": "normalizer_processor", "config": {}, "state_file": state_file}
    step.update(step_overrides)
    step = {key: value for key, value in step.items() if value is not None}
    (model_dir / "policy_preprocessor.json").write_text(json.dumps({"name": "pre", "steps": [step]}), encoding="utf-8")
    (model_dir / "policy_postprocessor.json").write_text(
        json.dumps({"name": "post", "steps": [{"registry_name": "device_processor", "config": {}}]}),
        encoding="utf-8",
    )


def test_export_rejects_pretrained_model_symlink_escape(tmp_path: Path) -> None:
    outside_checkpoint = tmp_path / "outside" / "pretrained_model"
    _write_native_checkpoint(outside_checkpoint)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "pretrained_model").symlink_to(outside_checkpoint, target_is_directory=True)
    package_dir = tmp_path / "package"

    with pytest.raises(ValueError, match="escapes"):
        LeRobotEngine.export(run_dir, output_path=package_dir)

    assert not package_dir.exists()


def test_runtime_loader_rejects_artifact_symlink_escape(tmp_path: Path) -> None:
    from physicalai.inference.manifest import Manifest, ModelSpec, PolicySpec
    from physicalai.inference.model import InferenceModel

    package_dir = tmp_path / "package"
    package_dir.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (package_dir / "act.lerobot").symlink_to(outside_dir, target_is_directory=True)
    Manifest(
        policy=PolicySpec(name="act"),
        model=ModelSpec(artifacts={"lerobot": "act.lerobot"}),
    ).save(package_dir / "manifest.json")

    with pytest.raises(ValueError, match="escapes"):
        InferenceModel(package_dir, device="cpu")


def test_export_rejects_unsafe_policy_directory_component(tmp_path: Path) -> None:
    native_model_dir = tmp_path / "checkpoint" / "pretrained_model"
    _write_native_checkpoint(native_model_dir)
    (native_model_dir / "train_config.json").write_text(
        json.dumps({"policy": {"type": "../outside"}}),
        encoding="utf-8",
    )
    package_dir = tmp_path / "package"

    with pytest.raises(ValueError, match="policy type"):
        LeRobotEngine.export(native_model_dir, output_path=package_dir)

    assert not package_dir.exists()


@pytest.mark.parametrize(
    ("step_overrides", "error"),
    [
        ({"registry_name": "smolvla_new_line_processor"}, None),
        ({"registry_name": "action_tokenizer_processor"}, "disallowed remote-code processor step"),
        ({"registry_name": "groot_n1_7_vlm_encode_v1"}, "disallowed remote-code processor step"),
        ({"registry_name": "wall_x_tokenizer"}, "disallowed remote-code processor step"),
        ({"registry_name": "../bad"}, "invalid processor step name"),
        (
            {"registry_name": None, "class": "lerobot.processor.normalize_processor.NormalizerProcessorStep"},
            None,
        ),
        (
            {"registry_name": None, "class": "lerobot.processor.tokenizer_processor.ActionTokenizerProcessorStep"},
            "disallowed processor class",
        ),
        (
            {"registry_name": None, "class": "lerobot.rewards.robometer.processor_robometer.RobometerEncoderStep"},
            "disallowed processor class",
        ),
        (
            {"registry_name": None, "class": "os.system"},
            "disallowed processor class",
        ),
        ({"config": {"trust_remote_code": True}}, "trust_remote_code"),
        ({"registry_name": "normalizer_processor", "class": "lerobot.processor.X"}, "not both"),
        ({"state_file": "../outside.safetensors"}, "invalid state file"),
        ({"state_file": "a..b.safetensors"}, "invalid state file"),
        ({"state_file": "weights.pickle"}, "invalid state file"),
        ({"state_file": "missing.safetensors"}, "state file is missing"),
    ],
)
def test_processor_configs_are_checked_before_lerobot_loads_them(
    tmp_path: Path,
    step_overrides: dict[str, object],
    error: str | None,
) -> None:
    model_dir = tmp_path / "pretrained_model"
    _write_native_checkpoint(model_dir)
    _write_processors(model_dir, **step_overrides)

    if error is None:
        validate_processor_configs(model_dir)
    else:
        with pytest.raises((ValueError, FileNotFoundError), match=error):
            validate_processor_configs(model_dir)


def test_processor_validation_rejects_symlinks(tmp_path: Path) -> None:
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"stats")
    model_dir = tmp_path / "pretrained_model"
    _write_native_checkpoint(model_dir)
    state_file = model_dir / "policy_preprocessor_step_0_normalizer_processor.safetensors"
    state_file.unlink()
    state_file.symlink_to(outside)

    with pytest.raises(ValueError, match="symbolic link"):
        validate_processor_configs(model_dir)


def test_export_accepts_newly_unlocked_policy_and_rejects_incomplete_checkpoint(tmp_path: Path) -> None:
    incomplete = tmp_path / "incomplete" / "pretrained_model"
    _write_native_checkpoint(incomplete)
    (incomplete / "policy_postprocessor.json").unlink()
    with pytest.raises(FileNotFoundError, match="missing policy_postprocessor.json"):
        LeRobotEngine.export(incomplete, output_path=tmp_path / "export-incomplete")
    assert not (tmp_path / "export-incomplete").exists()

    unlocked = tmp_path / "unlocked" / "pretrained_model"
    _write_native_checkpoint(unlocked, policy="vqbet")
    pkg = LeRobotEngine.export(unlocked, output_path=tmp_path / "export-unlocked")
    assert (pkg / "vqbet.lerobot" / "pretrained_model" / "config.json").is_file()
