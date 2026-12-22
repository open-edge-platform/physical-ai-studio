# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint loading regression tests for first-party policies.

Simple tests that validate export/import round-trips without downloading weights.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
from lightning.pytorch import LightningModule
from lightning.pytorch import __version__ as lightning_version
from physicalai.inference import InferenceModel
from physicalai.policies.act import ACT
from physicalai.policies.base import Policy
from physicalai.policies.molmoact2 import MolmoAct2
from physicalai.policies.pi05 import Pi05, Pi05Config
from physicalai.policies.smolvla import SmolVLA, SmolVLAConfig
from physicalai.policies.xr0 import XR0


def _minimal_export_stats() -> dict[str, dict[str, Any]]:
    """Return minimal dataset statistics required by export preprocessors."""
    return {
        "observation.state": {
            "name": "observation.state",
            "shape": (8,),
            "mean": [0.0] * 8,
            "std": [1.0] * 8,
            "q01": [-1.0] * 8,
            "q99": [1.0] * 8,
            "type": "STATE",
        },
        "observation.image": {
            "name": "observation.image",
            "shape": (3, 224, 224),
            "mean": [0.0, 0.0, 0.0],
            "std": [1.0, 1.0, 1.0],
            "q01": [-1.0, -1.0, -1.0],
            "q99": [1.0, 1.0, 1.0],
            "type": "VISUAL",
        },
        "action": {
            "name": "action",
            "shape": (7,),
            "mean": [0.0] * 7,
            "std": [1.0] * 7,
            "q01": [-1.0] * 7,
            "q99": [1.0] * 7,
            "type": "ACTION",
        },
    }


@pytest.mark.parametrize(
    ("policy_cls", "base_repo"),
    [
        (Pi05, "lerobot/pi05_base"),
        (SmolVLA, "lerobot/smolvla_base"),
        (XR0, "XiaomiRobotics/Xiaomi-Robotics-0-Pretrain"),
        (MolmoAct2, "allenai/MolmoAct2"),
    ],
)
def test_pretrained_base_is_default_but_skipped_on_checkpoint_load(policy_cls: Any, base_repo: str) -> None:
    """Fine-tune from the base by default; a checkpoint replaces those weights, so don't fetch them."""
    assert inspect.signature(policy_cls).parameters["pretrained_name_or_path"].default == base_repo

    with patch.object(LightningModule, "load_from_checkpoint") as lightning_load:
        policy_cls.load_from_checkpoint("policy.ckpt", pretrained_name_or_path=base_repo)

    assert lightning_load.call_args.kwargs["pretrained_name_or_path"] is None


def test_checkpoint_loading_keeps_pretrained_path_without_opt_in() -> None:
    """Leave the pretrained constructor argument alone for policies that don't opt in."""

    class _NonOptInPolicy(Policy):
        skip_pretrained_on_checkpoint_load = False

    with patch.object(LightningModule, "load_from_checkpoint") as lightning_load:
        _NonOptInPolicy.load_from_checkpoint("policy.ckpt", pretrained_name_or_path="explicit/repo")

    assert lightning_load.call_args.kwargs["pretrained_name_or_path"] == "explicit/repo"


def test_act_checkpoint_loading_skips_pretrained_path_and_features() -> None:
    """ACT rebuilds from the checkpoint alone, ignoring pretrained and eager-feature overrides."""
    with patch.object(LightningModule, "load_from_checkpoint") as lightning_load:
        ACT.load_from_checkpoint(
            "policy.ckpt",
            pretrained_name_or_path="explicit/repo",
            input_features=["stale"],
            output_features=["stale"],
        )

    kwargs = lightning_load.call_args.kwargs
    assert kwargs["pretrained_name_or_path"] is None
    assert kwargs["input_features"] is None
    assert kwargs["output_features"] is None


def test_act_checkpoint_loading_accepts_positional_arguments() -> None:
    """Keep the inherited positional loading options on ACT's override."""
    with patch.object(LightningModule, "load_from_checkpoint") as lightning_load:
        ACT.load_from_checkpoint("policy.ckpt", "cpu", None, False, True)  # noqa: FBT003

    kwargs = lightning_load.call_args.kwargs
    assert kwargs["map_location"] == "cpu"
    assert kwargs["strict"] is False
    assert kwargs["weights_only"] is True


@pytest.mark.parametrize(("policy_cls", "config_cls"), [(Pi05, Pi05Config), (SmolVLA, SmolVLAConfig)])
@pytest.mark.parametrize("explicit_stats", [False, True])
def test_pretrained_policy_prefers_explicit_dataset_stats(
    policy_cls: type[Pi05] | type[SmolVLA],
    config_cls: type[Pi05Config] | type[SmolVLAConfig],
    explicit_stats: bool,
) -> None:
    """Use pretrained normalization only when no dataset stats are supplied."""
    base_stats = _minimal_export_stats()
    supplied_stats = _minimal_export_stats() if explicit_stats else None
    if supplied_stats is not None:
        supplied_stats["action"]["mean"] = [1.0] * 7
    expected_stats = supplied_stats if supplied_stats is not None else base_stats
    weights_file = Path("base.safetensors")

    with (
        patch.object(policy_cls, "_from_hf", return_value=(config_cls(), base_stats, weights_file)),
        patch.object(policy_cls, "_initialize_model") as initialize_model,
    ):
        policy = policy_cls(dataset_stats=supplied_stats)

    initialize_model.assert_called_once_with(expected_stats, weights_file)
    assert policy.hparams["dataset_stats"] == expected_stats


@pytest.mark.parametrize("legacy_vision_keys", [False, True])
@pytest.mark.parametrize("missing_key", [False, True])
def test_pi05_checkpoint_vision_keys(tmp_path: Path, legacy_vision_keys: bool, missing_key: bool) -> None:
    """Load old and current vision keys strictly without allocating model weights."""
    with torch.device("meta"):
        policy = Pi05(
            pretrained_name_or_path=None,
            dataset_stats=_minimal_export_stats(),
            paligemma_variant="gemma_300m",
            action_expert_variant="gemma_300m",
        )
    expected = policy.state_dict()
    state_dict = {
        key.replace(".vision_tower.", ".vision_tower.vision_model.") if legacy_vision_keys else key: value
        for key, value in expected.items()
    }
    if missing_key:
        del state_dict["model.action_in_proj.weight"]
    checkpoint_path = tmp_path / "pi05.ckpt"
    torch.save(
        {
            "state_dict": state_dict,
            "hyper_parameters": dict(policy.hparams),
            "pytorch-lightning_version": lightning_version,
            "rtc_enabled": True,
        },
        checkpoint_path,
    )

    with torch.device("meta"):
        if missing_key:
            with pytest.raises(RuntimeError, match="model.action_in_proj.weight"):
                Pi05.load_from_checkpoint(checkpoint_path, map_location="meta")
            return
        loaded = Pi05.load_from_checkpoint(checkpoint_path, map_location="meta")

    assert loaded.state_dict().keys() == expected.keys()
    assert loaded.rtc_enabled


@pytest.mark.parametrize(
    ("policy_cls", "config_cls", "mock_config"),
    [
        (
            Pi05,
            Pi05Config,
            Pi05Config(
                normalization_mode="MEAN_STD",
                empty_cameras=1,
                n_action_steps=1,
            ),
        ),
        (
            SmolVLA,
            SmolVLAConfig,
            SmolVLAConfig(
                n_action_steps=1,
                num_vlm_layers=0,
                load_vlm_weights=True,
                expert_width_multiplier=0.5,
                prefix_length=0,
                vlm_model_name="HuggingFaceTB/SmolVLM2-500M-Instruct",
            ),
        ),
    ],
)
@pytest.mark.parametrize("backend", ["torch"])
def test_policy_export_successful(
    tmp_path: Path,
    policy_cls: type,
    config_cls: type,
    mock_config: Any,
    backend: str,
) -> None:
    """Policy should export successfully without downloading weights."""

    def _fake_from_hf(self: Any, *args: object, **kwargs: object) -> tuple[Any, None, None]:
        del self, args, kwargs
        return mock_config, None, None

    assert isinstance(mock_config, config_cls)

    with patch.object(policy_cls, "_from_hf", _fake_from_hf):
        # Create and export policy
        policy = policy_cls(pretrained_name_or_path="stub-repo")
        policy._dataset_stats = _minimal_export_stats()  # noqa: SLF001
        policy.eval()

        export_dir = tmp_path / f"{policy_cls.__name__.lower()}_{backend}"
        policy.export(export_dir, backend=backend)

        # Verify export files were created
        export_file = export_dir / f"{policy_cls.__name__.lower()}.pt"
        assert export_file.exists(), f"Export file not found: {export_file}"
        assert export_file.stat().st_size > 0, f"Export file is empty: {export_file}"


@pytest.mark.parametrize(
    ("policy_cls", "config_cls", "mock_config"),
    [
        (
            Pi05,
            Pi05Config,
            Pi05Config(
                normalization_mode="MEAN_STD",
                empty_cameras=1,
                n_action_steps=1,
            ),
        ),
        (
            SmolVLA,
            SmolVLAConfig,
            SmolVLAConfig(
                n_action_steps=1,
                num_vlm_layers=0,
                load_vlm_weights=True,
                expert_width_multiplier=0.5,
                prefix_length=0,
                vlm_model_name="HuggingFaceTB/SmolVLM2-500M-Instruct",
            ),
        ),
    ],
)
@pytest.mark.parametrize("backend", ["torch"])
def test_policy_export_import_roundtrip(
    tmp_path: Path,
    policy_cls: type,
    config_cls: type,
    mock_config: Any,
    backend: str,
) -> None:
    """Policy should export and re-import successfully."""

    def _fake_from_hf(self: Any, *args: object, **kwargs: object) -> tuple[Any, None, None]:
        del self, args, kwargs
        return mock_config, None, None

    assert isinstance(mock_config, config_cls)

    with patch.object(policy_cls, "_from_hf", _fake_from_hf):
        # Create and export policy
        policy = policy_cls(pretrained_name_or_path="stub-repo")
        policy._dataset_stats = _minimal_export_stats()  # noqa: SLF001
        policy.eval()

        export_dir = tmp_path / f"{policy_cls.__name__.lower()}_{backend}"
        policy.export(export_dir, backend=backend)

        # Mock load_from_checkpoint to also set dataset_stats on the reloaded policy
        original_load_from_checkpoint = policy_cls.load_from_checkpoint  # type: ignore[attr-defined]

        def _load_with_stats(checkpoint_path: Path, **kwargs: Any) -> Any:
            loaded_policy = original_load_from_checkpoint(checkpoint_path, **kwargs)
            loaded_policy._dataset_stats = _minimal_export_stats()  # noqa: SLF001
            return loaded_policy

        with patch.object(policy_cls, "load_from_checkpoint", _load_with_stats):  # type: ignore[misc]
            # Re-import and verify
            loaded = InferenceModel(export_dir)
            assert loaded.backend == backend
            assert loaded.policy_name == policy_cls.__name__.lower()
