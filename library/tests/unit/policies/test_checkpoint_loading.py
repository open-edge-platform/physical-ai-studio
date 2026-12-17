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
from physicalai.data import Feature, FeatureType, NormalizationParameters
from physicalai.inference import InferenceModel
from physicalai.policies.act import ACT
from physicalai.policies.base import Policy
from physicalai.policies.molmoact2 import MolmoAct2
from physicalai.policies.pi05 import Pi05, Pi05Config
from physicalai.policies.smolvla import SmolVLA, SmolVLAConfig
from physicalai.policies.xr0 import XR0


def _smolvla_export_config() -> SmolVLAConfig:
    """Return a tiny SmolVLA config with resolved features matching ``_minimal_export_stats``."""

    def feature(name: str, ftype: FeatureType, shape: tuple[int, ...]) -> Feature:
        width = shape[0]
        return Feature(
            name=name,
            ftype=ftype,
            shape=shape,
            normalization_data=NormalizationParameters(mean=[0.0] * width, std=[1.0] * width),
        )

    return SmolVLAConfig(
        input_features=[
            feature("state", FeatureType.STATE, (8,)),
            feature("image", FeatureType.VISUAL, (3, 64, 64)),
        ],
        output_features=[feature("action", FeatureType.ACTION, (7,))],
        dtype="float32",
        chunk_size=4,
        n_action_steps=1,
        num_vlm_layers=1,
        num_expert_layers=1,
        self_attn_every_n_layers=1,
        resize_imgs_with_padding=(64, 64),
        num_steps=1,
    )


def _pi05_export_config() -> Pi05Config:
    """Return a Pi05 config with resolved features matching ``_minimal_export_stats``."""

    def feature(name: str, ftype: FeatureType, shape: tuple[int, ...]) -> Feature:
        width = shape[0]
        return Feature(
            name=name,
            ftype=ftype,
            shape=shape,
            normalization_data=NormalizationParameters(mean=[0.0] * width, std=[1.0] * width),
        )

    return Pi05Config(
        input_features=[
            feature("state", FeatureType.STATE, (8,)),
            Feature(name="image", ftype=FeatureType.VISUAL, shape=(3, 224, 224)),
        ],
        output_features=[feature("action", FeatureType.ACTION, (7,))],
        normalization_mode="MEAN_STD",
        empty_cameras=1,
        n_action_steps=1,
    )


def _pi05_from_hf_result(config: Pi05Config) -> tuple[dict[str, Any], list[Feature], list[Feature], None]:
    """Return what ``Pi05._from_hf`` resolves for an artifact described by ``config``."""
    settings = {k: v for k, v in config.to_dict().items() if k not in {"input_features", "output_features"}}
    return settings, config.input_features, config.output_features, None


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


def test_smolvla_checkpoint_loading_skips_pretrained_path_and_features() -> None:
    """SmolVLA rebuilds from the checkpoint alone, ignoring pretrained and eager-feature overrides."""
    with patch.object(LightningModule, "load_from_checkpoint") as lightning_load:
        SmolVLA.load_from_checkpoint("policy.ckpt", input_features=["stale"], output_features=["stale"])

    kwargs = lightning_load.call_args.kwargs
    assert kwargs["pretrained_name_or_path"] is None
    assert kwargs["input_features"] is None
    assert kwargs["output_features"] is None


@pytest.mark.parametrize("explicit_outputs", [False, True])
def test_pretrained_features_are_provisional(explicit_outputs: bool) -> None:
    """Explicit features replace the artifact's features; the rest stay provisional."""
    pretrained = _pi05_export_config()
    explicit = [Feature(name="action", ftype=FeatureType.ACTION, shape=(5,))]

    with (
        patch.object(Pi05, "_from_hf", return_value=_pi05_from_hf_result(pretrained)),
        patch.object(Pi05, "configure_model"),
    ):
        policy = Pi05(output_features=explicit if explicit_outputs else None)

    assert policy.input_features == pretrained.input_features
    assert policy.output_features == (explicit if explicit_outputs else pretrained.output_features)
    assert policy._provisional_inputs is True  # noqa: SLF001
    assert policy._provisional_outputs is not explicit_outputs  # noqa: SLF001


@pytest.mark.parametrize("legacy_vision_keys", [False, True])
@pytest.mark.parametrize("missing_key", [False, True])
@pytest.mark.usefixtures("tiny_pi05_backbone")
def test_pi05_checkpoint_vision_keys(tmp_path: Path, legacy_vision_keys: bool, missing_key: bool) -> None:
    """Load old and current vision keys strictly."""
    policy = Pi05.from_config(_pi05_export_config())
    expected = policy.state_dict()
    state_dict = {
        key.replace(".vision_tower.", ".vision_tower.vision_model.") if legacy_vision_keys else key: value
        for key, value in expected.items()
    }
    if missing_key:
        del state_dict["model.action_in_proj.weight"]
    checkpoint: dict[str, Any] = {
        "state_dict": state_dict,
        "hyper_parameters": dict(policy.hparams),
        "pytorch-lightning_version": lightning_version,
    }
    policy.on_save_checkpoint(checkpoint)
    checkpoint["rtc_enabled"] = True
    checkpoint_path = tmp_path / "pi05.ckpt"
    torch.save(checkpoint, checkpoint_path)

    if missing_key:
        with pytest.raises(RuntimeError, match="model.action_in_proj.weight"):
            Pi05.load_from_checkpoint(checkpoint_path)
        return
    loaded = Pi05.load_from_checkpoint(checkpoint_path)

    assert loaded.state_dict().keys() == expected.keys()
    assert loaded.rtc_enabled


@pytest.mark.parametrize(
    ("policy_cls", "config_cls", "mock_config"),
    [
        (
            Pi05,
            Pi05Config,
            _pi05_export_config(),
        ),
        (
            SmolVLA,
            SmolVLAConfig,
            _smolvla_export_config(),
        ),
    ],
)
@pytest.mark.parametrize("backend", ["torch"])
def test_policy_export_successful(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    policy_cls: type,
    config_cls: type,
    mock_config: Any,
    backend: str,
) -> None:
    """Policy should export successfully without downloading weights."""
    if policy_cls is Pi05:
        request.getfixturevalue("tiny_pi05_backbone")

    def _fake_from_hf(self: Any, *args: object, **kwargs: object) -> tuple[Any, ...]:
        del self, args, kwargs
        return _pi05_from_hf_result(mock_config) if policy_cls is Pi05 else (mock_config, None)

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
            _pi05_export_config(),
        ),
        (
            SmolVLA,
            SmolVLAConfig,
            _smolvla_export_config(),
        ),
    ],
)
@pytest.mark.parametrize("backend", ["torch"])
def test_policy_export_import_roundtrip(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    policy_cls: type,
    config_cls: type,
    mock_config: Any,
    backend: str,
) -> None:
    """Policy should export and re-import successfully."""
    if policy_cls is Pi05:
        request.getfixturevalue("tiny_pi05_backbone")

    def _fake_from_hf(self: Any, *args: object, **kwargs: object) -> tuple[Any, ...]:
        del self, args, kwargs
        return _pi05_from_hf_result(mock_config) if policy_cls is Pi05 else (mock_config, None)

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
