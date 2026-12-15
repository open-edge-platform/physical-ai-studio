# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for SmolVLA policy.

Fast, self-contained tests with no external dependencies (no HuggingFace model downloads).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from physicalai.config import Config
from physicalai.data import Feature, FeatureType, NormalizationParameters
from physicalai.policies.pi05.pretrained_utils import extract_dataset_stats as extract_pi05_stats
from physicalai.policies.smolvla import SmolVLA, SmolVLAConfig
from physicalai.policies.smolvla.pretrained_utils import extract_dataset_stats as extract_smolvla_stats


def _feature(name: str, ftype: FeatureType, shape: tuple[int, ...], mean: float = 0.0, std: float = 1.0) -> Feature:
    width = shape[0]
    return Feature(
        name=name,
        ftype=ftype,
        shape=shape,
        normalization_data=NormalizationParameters(mean=[mean] * width, std=[std] * width),
    )


def _features(
    state_dim: int = 10,
    action_dim: int = 7,
    cameras: tuple[str, ...] = ("image",),
    image_shape: tuple[int, ...] = (3, 512, 512),
) -> tuple[list[Feature], list[Feature]]:
    inputs = [
        _feature("state", FeatureType.STATE, (state_dim,)),
        *(_feature(camera, FeatureType.VISUAL, image_shape) for camera in cameras),
    ]
    return inputs, [_feature("action", FeatureType.ACTION, (action_dim,))]


def _config_with_features(**kwargs: Any) -> SmolVLAConfig:
    feature_kwargs = {key: kwargs.pop(key) for key in ("state_dim", "action_dim", "cameras") if key in kwargs}
    inputs, outputs = _features(**feature_kwargs)
    return SmolVLAConfig(input_features=inputs, output_features=outputs, **kwargs)


# ============================================================================ #
# Configuration Tests                                                          #
# ============================================================================ #


class TestSmolVLAConfig:
    """Tests for SmolVLAConfig dataclass."""

    def test_default_config(self) -> None:
        """Test default configuration values."""
        config = SmolVLAConfig()
        assert config.vlm_model_name == "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"

    def test_custom_config(self) -> None:
        """Test custom configuration values."""
        config = SmolVLAConfig(
            chunk_size=100,
            n_action_steps=50,
            num_vlm_layers=8,
        )
        assert config.chunk_size == 100
        assert config.n_action_steps == 50
        assert config.num_vlm_layers == 8

    def test_recipe_lives_on_the_policy(self) -> None:
        """Optimizer, scheduler and fine-tuning settings belong to the policy, not the config."""
        config_fields = set(SmolVLAConfig.__dataclass_fields__)
        assert not {"optimizer_lr", "scheduler_warmup_steps", "train_expert_only", "compile_model"} & config_fields

        policy = SmolVLA(pretrained_name_or_path=None)
        assert policy.optimizer_betas == (0.9, 0.95)
        assert policy.optimizer_eps == 1e-8
        assert policy.optimizer_weight_decay == 1e-10
        assert policy.optimizer_grad_clip_norm == 10
        assert policy.scheduler_warmup_steps == 1_000
        assert policy.scheduler_decay_steps is None
        assert policy.scheduler_decay_lr == 2.5e-6

    def test_expert_config_values(self) -> None:
        """Test action expert configuration values."""
        config = SmolVLAConfig()
        assert config.num_expert_layers == -1
        assert config.num_vlm_layers == 16
        assert config.self_attn_every_n_layers == 2
        assert config.expert_width_multiplier == 0.75
        assert config.min_period == 4e-3
        assert config.max_period == 4.0

    def test_n_action_steps_validation(self) -> None:
        """Test n_action_steps cannot exceed chunk_size."""
        with pytest.raises(ValueError, match="chunk size is the upper bound"):
            SmolVLAConfig(chunk_size=50, n_action_steps=100)

    def test_inheritance_and_serialization(self) -> None:
        """Test config inherits from base Config and round-trips with its features."""
        config = _config_with_features(chunk_size=100, cameras=("top", "wrist"))
        assert isinstance(config, Config)

        config_dict = config.to_dict()
        assert config_dict["chunk_size"] == 100

        restored = SmolVLAConfig.from_dict(config_dict)
        assert restored == config
        assert [feature.name for feature in restored.input_features] == ["state", "top", "wrist"]

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"state_dim": 33}, "max_state_dim"),
            ({"action_dim": 33}, "max_action_dim"),
            ({"cameras": ()}, "visual feature"),
        ],
    )
    def test_invalid_features_rejected(self, kwargs: dict[str, Any], match: str) -> None:
        """Features that cannot fit the padded model are rejected at config construction."""
        with pytest.raises(ValueError, match=match):
            _config_with_features(**kwargs)

    def test_requires_exactly_one_state_and_action(self) -> None:
        inputs, outputs = _features()
        with pytest.raises(ValueError, match="exactly one state"):
            SmolVLAConfig(input_features=[*inputs, _feature("velocity", FeatureType.STATE, (3,))])
        with pytest.raises(ValueError, match="exactly one action"):
            SmolVLAConfig(output_features=[*outputs, _feature("gripper", FeatureType.ACTION, (1,))])


# ============================================================================ #
# Policy Tests                                                                 #
# ============================================================================ #


class TestSmolVLAPolicy:
    """Tests for SmolVLA Lightning policy wrapper."""

    def test_lazy_initialization(self) -> None:
        """Test lazy initialization doesn't create model."""
        policy = SmolVLA(pretrained_name_or_path=None)
        assert policy.model is None

    def test_hyperparameters_saved(self) -> None:
        """Recipe and runtime settings are saved as hparams; architecture lives in the config."""
        policy = SmolVLA(
            pretrained_name_or_path=None,
            chunk_size=100,
            num_steps=4,
            optimizer_lr=2e-4,
            freeze_vision_encoder=False,
        )
        assert policy.hparams.optimizer_lr == 2e-4
        assert policy.hparams.freeze_vision_encoder is False
        assert policy.hparams.num_steps == 4
        assert "chunk_size" not in policy.hparams
        assert "config" not in policy.hparams
        assert policy.chunk_size == 100

    def test_save_hyperparameters_ignores_compile_model(self) -> None:
        """Test compile_model is excluded from saved hyperparameters."""
        policy = SmolVLA(pretrained_name_or_path=None, compile_model=True)
        assert "compile_model" not in policy.hparams

    def test_config_attribute(self) -> None:
        """The config remains unresolved until model features are available."""
        policy = SmolVLA(pretrained_name_or_path=None, chunk_size=100, optimizer_lr=2e-4)

        with pytest.raises(RuntimeError, match="config is not initialized"):
            _ = policy.config
        assert policy.chunk_size == 100
        assert policy.optimizer_lr == 2e-4

    def test_config_fields_are_policy_members_before_resolution(self) -> None:
        """All config fields remain available as policy members before features resolve."""
        from dataclasses import fields

        policy = SmolVLA(pretrained_name_or_path=None)
        missing = [
            field.name
            for field in fields(SmolVLAConfig)
            if not hasattr(policy, "model_dtype" if field.name == "dtype" else field.name)
        ]

        assert not missing

    def test_n_action_steps(self) -> None:
        """Test n_action_steps is correctly set."""
        policy = SmolVLA(pretrained_name_or_path=None, n_action_steps=25, chunk_size=50)
        assert policy._n_action_steps == 25
        assert policy.n_action_steps == 25

    @pytest.mark.parametrize("method", ["forward", "predict_action_chunk"])
    def test_methods_raise_without_model(self, method: str) -> None:
        """Test methods raise ValueError if model not initialized."""
        from physicalai.data import Observation

        policy = SmolVLA(pretrained_name_or_path=None)
        dummy_obs = Observation(state=torch.randn(1, 10))
        with pytest.raises(ValueError, match="not initialized"):
            getattr(policy, method)(dummy_obs)

    def test_on_load_checkpoint_inserts_missing_target_time_params(self) -> None:
        """Legacy checkpoints missing target-time MLP params are migrated."""
        policy = SmolVLA(pretrained_name_or_path=None)
        policy.model = SimpleNamespace(
            _model=SimpleNamespace(
                target_time_mlp_in=SimpleNamespace(
                    weight=torch.randn(8, 8),
                    bias=torch.randn(8),
                ),
                target_time_mlp_out=SimpleNamespace(
                    weight=torch.randn(8, 8),
                    bias=torch.randn(8),
                ),
            ),
        )

        checkpoint = {"state_dict": {"some.weight": torch.randn(2, 2)}}

        policy._fill_missing_target_time_params(checkpoint["state_dict"])  # noqa: SLF001

        state_dict = checkpoint["state_dict"]
        assert "model._model.target_time_mlp_in.weight" in state_dict
        assert "model._model.target_time_mlp_in.bias" in state_dict
        assert "model._model.target_time_mlp_out.weight" in state_dict
        assert "model._model.target_time_mlp_out.bias" in state_dict

        torch.testing.assert_close(
            state_dict["model._model.target_time_mlp_in.weight"],
            policy.model._model.target_time_mlp_in.weight,  # type: ignore[union-attr]
        )
        torch.testing.assert_close(
            state_dict["model._model.target_time_mlp_in.bias"],
            policy.model._model.target_time_mlp_in.bias,  # type: ignore[union-attr]
        )
        torch.testing.assert_close(
            state_dict["model._model.target_time_mlp_out.weight"],
            policy.model._model.target_time_mlp_out.weight,  # type: ignore[union-attr]
        )
        torch.testing.assert_close(
            state_dict["model._model.target_time_mlp_out.bias"],
            policy.model._model.target_time_mlp_out.bias,  # type: ignore[union-attr]
        )


# ============================================================================ #
# Preprocessor Tests                                                           #
# ============================================================================ #


class TestSmolVLAPreprocessor:
    """Tests for SmolVLA preprocessor functions."""

    def test_make_smolvla_preprocessors(self) -> None:
        """Test make_smolvla_preprocessors returns callables."""
        from physicalai.policies.smolvla.preprocessor import make_smolvla_preprocessors

        preprocessor, postprocessor = make_smolvla_preprocessors(
            max_state_dim=32,
            max_action_dim=32,
            features=None,
            image_resolution=(512, 512),
            max_token_len=48,
            token_pad_type="longest",
        )
        assert callable(preprocessor)
        assert callable(postprocessor)

    def test_preprocessor_is_nn_module(self) -> None:
        """Test that preprocessors are nn.Module instances."""
        from physicalai.policies.smolvla.preprocessor import (
            SmolVLAPostprocessor,
            SmolVLAPreprocessor,
        )
        from torch import nn

        preprocessor = SmolVLAPreprocessor()
        postprocessor = SmolVLAPostprocessor()

        assert isinstance(preprocessor, nn.Module)
        assert isinstance(postprocessor, nn.Module)

    def test_preprocessor_default_values(self) -> None:
        """Test preprocessor default configuration values."""
        from physicalai.policies.smolvla.preprocessor import SmolVLAPreprocessor

        preprocessor = SmolVLAPreprocessor()

        assert preprocessor.max_state_dim == 32
        assert preprocessor.max_action_dim == 32
        assert preprocessor.image_resolution == (512, 512)
        assert preprocessor.image_key_reorder_map == {}
        assert preprocessor.num_cameras == 0
        assert preprocessor.max_token_len == 48
        assert preprocessor.tokenizer_name == "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
        assert preprocessor.padding == "max_length"

    def test_preprocessor_custom_values(self) -> None:
        """Test preprocessor with custom configuration values."""
        from physicalai.data.observation import IMAGES
        from physicalai.policies.smolvla.preprocessor import SmolVLAPreprocessor

        preprocessor = SmolVLAPreprocessor(
            max_state_dim=64,
            max_action_dim=16,
            image_resolution=(256, 256),
            image_key_reorder_map={"overview": 0},
            num_cameras=2,
            max_token_len=64,
            padding="max_length",
        )

        assert preprocessor.max_state_dim == 64
        assert preprocessor.max_action_dim == 16
        assert preprocessor.image_resolution == (256, 256)
        assert preprocessor.image_key_reorder_map == {f"{IMAGES}.overview": 0}
        assert preprocessor.num_cameras == 2
        assert preprocessor.max_token_len == 64
        assert preprocessor.padding == "max_length"

    def test_image_key_reorder_map_applies_and_orders_cameras(self) -> None:
        """Test reorder map accepts prefixed/unprefixed keys and orders by mapped index."""
        from physicalai.data.constants import IMAGE_MASKS
        from physicalai.data.observation import IMAGES, STATE
        from physicalai.policies.smolvla.preprocessor import SmolVLAPreprocessor

        preprocessor = SmolVLAPreprocessor(
            image_resolution=(2, 2),
            image_key_reorder_map={
                "wrist": 1,
                f"{IMAGES}.overview": 0,
            },
        )

        batch = {
            f"{IMAGES}.wrist": torch.full((1, 3, 2, 2), 0.5),
            f"{IMAGES}.overview": torch.full((1, 3, 2, 2), 1.0),
            STATE: torch.randn(1, 4),
        }

        result = preprocessor._preprocess_images(batch)

        # Camera order should follow mapped indices: overview (0), then wrist (1)
        assert result[IMAGES].shape[0] == 2
        # Values are normalized from [0, 1] -> [-1, 1]
        torch.testing.assert_close(result[IMAGES][0], torch.full((1, 3, 2, 2), 1.0))
        torch.testing.assert_close(result[IMAGES][1], torch.full((1, 3, 2, 2), 0.0))
        assert result[IMAGE_MASKS].shape == (2, 1)

    def test_image_key_reorder_map_rejects_mismatched_keys(self) -> None:
        """Test a reorder map that does not cover the batch image keys exactly is rejected."""
        from physicalai.data.observation import IMAGES, STATE
        from physicalai.policies.smolvla.preprocessor import SmolVLAPreprocessor

        preprocessor = SmolVLAPreprocessor(
            image_resolution=(2, 2),
            image_key_reorder_map={"overview": 0, "gripper": 1},
        )

        batch = {
            f"{IMAGES}.overview": torch.full((1, 3, 2, 2), 1.0),
            STATE: torch.randn(1, 4),
        }

        with pytest.raises(ValueError, match="must match the batch image keys exactly"):
            preprocessor._preprocess_images(batch)

    def test_image_key_reorder_map_applies_to_single_unnamed_image(self) -> None:
        """Test a single-entry reorder map applies to the lone ``images`` key used by export (#1384)."""
        from physicalai.data.constants import IMAGE_MASKS
        from physicalai.data.observation import IMAGES, STATE
        from physicalai.policies.smolvla.preprocessor import SmolVLAPreprocessor

        preprocessor = SmolVLAPreprocessor(
            image_resolution=(2, 2),
            image_key_reorder_map={"overview": 1},
            num_cameras=2,
        )

        batch = {
            IMAGES: torch.full((1, 3, 2, 2), 1.0),
            STATE: torch.randn(1, 4),
        }

        result = preprocessor._preprocess_images(batch)

        assert result[IMAGES].shape[0] == 2
        torch.testing.assert_close(result[IMAGES][0], torch.full((1, 3, 2, 2), -1.0))
        torch.testing.assert_close(result[IMAGES][1], torch.full((1, 3, 2, 2), 1.0))
        torch.testing.assert_close(result[IMAGE_MASKS], torch.tensor([[False], [True]]))

    def test_image_key_reorder_map_rejects_single_unnamed_image_with_multi_entry_map(self) -> None:
        """Test a lone ``images`` key is still rejected when the map names several cameras."""
        from physicalai.data.observation import IMAGES, STATE
        from physicalai.policies.smolvla.preprocessor import SmolVLAPreprocessor

        preprocessor = SmolVLAPreprocessor(
            image_resolution=(2, 2),
            image_key_reorder_map={"overview": 0, "gripper": 1},
        )

        batch = {
            IMAGES: torch.full((1, 3, 2, 2), 1.0),
            STATE: torch.randn(1, 4),
        }

        with pytest.raises(ValueError, match="must match the batch image keys exactly"):
            preprocessor._preprocess_images(batch)

    def test_empty_cameras_are_appended_as_masked_dummy_images(self) -> None:
        """Test unused camera slots are filled with masked dummy images."""
        from physicalai.data.constants import IMAGE_MASKS
        from physicalai.data.observation import IMAGES, STATE
        from physicalai.policies.smolvla.preprocessor import SmolVLAPreprocessor

        preprocessor = SmolVLAPreprocessor(
            image_resolution=(2, 2),
            num_cameras=3,
        )

        batch = {
            f"{IMAGES}.camera0": torch.full((1, 3, 2, 2), 1.0),
            STATE: torch.randn(1, 4),
        }

        result = preprocessor._preprocess_images(batch)

        assert result[IMAGES].shape[0] == 3
        assert result[IMAGE_MASKS].shape == (3, 1)
        torch.testing.assert_close(result[IMAGES][1], torch.full((1, 3, 2, 2), -1.0))
        torch.testing.assert_close(result[IMAGES][2], torch.full((1, 3, 2, 2), -1.0))
        torch.testing.assert_close(result[IMAGE_MASKS][1], torch.zeros((1,), dtype=torch.bool))
        torch.testing.assert_close(result[IMAGE_MASKS][2], torch.zeros((1,), dtype=torch.bool))

    def test_num_cameras_places_reordered_keys_in_their_slots(self) -> None:
        """Test reorder map indices select slots, leaving the remaining ones empty."""
        from physicalai.data.constants import IMAGE_MASKS
        from physicalai.data.observation import IMAGES, STATE
        from physicalai.policies.smolvla.preprocessor import SmolVLAPreprocessor

        preprocessor = SmolVLAPreprocessor(
            image_resolution=(2, 2),
            image_key_reorder_map={"overview": 0, "wrist": 2},
            num_cameras=3,
        )

        batch = {
            f"{IMAGES}.wrist": torch.full((1, 3, 2, 2), 0.5),
            f"{IMAGES}.overview": torch.full((1, 3, 2, 2), 1.0),
            STATE: torch.randn(1, 4),
        }

        result = preprocessor._preprocess_images(batch)

        assert result[IMAGES].shape[0] == 3
        torch.testing.assert_close(result[IMAGES][0], torch.full((1, 3, 2, 2), 1.0))
        torch.testing.assert_close(result[IMAGES][1], torch.full((1, 3, 2, 2), -1.0))
        torch.testing.assert_close(result[IMAGES][2], torch.full((1, 3, 2, 2), 0.0))
        torch.testing.assert_close(
            result[IMAGE_MASKS],
            torch.tensor([[True], [False], [True]]),
        )

    def test_num_cameras_too_small_is_rejected(self) -> None:
        """Test a num_cameras value that cannot hold the resolved slots is rejected."""
        from physicalai.data.observation import IMAGES, STATE
        from physicalai.policies.smolvla.preprocessor import SmolVLAPreprocessor

        preprocessor = SmolVLAPreprocessor(image_resolution=(2, 2), num_cameras=1)

        batch = {
            f"{IMAGES}.camera0": torch.full((1, 3, 2, 2), 1.0),
            f"{IMAGES}.camera1": torch.full((1, 3, 2, 2), 1.0),
            STATE: torch.randn(1, 4),
        }

        with pytest.raises(ValueError, match="is too small for the resolved camera slots"):
            preprocessor._preprocess_images(batch)

    def test_newline_processor_adds_newline(self) -> None:
        """Test newline processor adds newline to task strings."""
        from physicalai.data.observation import TASK
        from physicalai.policies.smolvla.preprocessor import SmolVLAPreprocessor

        batch = {TASK: "Pick up the object"}
        result = SmolVLAPreprocessor._newline_processor(batch)
        assert result[TASK] == "Pick up the object\n"

    def test_newline_processor_preserves_newline(self) -> None:
        """Test newline processor preserves existing newline."""
        from physicalai.data.observation import TASK
        from physicalai.policies.smolvla.preprocessor import SmolVLAPreprocessor

        batch = {TASK: "Pick up the object\n"}
        result = SmolVLAPreprocessor._newline_processor(batch)
        assert result[TASK] == "Pick up the object\n"

    def test_newline_processor_handles_list(self) -> None:
        """Test newline processor handles list of strings."""
        from physicalai.data.observation import TASK
        from physicalai.policies.smolvla.preprocessor import SmolVLAPreprocessor

        batch = {TASK: ["Task 1", "Task 2\n", "Task 3"]}
        result = SmolVLAPreprocessor._newline_processor(batch)
        assert result[TASK] == ["Task 1\n", "Task 2\n", "Task 3\n"]

    def test_newline_processor_handles_none(self) -> None:
        """Test newline processor handles None task."""
        from physicalai.data.observation import TASK
        from physicalai.policies.smolvla.preprocessor import SmolVLAPreprocessor

        batch = {TASK: None}
        result = SmolVLAPreprocessor._newline_processor(batch)
        assert result[TASK] == "\n"

    def test_newline_processor_missing_task(self) -> None:
        """Test newline processor handles missing task key."""
        from physicalai.policies.smolvla.preprocessor import SmolVLAPreprocessor

        batch = {"other_key": "value"}
        result = SmolVLAPreprocessor._newline_processor(batch)
        assert result == {"other_key": "value"}

    def test_resize_with_pad_shape(self) -> None:
        """Test resize_with_pad produces correct output shape."""
        from physicalai.policies.smolvla.preprocessor import SmolVLAPreprocessor

        # Input image: batch=2, channels=3, height=480, width=640
        img = torch.randn(2, 3, 480, 640)
        result = SmolVLAPreprocessor._resize_with_pad(img, width=512, height=512)

        assert result.shape == (2, 3, 512, 512)

    def test_resize_with_pad_invalid_dims(self) -> None:
        """Test resize_with_pad raises error for wrong dimensions."""
        from physicalai.policies.smolvla.preprocessor import SmolVLAPreprocessor

        # 3D tensor instead of 4D
        img = torch.randn(3, 480, 640)
        with pytest.raises(ValueError, match="expected"):
            SmolVLAPreprocessor._resize_with_pad(img, width=512, height=512)

    def test_resize_with_pad_preserves_batch(self) -> None:
        """Test resize_with_pad preserves batch dimension."""
        from physicalai.policies.smolvla.preprocessor import SmolVLAPreprocessor

        for batch_size in [1, 4, 8]:
            img = torch.randn(batch_size, 3, 480, 640)
            result = SmolVLAPreprocessor._resize_with_pad(img, width=256, height=256)
            assert result.shape[0] == batch_size

    def test_postprocessor_identity_without_features(self) -> None:
        """Test postprocessor acts as identity without features."""
        from physicalai.data.observation import ACTION
        from physicalai.policies.smolvla.preprocessor import SmolVLAPostprocessor

        postprocessor = SmolVLAPostprocessor(features=None)
        action = torch.randn(2, 10, 7)
        batch = {ACTION: action}

        result = postprocessor(batch)
        torch.testing.assert_close(result[ACTION], action)


# ============================================================================ #
# Feature Normalization Tests                                                  #
# ============================================================================ #


class TestFeatureNormalization:
    """Tests for feature normalization in SmolVLA preprocessor."""

    def test_preprocessor_with_features(self) -> None:
        """Test preprocessor with feature configuration."""
        from physicalai.data import Feature, FeatureType, NormalizationParameters
        from physicalai.policies.smolvla.preprocessor import SmolVLAPreprocessor

        features = {
            "state": Feature(
                name="state",
                ftype=FeatureType.STATE,
                shape=(10,),
                normalization_data=NormalizationParameters(
                    mean=[0.0] * 10,
                    std=[1.0] * 10,
                ),
            ),
        }
        preprocessor = SmolVLAPreprocessor(features=features)

        # Should have normalizer set
        assert preprocessor._state_action_normalizer is not None

    def test_postprocessor_with_features(self) -> None:
        """Test postprocessor with feature configuration."""
        from physicalai.data import Feature, FeatureType, NormalizationParameters
        from physicalai.policies.smolvla.preprocessor import SmolVLAPostprocessor

        features = {
            "action": Feature(
                name="action",
                ftype=FeatureType.ACTION,
                shape=(7,),
                normalization_data=NormalizationParameters(
                    mean=[0.0] * 7,
                    std=[1.0] * 7,
                ),
            ),
        }
        postprocessor = SmolVLAPostprocessor(features=features)

        # Should have denormalizer set
        assert postprocessor._action_denormalizer is not None

    def test_make_preprocessors_with_features(self) -> None:
        """Normalizers use model batch names so their state_dict keys stay stable."""
        from physicalai.policies.smolvla.preprocessor import make_smolvla_preprocessors

        inputs, outputs = _features()
        inputs[0] = _feature("observation.state", FeatureType.STATE, (10,))

        preprocessor, postprocessor = make_smolvla_preprocessors(
            max_state_dim=32,
            max_action_dim=32,
            features=[*inputs, *outputs],
        )

        assert set(preprocessor.state_dict()) == {
            "_state_action_normalizer.buffer_state.mean",
            "_state_action_normalizer.buffer_state.std",
            "_state_action_normalizer.buffer_action.mean",
            "_state_action_normalizer.buffer_action.std",
        }
        assert set(postprocessor.state_dict()) == {
            "_action_denormalizer.buffer_action.mean",
            "_action_denormalizer.buffer_action.std",
        }

    def test_custom_state_and_action_names_use_model_batch_keys(self) -> None:
        """Custom feature names still normalize the model's state/action batch fields."""
        from physicalai.data.observation import ACTION, STATE
        from physicalai.policies.smolvla.preprocessor import make_smolvla_preprocessors

        inputs = [
            _feature("joints", FeatureType.STATE, (3,), mean=0.5, std=2.0),
            _feature("front", FeatureType.VISUAL, (3, 32, 32)),
        ]
        outputs = [_feature("joint_targets", FeatureType.ACTION, (3,), mean=1.0, std=4.0)]
        preprocessor, postprocessor = make_smolvla_preprocessors(features=[*inputs, *outputs])
        state = torch.full((1, 3), 2.5)
        action = torch.full((1, 3), 5.0)

        normalized = preprocessor._state_action_normalizer({STATE: state.clone(), ACTION: action.clone()})
        denormalized = postprocessor._action_denormalizer({ACTION: normalized[ACTION]})

        torch.testing.assert_close(normalized[STATE], torch.ones_like(state))
        torch.testing.assert_close(normalized[ACTION], torch.ones_like(action))
        torch.testing.assert_close(denormalized[ACTION], action)


# ============================================================================ #
# Attention Mode Tests                                                         #
# ============================================================================ #


class TestAttentionModes:
    """Tests for attention mode configuration."""

    def test_cross_attention_mode(self) -> None:
        """Test cross attention mode configuration."""
        config = SmolVLAConfig(attention_mode="cross_attn")
        assert config.attention_mode == "cross_attn"

    def test_prefix_length_default(self) -> None:
        """Test prefix length default value."""
        config = SmolVLAConfig()
        assert config.prefix_length == -1

    def test_eager_attention_fully_masked_rows_stay_finite(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Padding rows have no visible keys; bf16/f16 backends turn the float32-min fill into -inf (NaN softmax)."""
        from physicalai.policies.smolvla.model import _SmolVLMWithExpertModel

        torch.manual_seed(0)
        batch, seq, heads, head_dim = 1, 4, 2, 8
        q, k, v = (torch.randn(batch, seq, heads, head_dim) for _ in range(3))
        valid = torch.tensor([[True, True, True, False]])
        mask = valid[:, None, :] & valid[:, :, None]  # last row fully masked
        expected = (
            torch.nn.functional
            .scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=valid[:, None, None, :]
            )
            .transpose(1, 2)
            .reshape(batch, seq, heads * head_dim)
        )

        # Emulate the low-precision overflow of the masking constant.
        monkeypatch.setattr(torch, "finfo", lambda _dtype: SimpleNamespace(min=float("-inf")))
        stub = SimpleNamespace(num_attention_heads=heads, num_key_value_heads=heads)
        out = _SmolVLMWithExpertModel.eager_attention_forward(stub, mask, batch, head_dim, q, k, v)

        assert torch.isfinite(out).all()
        torch.testing.assert_close(out[:, :3], expected[:, :3])


class TestMixedPrecisionDtypeCasting:
    """`to_bfloat16_for_selected_params` casts most weights to bfloat16 while a batch's
    raw tensors (state, actions) stay float32, so every projection that consumes them
    must cast its input to its own weight dtype rather than assume float32 throughout.
    """

    def test_to_bfloat16_for_selected_params_keeps_expert_norm_in_float32(self) -> None:
        """`lm_expert.norm` must stay float32, mirroring the VLM's own `text_model.norm`."""
        from physicalai.policies.smolvla.model import VLAFlowMatching

        class _FakeExpert(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.norm = torch.nn.LayerNorm(4)

        class _FakeVlmWithExpert(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lm_expert = _FakeExpert()

        fake = torch.nn.Module()
        fake.vlm_with_expert = _FakeVlmWithExpert()
        fake.state_proj = torch.nn.Linear(4, 4)

        VLAFlowMatching.to_bfloat16_for_selected_params(fake, "bfloat16")

        assert fake.vlm_with_expert.lm_expert.norm.weight.dtype == torch.float32
        assert fake.state_proj.weight.dtype == torch.bfloat16

    def test_embed_prefix_casts_state_to_state_proj_dtype(self) -> None:
        """`state` arrives as float32 from the batch; `state_proj`'s weight may be bfloat16."""
        from physicalai.policies.smolvla.model import VLAFlowMatching

        hidden_size = 8
        stub = SimpleNamespace(
            add_image_special_tokens=False,
            vlm_with_expert=SimpleNamespace(
                embed_image=lambda imgs: torch.zeros(imgs.shape[0], 1, hidden_size, dtype=torch.bfloat16),
                embed_language_tokens=lambda tokens: torch.zeros(*tokens.shape, hidden_size, dtype=torch.bfloat16),
            ),
            state_proj=torch.nn.Linear(4, hidden_size).to(dtype=torch.bfloat16),
            prefix_length=-1,
        )

        images = torch.zeros(1, 1, 1, 3, 8, 8)
        img_masks = torch.ones(1, 1, dtype=torch.bool)
        lang_tokens = torch.zeros(1, 2, dtype=torch.long)
        lang_masks = torch.ones(1, 2, dtype=torch.bool)
        state = torch.zeros(1, 4, dtype=torch.float32)

        embs, _, _ = VLAFlowMatching.embed_prefix(stub, images, img_masks, lang_tokens, lang_masks, state=state)

        assert embs.dtype == torch.bfloat16

    def test_embed_suffix_casts_noisy_actions_to_action_in_proj_dtype(self) -> None:
        """`noisy_actions` arrives as float32; `action_in_proj`'s weight may be bfloat16."""
        from physicalai.policies.smolvla.model import VLAFlowMatching

        expert_hidden_size = 8
        action_in_proj = torch.nn.Linear(4, expert_hidden_size).to(dtype=torch.bfloat16)
        stub = SimpleNamespace(
            action_in_proj=action_in_proj,
            action_time_mlp_in=torch.nn.Linear(expert_hidden_size * 2, expert_hidden_size).to(dtype=torch.bfloat16),
            action_time_mlp_out=torch.nn.Linear(expert_hidden_size, expert_hidden_size).to(dtype=torch.bfloat16),
            vlm_with_expert=SimpleNamespace(expert_hidden_size=expert_hidden_size),
            _min_period=4e-3,
            _max_period=4.0,
            _chunk_size=2,
            _snapflow_enabled=False,
        )

        noisy_actions = torch.zeros(1, 2, 4, dtype=torch.float32)
        timestep = torch.zeros(1, dtype=torch.float32)

        embs, _, _ = VLAFlowMatching.embed_suffix(stub, noisy_actions, timestep)

        assert embs.dtype == torch.bfloat16

    def test_custom_prefix_length(self) -> None:
        """Test custom prefix length."""
        config = SmolVLAConfig(prefix_length=32)
        assert config.prefix_length == 32


# ============================================================================ #
# Sample Input Tests                                                           #
# ============================================================================ #


class TestSampleInput:
    """Tests for SmolVLA.sample_input visual-feature detection.

    Uses a lightweight stub instead of constructing the full model to keep
    these tests fast and free of HuggingFace downloads.
    """

    @staticmethod
    def _call_sample_input(cameras: tuple[str, ...]) -> dict:
        """Invoke the SmolVLA.sample_input property on a minimal stub."""
        from physicalai.policies.smolvla import SmolVLA

        class _InnerStub:
            def __init__(self) -> None:
                # sample_input only reads device from this module's parameters.
                self._model = torch.nn.Linear(1, 1)

        class _ModelStub:
            def __init__(self) -> None:
                self._model = _InnerStub()._model

        class _Stub:
            def __init__(self) -> None:
                self.model = _ModelStub()
                self.config = _config_with_features(cameras=cameras)
                self.rtc_enabled = False

        stub = _Stub()
        # inputs_schema is consumed by the base sample_input property.
        stub.inputs_schema = SmolVLA.inputs_schema.fget(stub)  # type: ignore[attr-defined]
        return SmolVLA.sample_input.fget(stub)  # type: ignore[attr-defined]

    def test_sample_input_single_visual_feature_with_image_in_id(self) -> None:
        """Single visual feature whose id contains 'image' produces IMAGES key."""
        from physicalai.data.observation import IMAGES, STATE

        sample_input = self._call_sample_input(("image",))
        assert STATE in sample_input
        assert IMAGES in sample_input
        assert sample_input[STATE].shape == (1, 10)
        assert sample_input[IMAGES].shape == (1, 3, 512, 512)

    def test_sample_input_single_visual_feature_without_image_in_id(self) -> None:
        """Visual feature without 'image' in id is still detected via its type."""
        from physicalai.data.observation import IMAGES, STATE

        sample_input = self._call_sample_input(("front_cam",))
        assert STATE in sample_input
        assert IMAGES in sample_input
        assert sample_input[IMAGES].shape == (1, 3, 512, 512)

    def test_sample_input_multiple_visual_features_without_image_in_id(self) -> None:
        """Multiple visual features without 'image' in id produce per-feature IMAGES.<name> keys."""
        from physicalai.data.observation import IMAGES, STATE

        sample_input = self._call_sample_input(("front_cam", "observation.images.wrist_cam"))
        assert STATE in sample_input
        assert f"{IMAGES}.front_cam" in sample_input
        assert f"{IMAGES}.wrist_cam" in sample_input
        assert IMAGES not in sample_input


# ============================================================================ #
# Real-Time Chunking                                                           #
# ============================================================================ #


class TestRtc:
    """Tests for SmolVLA's Real-Time Chunking export schema and toggle."""

    @staticmethod
    def _call_sample_input_rtc(chunk_size: int = 50, action_dim: int = 7) -> dict:
        """Invoke the SmolVLA.sample_input property with RTC enabled on a minimal stub."""
        from physicalai.policies.smolvla import SmolVLA

        class _ModelStub:
            def __init__(self) -> None:
                self._model = torch.nn.Linear(1, 1)

        class _Stub:
            def __init__(self) -> None:
                self.model = _ModelStub()
                self.config = _config_with_features(
                    action_dim=action_dim,
                    chunk_size=chunk_size,
                    n_action_steps=chunk_size,
                )
                self.rtc_enabled = True

        stub = _Stub()
        stub.inputs_schema = SmolVLA.inputs_schema.fget(stub)  # type: ignore[attr-defined]
        return SmolVLA.sample_input.fget(stub)  # type: ignore[attr-defined]

    def test_contains_rtc_keys(self) -> None:
        """RTC sample input contains the four RTC-specific keys alongside the standard ones."""
        from physicalai.data.observation import IMAGES, STATE

        sample_input = self._call_sample_input_rtc()
        assert "prev_chunk_left_over" in sample_input
        assert "inference_delay" in sample_input
        assert "max_guidance_weight" in sample_input
        assert "execution_horizon" in sample_input
        assert STATE in sample_input
        assert IMAGES in sample_input

    def test_rtc_input_shapes_and_dtypes(self) -> None:
        """RTC inputs are traced with the shapes and dtypes the runtime feeds."""
        chunk_size, action_dim = 20, 6
        sample_input = self._call_sample_input_rtc(chunk_size=chunk_size, action_dim=action_dim)
        assert sample_input["prev_chunk_left_over"].shape == (1, chunk_size, action_dim)
        assert sample_input["prev_chunk_left_over"].dtype == torch.float32
        assert sample_input["inference_delay"].dtype == torch.long
        assert sample_input["max_guidance_weight"].dtype == torch.float32
        assert sample_input["execution_horizon"].dtype == torch.long

    def test_rtc_toggle_syncs_to_model(self) -> None:
        """Toggling rtc_enabled before the model exists is applied once it is built."""
        from physicalai.policies.mixins import RTCPolicyMixin
        from physicalai.policies.smolvla.model import SmolVLAModel

        class _Policy(RTCPolicyMixin):
            def __init__(self) -> None:
                self.model: SmolVLAModel | None = None

        policy = _Policy()
        policy.rtc_enabled = True
        assert policy.rtc_enabled is True

        model = SmolVLAModel.__new__(SmolVLAModel)
        torch.nn.Module.__init__(model)
        policy.model = model
        assert model.enable_rtc is False

        policy._sync_rtc_to_model()  # noqa: SLF001
        assert model.enable_rtc is True
        assert policy.rtc_enabled is True


# ============================================================================ #
# Action Padding Mask                                                          #
# ============================================================================ #


class TestActionPaddingMask:
    """Regression tests for end-of-episode action padding in the training loss.

    LeRobot clamps action-chunk queries at episode boundaries (repeating the
    final action) and flags the clamped steps as ``action_is_pad``. Those steps
    must not contribute to the flow-matching loss, and must not count towards
    its denominator either.
    """

    @staticmethod
    def _compute_loss(
        losses: torch.Tensor,
        action_is_pad: torch.Tensor | None,
        key_suffix: str = ".action_is_pad",
    ) -> float:
        """Run ``SmolVLAModel.compute_loss`` against a stubbed model.

        Args:
            losses: Per-element losses the inner flow-matching model should return,
                shaped ``(batch, chunk, action_dim)``.
            action_is_pad: Optional ``(batch, chunk)`` bool padding mask.
            key_suffix: Batch key the mask is stored under, relative to ``EXTRA``.
                Overridable so a wrong key can be exercised.

        Returns:
            The scalar loss produced by ``compute_loss``.
        """
        from types import SimpleNamespace

        from physicalai.data.constants import IMAGE_MASKS, TOKENIZED_PROMPT, TOKENIZED_PROMPT_MASK
        from physicalai.data.observation import ACTION, EXTRA, IMAGES
        from physicalai.policies.smolvla.model import SmolVLAModel

        action_dim = losses.shape[-1]
        batch: dict = {
            IMAGES: None,
            IMAGE_MASKS: None,
            TOKENIZED_PROMPT: None,
            TOKENIZED_PROMPT_MASK: None,
        }
        if action_is_pad is not None:
            batch[EXTRA + key_suffix] = action_is_pad

        stub = SimpleNamespace(
            _preprocess_batch=lambda b: b,
            _prepare_state=lambda b: None,
            _prepare_action=lambda b: None,
            _model=SimpleNamespace(forward=lambda *_a, **_kw: (losses.clone(), None)),
            action_dim=action_dim,
        )
        loss, _ = SmolVLAModel.compute_loss(stub, batch)
        return float(loss)

    def test_mask_is_read_from_lerobot_key_only(self) -> None:
        """The mask must be read as ``action_is_pad``, LeRobot's actual key.

        The lookup uses ``.get()``, so a typo'd key silently disables masking with
        no error. This pins the exact spelling that
        ``lerobot/datasets/dataset_reader.py`` emits.
        """
        losses = torch.tensor([[[1.0, 1.0], [1.0, 1.0], [99.0, 99.0], [99.0, 99.0]]])
        action_is_pad = torch.tensor([[False, False, True, True]])

        correct_key = self._compute_loss(losses, action_is_pad)
        typo_key = self._compute_loss(losses, action_is_pad, key_suffix=".actions_id_pad")

        assert correct_key == pytest.approx(1.0), "mask under the LeRobot key must apply"
        assert typo_key == pytest.approx(50.0), "a wrong key must not silently half-apply"

    def test_padded_steps_are_excluded_from_the_loss(self) -> None:
        """Padded steps contribute nothing, regardless of their magnitude."""
        losses = torch.tensor([[[1.0, 1.0], [1.0, 1.0], [99.0, 99.0], [99.0, 99.0]]])
        action_is_pad = torch.tensor([[False, False, True, True]])

        masked = self._compute_loss(losses, action_is_pad)
        unmasked = self._compute_loss(losses, None)

        assert masked == pytest.approx(1.0), "padded steps must not affect the loss"
        assert unmasked == pytest.approx(50.0), "without a mask the padding dominates"

    def test_denominator_counts_only_valid_steps(self) -> None:
        """The loss divides by valid elements, not by the full tensor.

        Chosen so all three behaviours are distinguishable:
        correct = 2.0, mask-with-plain-mean = 1.0, no-mask = 50.5.
        A plain ``.mean()`` over the zeroed tensor would scale the loss - and
        therefore the gradient - down by the padding fraction.
        """
        losses = torch.tensor([[[2.0, 2.0], [2.0, 2.0], [99.0, 99.0], [99.0, 99.0]]])
        action_is_pad = torch.tensor([[False, False, True, True]])

        masked = self._compute_loss(losses, action_is_pad)

        assert masked == pytest.approx(2.0)
        assert masked != pytest.approx(1.0), "denominator must exclude padded elements"
        assert masked != pytest.approx(50.5), "mask must be applied at all"

    def test_fully_padded_chunk_does_not_divide_by_zero(self) -> None:
        """An all-padded chunk clamps the denominator instead of producing NaN."""
        losses = torch.ones(1, 4, 2)
        action_is_pad = torch.ones(1, 4, dtype=torch.bool)

        masked = self._compute_loss(losses, action_is_pad)

        assert masked == pytest.approx(0.0)

    def test_no_mask_falls_back_to_plain_mean(self) -> None:
        """Batches without the key (e.g. non-chunked datasets) keep the old path."""
        losses = torch.full((2, 3, 2), 4.0)
        assert self._compute_loss(losses, None) == pytest.approx(4.0)

    def test_masking_is_autograd_safe(self) -> None:
        """Gradients flow, and padded steps receive exactly zero gradient.

        This masking branch never executed before the key fix, so the autograd
        behaviour was previously unverified.
        """
        from types import SimpleNamespace

        from physicalai.data.constants import IMAGE_MASKS, TOKENIZED_PROMPT, TOKENIZED_PROMPT_MASK
        from physicalai.data.observation import ACTION, EXTRA, IMAGES
        from physicalai.policies.smolvla.model import SmolVLAModel

        source = torch.ones(1, 4, 2, requires_grad=True)
        action_is_pad = torch.tensor([[False, False, True, True]])

        stub = SimpleNamespace(
            _preprocess_batch=lambda b: b,
            _prepare_state=lambda b: None,
            _prepare_action=lambda b: None,
            _model=SimpleNamespace(forward=lambda *_a, **_kw: (source * 2.0, None)),
            action_dim=2,
        )
        batch: dict = {
            IMAGES: None,
            IMAGE_MASKS: None,
            TOKENIZED_PROMPT: None,
            TOKENIZED_PROMPT_MASK: None,
            EXTRA + ".action_is_pad": action_is_pad,
        }

        loss, _ = SmolVLAModel.compute_loss(stub, batch)
        loss.backward()

        assert source.grad is not None
        assert torch.all(source.grad[0, :2] != 0), "valid steps must receive gradient"
        assert torch.all(source.grad[0, 2:] == 0), "padded steps must receive zero gradient"

    def test_snapflow_distillation_steps_ignore_the_pad_mask(self) -> None:
        """Consistency-distillation samples stay fully weighted, matching Pi05.

        The SnapFlow branch regresses the one-step student onto a self-generated
        two-step teacher, so it never reads the dataset action. Padded steps carry
        no bad supervision there, and masking them would silently drop valid
        distillation signal from the tail of every chunk.
        """
        from types import SimpleNamespace

        from physicalai.data.constants import IMAGE_MASKS, TOKENIZED_PROMPT, TOKENIZED_PROMPT_MASK
        from physicalai.data.observation import ACTION, EXTRA, IMAGES
        from physicalai.policies.smolvla.model import SmolVLAModel

        # All four rows routed through the CD branch (mirrors alpha=0 in the
        # inner model); the last two are also flagged as padded.
        losses = torch.tensor([[[1.0, 1.0], [1.0, 1.0], [99.0, 99.0], [99.0, 99.0]]])
        cd_idx = torch.tensor([0])

        stub = SimpleNamespace(
            _preprocess_batch=lambda b: b,
            _prepare_state=lambda b: None,
            _prepare_action=lambda b: None,
            _model=SimpleNamespace(forward=lambda *_a, **_kw: (losses.clone(), cd_idx)),
            action_dim=2,
        )
        batch: dict = {
            IMAGES: None,
            IMAGE_MASKS: None,
            TOKENIZED_PROMPT: None,
            TOKENIZED_PROMPT_MASK: None,
            EXTRA + ".action_is_pad": torch.tensor([[False, False, True, True]]),
        }

        loss, _ = SmolVLAModel.compute_loss(stub, batch)

        assert float(loss) == pytest.approx(50.0), "distillation steps must not be masked"

    @staticmethod
    def _compute_val_loss(
        squared_error: torch.Tensor,
        action_is_pad: torch.Tensor | None,
        pred_len: int | None = None,
    ) -> float:
        """Run ``SmolVLAModel.compute_val_loss`` against a stubbed model.

        Ground truth is pinned to zeros and the prediction to ``sqrt(error)``, so
        the per-element squared error is exactly ``squared_error``.

        Args:
            squared_error: Desired per-element squared error, shaped
                ``(batch, chunk, action_dim)``.
            action_is_pad: Optional ``(batch, chunk)`` bool padding mask.
            pred_len: Optional shorter prediction length, emulating a chunk
                clipped by ``n_action_steps``.

        Returns:
            The scalar validation loss.
        """
        from types import SimpleNamespace

        from physicalai.data.observation import ACTION, EXTRA
        from physicalai.policies.smolvla.model import SmolVLAModel

        bsize, chunk, action_dim = squared_error.shape
        predicted = squared_error.sqrt()
        if pred_len is not None:
            predicted = predicted[:, :pred_len]

        batch: dict = {}
        if action_is_pad is not None:
            batch[EXTRA + ".action_is_pad"] = action_is_pad

        stub = SimpleNamespace(
            _preprocess_batch=lambda b: b,
            _prepare_action=lambda _b: torch.zeros(bsize, chunk, action_dim),
            action_dim=action_dim,
            predict_action_chunk=lambda _b: predicted,
        )
        loss, _ = SmolVLAModel.compute_val_loss(stub, batch)
        return float(loss)

    def test_val_loss_excludes_padded_steps(self) -> None:
        """``val/loss`` must measure real frames, not repeated terminal actions."""
        squared_error = torch.tensor([[[1.0, 1.0], [1.0, 1.0], [99.0, 99.0], [99.0, 99.0]]])
        action_is_pad = torch.tensor([[False, False, True, True]])

        masked = self._compute_val_loss(squared_error, action_is_pad)
        unmasked = self._compute_val_loss(squared_error, None)

        assert masked == pytest.approx(1.0)
        assert unmasked == pytest.approx(50.0), "without a mask the padding dominates"

    def test_val_loss_denominator_counts_only_valid_steps(self) -> None:
        """Valid elements set the denominator, so the metric keeps its scale."""
        squared_error = torch.tensor([[[2.0, 2.0], [2.0, 2.0], [99.0, 99.0], [99.0, 99.0]]])
        action_is_pad = torch.tensor([[False, False, True, True]])

        assert self._compute_val_loss(squared_error, action_is_pad) == pytest.approx(2.0)

    def test_val_loss_mask_is_clipped_to_the_prediction_length(self) -> None:
        """The mask is sliced to ``min_len`` when ``n_action_steps`` clips the chunk."""
        squared_error = torch.tensor([[[5.0, 5.0], [5.0, 5.0], [99.0, 99.0], [99.0, 99.0]]])
        action_is_pad = torch.tensor([[False, False, True, True]])

        # pred_len=3 leaves one padded step inside the compared window, so the
        # mask still has to do work after being trimmed from 4 to 3.
        assert self._compute_val_loss(squared_error, action_is_pad, pred_len=3) == pytest.approx(5.0)

    def test_val_loss_without_mask_falls_back_to_plain_mean(self) -> None:
        """Batches without the key keep the previous behaviour."""
        assert self._compute_val_loss(torch.full((2, 3, 2), 4.0), None) == pytest.approx(4.0)


class TestNoiseDefault:
    def test_random_noise_is_on_by_default(self) -> None:
        """The model uses this flag for the training noise too; zero training noise lets the
        flow-matching target be read off ``x_t``, so the loss collapses and the policy learns nothing."""
        assert SmolVLA(pretrained_name_or_path=None).use_random_input_noise is True


class TestNoiseInput:
    """Exports take the start noise as an input; the runtime's ``noise`` preprocessor draws it per call.

    OpenVINO's GPU plugin returns the same values from in-graph random ops on every call.
    """

    @staticmethod
    def _stub(*, rtc: bool, random_noise: bool = True) -> Any:
        from physicalai.policies.smolvla import SmolVLA

        class _ModelStub:
            def __init__(self) -> None:
                self._model = torch.nn.Linear(1, 1)

        stub = SimpleNamespace(
            model=_ModelStub(),
            config=_config_with_features(
                chunk_size=20, n_action_steps=20, max_action_dim=32, use_random_input_noise=random_noise
            ),
            rtc_enabled=rtc,
        )
        stub.inputs_schema = SmolVLA.inputs_schema.fget(stub)  # type: ignore[attr-defined]
        stub.outputs_schema = SmolVLA.outputs_schema.fget(stub)  # type: ignore[attr-defined]
        return stub

    @pytest.mark.parametrize("rtc", [False, True])
    def test_sample_input_has_noise(self, rtc: bool) -> None:
        from physicalai.data.constants import NOISE
        from physicalai.policies.smolvla import SmolVLA

        sample = SmolVLA.sample_input.fget(self._stub(rtc=rtc))  # type: ignore[attr-defined]

        assert sample[NOISE].shape == (1, 20, 32)
        assert sample[NOISE].dtype == torch.float32

    @pytest.mark.parametrize(
        ("backend", "expected"),
        [("onnx", [[20, 32]]), ("openvino", [[20, 32]]), ("executorch", [[20, 32]]), ("torch", [])],
    )
    def test_manifest_draws_the_noise_for_graph_exports(self, backend: str, expected: list) -> None:
        """Graph exports get the noise from the runtime; eager torch samples it itself."""
        from physicalai.policies.smolvla import SmolVLA

        args = SmolVLA.extra_export_args.fget(self._stub(rtc=False))  # type: ignore[attr-defined]
        noise = [spec.model_dump() for spec in args[backend].preprocessors_specs if spec.type == "noise"]

        assert [spec["shape"] for spec in noise] == expected

    def test_executorch_export_is_supported_with_portable_delegate(self) -> None:
        from physicalai.export import ExportBackend
        from physicalai.policies.smolvla import SmolVLA

        assert ExportBackend.EXECUTORCH in SmolVLA.get_supported_export_backends()

        args = SmolVLA.extra_export_args.fget(self._stub(rtc=False))  # type: ignore[attr-defined]
        export_args = args["executorch"]

        assert export_args.delegate == "portable"
        assert export_args.preprocessors_specs[-1].type == "hf_tokenizer"
        assert export_args.preprocessors_specs[-1].revision == "7b375e1b73b11138ff12fe22c8f2822d8fe03467"

    def test_zero_start_noise_stays_in_the_graph(self) -> None:
        """With ``use_random_input_noise=False`` eager inference starts from zeros; exports must too."""
        from physicalai.data.constants import NOISE
        from physicalai.policies.smolvla import SmolVLA

        stub = self._stub(rtc=False, random_noise=False)
        args = SmolVLA.extra_export_args.fget(stub)  # type: ignore[attr-defined]

        assert NOISE not in {feature.name for feature in stub.inputs_schema}
        assert not [spec for backend in args.values() for spec in backend.preprocessors_specs if spec.type == "noise"]

    def test_openvino_inputs_keep_one_name(self) -> None:
        """Tracing leaves aliases on the noise and RTC inputs; the runtime routes inputs by name."""
        from physicalai.data.constants import NOISE, RTC_EXECUTION_HORIZON, RTC_INFERENCE_DELAY, RTC_MAX_GUIDANCE_WEIGHT
        from physicalai.data.observation import PREV_CHUNK_LEFT_OVER
        from physicalai.policies.smolvla import SmolVLA

        args = SmolVLA.extra_export_args.fget(self._stub(rtc=True))  # type: ignore[attr-defined]
        names = {NOISE, PREV_CHUNK_LEFT_OVER, RTC_INFERENCE_DELAY, RTC_MAX_GUIDANCE_WEIGHT, RTC_EXECUTION_HORIZON}

        assert names <= set(args["openvino"].inputs)

    def test_manifest_normalizers_use_feature_statistics(self) -> None:
        from physicalai.data.observation import ACTION, STATE
        from physicalai.policies.smolvla import SmolVLA

        args = SmolVLA.extra_export_args.fget(self._stub(rtc=False))  # type: ignore[attr-defined]
        specs = {spec.type: spec.model_dump() for spec in args["openvino"].preprocessors_specs}
        post = {spec.type: spec.model_dump() for spec in args["openvino"].postprocessors_specs}

        assert specs["normalize"]["stats"] == {STATE: {"mean": [0.0] * 10, "std": [1.0] * 10}}
        assert post["denormalize"]["stats"] == {ACTION: {"mean": [0.0] * 7, "std": [1.0] * 7}}


# ============================================================================ #
# Construction and checkpoint lifecycle                                        #
# ============================================================================ #

_TINY_VOCAB = 64
_LONG_HORIZON = 100
_TINY_ARGS: dict[str, Any] = {
    "num_vlm_layers": 2,
    "num_expert_layers": -1,
    "self_attn_every_n_layers": 2,
    "chunk_size": 4,
    "n_action_steps": 4,
    "resize_imgs_with_padding": (32, 32),
    "dtype": "float32",
    "num_steps": 2,
    "tokenizer_max_length": 8,
    "max_state_dim": 8,
    "max_action_dim": 8,
}


def _tiny_features(
    state_dim: int = 6,
    action_dim: int = 4,
    cameras: tuple[str, ...] = ("top",),
    mean: float = 0.1,
) -> tuple[list[Feature], list[Feature]]:
    inputs = [
        _feature("state", FeatureType.STATE, (state_dim,), mean=mean, std=2.0),
        *(_feature(camera, FeatureType.VISUAL, (3, 32, 32)) for camera in cameras),
    ]
    return inputs, [_feature("action", FeatureType.ACTION, (action_dim,), mean=mean, std=2.0)]


def _tiny_obs(state_dim: int = 6, action_dim: int = 4, cameras: tuple[str, ...] = ("top",)) -> Any:
    from physicalai.data import Observation

    generator = torch.Generator().manual_seed(0)
    return Observation(
        state=torch.randn(2, state_dim, generator=generator),
        images={camera: torch.rand(2, 3, 32, 32, generator=generator) for camera in cameras},
        action=torch.randn(2, 4, action_dim, generator=generator),
        task=["pick", "place"],
    )


def _predict(policy: SmolVLA, obs: Any) -> torch.Tensor:
    policy.eval()
    torch.manual_seed(0)
    return policy.predict_action_chunk(obs)


def _save(policy: SmolVLA, path: Any) -> dict[str, Any]:
    from lightning.pytorch import __version__ as lightning_version

    checkpoint = {
        "state_dict": policy.state_dict(),
        "hyper_parameters": dict(policy.hparams),
        "pytorch-lightning_version": lightning_version,
    }
    policy.on_save_checkpoint(checkpoint)
    torch.save(checkpoint, path)
    return checkpoint


def _attach_dataset(policy: SmolVLA, inputs: list[Feature], outputs: list[Feature]) -> None:
    from unittest.mock import MagicMock

    from physicalai.data import Dataset

    dataset = MagicMock(spec=Dataset)
    dataset.observation_features = {feature.name: feature for feature in inputs}
    dataset.action_features = {feature.name: feature for feature in outputs}
    policy.trainer = MagicMock()
    policy.trainer.datamodule.train_dataset = dataset


@pytest.fixture
def tiny_vlm(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the SmolVLM2 backbone and tokenizer with offline, randomly initialized miniatures."""
    from transformers import AutoModel, AutoModelForImageTextToText, SmolVLMConfig, SmolVLMForConditionalGeneration

    from physicalai.policies.smolvla import model as smolvla_model
    from physicalai.policies.smolvla.preprocessor import SmolVLAPreprocessor

    class _Config:
        @staticmethod
        def from_pretrained(_model_id: str) -> SmolVLMConfig:
            return SmolVLMConfig(
                text_config={
                    "model_type": "llama",
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "vocab_size": _TINY_VOCAB,
                },
                vision_config={
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "image_size": 32,
                    "patch_size": 8,
                },
                scale_factor=2,
            )

    class _Processor:
        @staticmethod
        def from_pretrained(_model_id: str) -> SimpleNamespace:
            return SimpleNamespace(tokenizer=SimpleNamespace(fake_image_token_id=1, global_image_token_id=2))

    def _tokenizer(_self: SmolVLAPreprocessor) -> Any:
        def tokenize(text: list[str], max_length: int, **_kwargs: Any) -> dict[str, torch.Tensor]:
            ids = torch.tensor([
                [3 + (sum(map(ord, t)) + i) % (_TINY_VOCAB - 3) for i in range(max_length)] for t in text
            ])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        return tokenize

    monkeypatch.setattr(
        smolvla_model,
        "_lazy_import_transformers",
        lambda: (_Config, AutoModel, AutoModelForImageTextToText, _Processor, SmolVLMForConditionalGeneration),
    )
    monkeypatch.setattr(SmolVLAPreprocessor, "tokenizer", property(_tokenizer))


@pytest.mark.usefixtures("tiny_vlm")
class TestSmolVLAConfigLifecycle:
    """Feature-based construction and self-contained checkpoint reconstruction."""

    @pytest.fixture
    def policy(self) -> SmolVLA:
        inputs, outputs = _tiny_features()
        return SmolVLA(pretrained_name_or_path=None, input_features=inputs, output_features=outputs, **_TINY_ARGS)

    def test_explicit_features_materialize_eagerly(self, policy: SmolVLA) -> None:
        assert policy.model is not None
        assert policy.model.action_dim == 4
        assert _predict(policy, _tiny_obs()).shape == (2, 4, 4)

    @pytest.mark.parametrize("partial", [False, True])
    def test_features_without_full_statistics_use_exportable_defaults(self, partial: bool, tmp_path: Path) -> None:
        from physicalai.data.observation import ACTION, STATE

        inputs, outputs = _tiny_features()
        inputs[0] = replace(
            inputs[0], normalization_data=NormalizationParameters(mean=[0.5] * 6) if partial else None
        )
        outputs[0] = replace(
            outputs[0], normalization_data=NormalizationParameters(std=[2.0] * 4) if partial else None
        )
        policy = SmolVLA(pretrained_name_or_path=None, input_features=inputs, output_features=outputs, **_TINY_ARGS)

        expected = _predict(policy, _tiny_obs())
        assert expected.shape == (2, 4, 4)
        args = policy.extra_export_args["openvino"]
        pre = {spec.type: spec.model_dump() for spec in args.preprocessors_specs}
        post = {spec.type: spec.model_dump() for spec in args.postprocessors_specs}
        assert pre["normalize"]["stats"][STATE] == {"mean": [0.5 if partial else 0.0] * 6, "std": [1.0] * 6}
        assert post["denormalize"]["stats"][ACTION] == {"mean": [0.0] * 4, "std": [2.0 if partial else 1.0] * 4}
        for statistic, value in pre["normalize"]["stats"][STATE].items():
            actual = policy._preprocessor._state_action_normalizer.buffers_lookup[STATE][statistic]  # noqa: SLF001
            torch.testing.assert_close(actual, torch.tensor(value))
        for statistic, value in post["denormalize"]["stats"][ACTION].items():
            actual = policy._postprocessor._action_denormalizer.buffers_lookup[ACTION][statistic]  # noqa: SLF001
            torch.testing.assert_close(actual, torch.tensor(value))

        _save(policy, tmp_path / "missing_stats.ckpt")
        restored = SmolVLA.load_from_checkpoint(tmp_path / "missing_stats.ckpt")
        torch.testing.assert_close(_predict(restored, _tiny_obs()), expected)

        inputs, outputs = _tiny_features(mean=0.25)
        _attach_dataset(policy, inputs, outputs)
        with patch("physicalai.policies.smolvla.policy.reformat_dataset_to_match_policy"):
            policy.setup("fit")
        assert policy.config.input_features == inputs
        assert policy.config.output_features == outputs
        assert _predict(policy, _tiny_obs()).shape == (2, 4, 4)

    def test_lazy_policy_waits_for_features(self) -> None:
        policy = SmolVLA(pretrained_name_or_path=None, **_TINY_ARGS)
        assert policy.model is None
        inputs, outputs = _tiny_features()
        _attach_dataset(policy, inputs, outputs)
        with patch("physicalai.policies.smolvla.policy.reformat_dataset_to_match_policy"):
            policy.setup("validate")
        assert policy.model is not None
        assert policy.config.input_features == inputs

    def test_from_config(self, policy: SmolVLA) -> None:
        restored = SmolVLA.from_config(policy.config, optimizer_lr=3e-4)
        assert restored.config == policy.config
        assert restored.optimizer_lr == 3e-4
        with pytest.raises(TypeError, match="recipe"):
            SmolVLA.from_config(policy.config, chunk_size=8)

    def test_checkpoint_round_trip_restores_offline(self, policy: SmolVLA, tmp_path: Path) -> None:
        expected = _predict(policy, _tiny_obs())
        checkpoint = _save(policy, tmp_path / "policy.ckpt")
        assert checkpoint["policy_config_version"] == 1
        assert "dataset_stats" not in checkpoint["hyper_parameters"]

        with patch("physicalai.policies.smolvla.policy.hf_hub_download", side_effect=AssertionError("network")):
            restored = SmolVLA.load_from_checkpoint(tmp_path / "policy.ckpt")

        assert restored.config == policy.config
        torch.testing.assert_close(_predict(restored, _tiny_obs()), expected)

    def test_checkpoint_round_trip_restores_horizon_above_default(self, tmp_path: Path) -> None:
        """Restore an action horizon that exceeds the default constructor chunk size."""
        inputs, outputs = _tiny_features()
        policy = SmolVLA(
            pretrained_name_or_path=None,
            input_features=inputs,
            output_features=outputs,
            **{**_TINY_ARGS, "chunk_size": _LONG_HORIZON, "n_action_steps": _LONG_HORIZON},
        )
        expected = _predict(policy, _tiny_obs())
        checkpoint = _save(policy, tmp_path / "long_horizon.ckpt")
        assert "chunk_size" not in checkpoint["hyper_parameters"]

        with patch("physicalai.policies.smolvla.policy.hf_hub_download", side_effect=AssertionError("network")):
            restored = SmolVLA.load_from_checkpoint(tmp_path / "long_horizon.ckpt")

        assert restored.config.chunk_size == _LONG_HORIZON
        assert restored.config.n_action_steps == _LONG_HORIZON
        torch.testing.assert_close(_predict(restored, _tiny_obs()), expected)

    def test_legacy_normalizer_keys_load_with_strict_state_dict(self, policy: SmolVLA, tmp_path: Path) -> None:
        """Migrate pre-refactor state-normalizer keys before Lightning's strict load."""
        expected = _predict(policy, _tiny_obs())
        path = tmp_path / "legacy_normalizer.ckpt"
        checkpoint = _save(policy, path)
        state_dict = checkpoint["state_dict"]
        for statistic in ("mean", "std"):
            current_key = f"_preprocessor._state_action_normalizer.buffer_state.{statistic}"
            legacy_key = current_key.replace("buffer_state", "buffer_observation_state")
            state_dict[legacy_key] = state_dict.pop(current_key)
        torch.save(checkpoint, path)

        with patch("physicalai.policies.smolvla.policy.hf_hub_download", side_effect=AssertionError("network")):
            restored = SmolVLA.load_from_checkpoint(path)

        torch.testing.assert_close(_predict(restored, _tiny_obs()), expected)

    def test_custom_feature_normalizer_keys_migrate_by_feature_type(self, tmp_path: Path) -> None:
        """Legacy custom feature-name buffers migrate to model batch-key buffers."""
        inputs = [
            _feature("joints", FeatureType.STATE, (6,), mean=0.1, std=2.0),
            _feature("top", FeatureType.VISUAL, (3, 32, 32)),
        ]
        outputs = [_feature("joint_targets", FeatureType.ACTION, (4,), mean=0.1, std=2.0)]
        policy = SmolVLA(
            pretrained_name_or_path=None,
            input_features=inputs,
            output_features=outputs,
            **_TINY_ARGS,
        )
        expected = _predict(policy, _tiny_obs())
        path = tmp_path / "legacy_custom_features.ckpt"
        checkpoint = _save(policy, path)
        state_dict = checkpoint["state_dict"]
        aliases = (
            (
                "_preprocessor._state_action_normalizer.buffer_state",
                "_preprocessor._state_action_normalizer.buffer_joints",
            ),
            (
                "_preprocessor._state_action_normalizer.buffer_action",
                "_preprocessor._state_action_normalizer.buffer_joint_targets",
            ),
            (
                "_postprocessor._action_denormalizer.buffer_action",
                "_postprocessor._action_denormalizer.buffer_joint_targets",
            ),
        )
        for current_prefix, legacy_prefix in aliases:
            for statistic in ("mean", "std"):
                state_dict[f"{legacy_prefix}.{statistic}"] = state_dict.pop(f"{current_prefix}.{statistic}")
        torch.save(checkpoint, path)

        with patch("physicalai.policies.smolvla.policy.hf_hub_download", side_effect=AssertionError("network")):
            restored = SmolVLA.load_from_checkpoint(path)

        assert [feature.name for feature in restored.config.input_features if feature.ftype is FeatureType.STATE] == [
            "joints",
        ]
        assert restored.config.output_features[0].name == "joint_targets"
        torch.testing.assert_close(_predict(restored, _tiny_obs()), expected)

    def test_runtime_overrides_apply_on_checkpoint_load(self, policy: SmolVLA, tmp_path: Path) -> None:
        _save(policy, tmp_path / "policy.ckpt")

        restored = SmolVLA.load_from_checkpoint(
            tmp_path / "policy.ckpt",
            num_steps=1,
            snapflow_enabled=True,
            train_expert_only=False,
            chunk_size=99,
        )

        assert restored.config.num_steps == 1
        assert restored.config.snapflow_enabled is True
        assert restored.inner_model._snapflow_enabled is True  # noqa: SLF001
        assert restored.train_expert_only is False
        assert restored.config.chunk_size == 4, "architecture comes from the checkpoint"

    def test_legacy_checkpoint_migrates_without_changing_tensors(self, policy: SmolVLA, tmp_path: Path) -> None:
        from lightning.pytorch import __version__ as lightning_version

        expected = _predict(policy, _tiny_obs())
        legacy_config = {
            **{k: v for k, v in policy.config.to_dict().items() if k not in {"input_features", "output_features"}},
            "optimizer_lr": 1e-4,
            "train_expert_only": True,
            "compile_model": False,
            "load_vlm_weights": False,
        }
        stats = {
            "observation.state": {"name": "state", "type": "STATE", "shape": (6,), "mean": [0.1] * 6, "std": [2.0] * 6},
            "observation.images.top": {
                "name": "top",
                "type": "VISUAL",
                "shape": (3, 32, 32),
                "mean": [0.0] * 3,
                "std": [1.0] * 3,
            },
            "action": {"name": "action", "type": "ACTION", "shape": (4,), "mean": [0.0] * 4, "std": [1.0] * 4},
        }
        hparams = {"config": legacy_config, "dataset_stats": stats, **dict(policy.hparams), "chunk_size": 4}
        torch.save(
            {
                "state_dict": policy.state_dict(),
                "hyper_parameters": hparams,
                "pytorch-lightning_version": lightning_version,
            },
            tmp_path / "legacy.ckpt",
        )

        restored = SmolVLA.load_from_checkpoint(tmp_path / "legacy.ckpt")

        assert [f.name for f in restored.config.input_features] == ["state", "top"]
        torch.testing.assert_close(_predict(restored, _tiny_obs()), expected)
        # The saved action stats were stale; the restored config follows the checkpoint tensors.
        action_norm = restored.config.output_features[0].normalization_data
        assert action_norm is not None
        assert action_norm.mean == pytest.approx([0.1] * 4)

    def test_invalid_checkpoint_metadata_fails(self, policy: SmolVLA) -> None:
        with pytest.raises(ValueError, match="policy_config_version"):
            policy.on_load_checkpoint({"policy_config": policy.config.to_dict(), "policy_config_version": 2})
        with pytest.raises(TypeError, match="dataset_stats"):
            policy.on_load_checkpoint({"hyper_parameters": {"config": {}}})

    @pytest.mark.parametrize("training", [True, False])
    def test_checkpoint_rebuilt_processors_follow_policy_device(self, policy: SmolVLA, training: bool) -> None:
        checkpoint = {"policy_config": policy.config.to_dict(), "policy_config_version": 1}
        policy.to("meta").train(training)

        policy.on_load_checkpoint(checkpoint)

        for processor in (policy._preprocessor, policy._postprocessor):  # noqa: SLF001
            assert processor is not None
            assert processor.training is training
            tensors = [*processor.parameters(), *processor.buffers()]
            assert tensors
            assert all(tensor.device == policy.device for tensor in tensors)

    def test_pretrained_features_are_replaced_by_the_dataset(self, policy: SmolVLA) -> None:
        pretrained_config = policy.config
        with patch.object(SmolVLA, "_from_hf", return_value=(pretrained_config, None)):
            pretrained = SmolVLA(pretrained_name_or_path="stub/repo", **_TINY_ARGS)
        model = pretrained.model

        inputs, outputs = _tiny_features(state_dim=3, action_dim=2, cameras=("left", "right"), mean=0.5)
        _attach_dataset(pretrained, inputs, outputs)
        with patch("physicalai.policies.smolvla.policy.reformat_dataset_to_match_policy"):
            pretrained.setup("fit")

        assert pretrained.model is model, "features are a processor contract; the model is reused"
        assert pretrained.model.action_dim == 2
        assert pretrained.config.input_features == inputs
        normalizer = pretrained._preprocessor._state_action_normalizer  # noqa: SLF001
        assert normalizer.buffers_lookup["state"]["mean"].tolist() == pytest.approx([0.5] * 3)
        assert _predict(pretrained, _tiny_obs(state_dim=3, action_dim=2, cameras=("left", "right"))).shape == (2, 4, 2)

    @pytest.mark.parametrize("explicit_kind", ["input", "output"])
    @pytest.mark.parametrize("stage", ["fit", "validate"])
    @pytest.mark.parametrize("matching", [True, False])
    def test_partial_pretrained_features_bind_independently(
        self, policy: SmolVLA, explicit_kind: str, stage: str, matching: bool
    ) -> None:
        """Only caller-supplied features are binding before dataset setup."""
        inputs, outputs = _tiny_features(state_dim=3, action_dim=2, cameras=("left", "right"))
        explicit_inputs, explicit_outputs = (inputs, outputs) if matching else _tiny_features()
        kwargs = (
            {"input_features": explicit_inputs} if explicit_kind == "input" else {"output_features": explicit_outputs}
        )
        with patch.object(SmolVLA, "_from_hf", return_value=(policy.config, None)):
            pretrained = SmolVLA(pretrained_name_or_path="stub/repo", **_TINY_ARGS, **kwargs)
        model = pretrained.model
        _attach_dataset(pretrained, inputs, outputs)

        if not matching:
            with pytest.raises(ValueError, match="training dataset features"):
                pretrained.setup(stage)
            assert pretrained.model is model
            return

        with patch("physicalai.policies.smolvla.policy.reformat_dataset_to_match_policy"):
            pretrained.setup(stage)
        assert pretrained.model is model
        assert pretrained.config.input_features == inputs
        assert pretrained.config.output_features == outputs
        assert _predict(pretrained, _tiny_obs(state_dim=3, action_dim=2, cameras=("left", "right"))).shape == (2, 4, 2)

    @pytest.mark.parametrize("explicit_kind", ["input", "output"])
    @pytest.mark.parametrize("matching", [True, False])
    def test_partial_pretrained_features_on_checkpoint_load(
        self, policy: SmolVLA, explicit_kind: str, matching: bool
    ) -> None:
        """Checkpoint compatibility honors each feature list's provenance."""
        inputs, outputs = _tiny_features(state_dim=3, action_dim=2, cameras=("left", "right"))
        explicit_inputs, explicit_outputs = (inputs, outputs) if matching else _tiny_features()
        kwargs = (
            {"input_features": explicit_inputs} if explicit_kind == "input" else {"output_features": explicit_outputs}
        )
        with patch.object(SmolVLA, "_from_hf", return_value=(policy.config, None)):
            pretrained = SmolVLA(pretrained_name_or_path="stub/repo", **_TINY_ARGS, **kwargs)
        checkpoint_config = replace(policy.config, input_features=inputs, output_features=outputs)
        checkpoint = {"policy_config_version": 1, "policy_config": checkpoint_config.to_dict()}

        if not matching:
            with pytest.raises(ValueError, match="Checkpoint config does not match"):
                pretrained.on_load_checkpoint(checkpoint)
            return

        pretrained.on_load_checkpoint(checkpoint)
        assert pretrained.config.input_features == inputs
        assert pretrained.config.output_features == outputs
        assert _predict(pretrained, _tiny_obs(state_dim=3, action_dim=2, cameras=("left", "right"))).shape == (2, 4, 2)

    def test_binding_features_reject_a_mismatched_dataset(self, policy: SmolVLA) -> None:
        model = policy.model
        inputs, outputs = _tiny_features(state_dim=3)
        _attach_dataset(policy, inputs, outputs)
        with pytest.raises(ValueError, match="training dataset features"):
            policy.setup("fit")
        assert policy.model is model

    def test_fit_setup_adopts_dataset_statistics(self, policy: SmolVLA) -> None:
        inputs, outputs = _tiny_features(mean=0.7)
        _attach_dataset(policy, inputs, outputs)
        with patch("physicalai.policies.smolvla.policy.reformat_dataset_to_match_policy"):
            policy.setup("fit")
        normalizer = policy._postprocessor._action_denormalizer  # noqa: SLF001
        assert normalizer.buffers_lookup["action"]["mean"].tolist() == pytest.approx([0.7] * 4)

    def test_enable_snapflow_keeps_the_materialized_contract(self, policy: SmolVLA, tmp_path: Path) -> None:
        policy.enable_snapflow(alpha=0.3, num_inference_steps=1)

        assert policy.train_expert_only is True
        assert policy.hparams["snapflow_enabled"] is True
        _save(policy, tmp_path / "snapflow.ckpt")
        restored = SmolVLA.load_from_checkpoint(tmp_path / "snapflow.ckpt")
        assert restored.config.snapflow_enabled is True
        assert restored.config.snapflow_alpha == 0.3

    def test_in_place_config_mutation_is_detected_before_save(self, policy: SmolVLA) -> None:
        policy._config = SmolVLAConfig.from_dict({**policy.config.to_dict(), "max_period": 8.0})
        with pytest.raises(ValueError, match="initialized model"):
            policy.on_save_checkpoint({})


class TestPretrainedResolution:
    @pytest.mark.parametrize(("override", "expected"), [(None, 4), (2, 2)])
    def test_local_artifact_horizon(self, tmp_path: Path, override: int | None, expected: int) -> None:
        """Use the artifact horizon unless the caller supplies an override."""
        (tmp_path / "config.json").write_text('{"chunk_size": 4, "n_action_steps": 4}', encoding="utf-8")
        kwargs = {} if override is None else {"n_action_steps": override}

        policy = SmolVLA(pretrained_name_or_path=tmp_path, **kwargs)

        assert policy.config.n_action_steps == expected
        assert policy.n_action_steps == expected
        assert policy._n_action_steps == expected
        assert policy._action_queue.maxlen == expected
        assert policy.hparams["n_action_steps"] == expected

    def test_local_artifact_rejects_excessive_horizon_override(self, tmp_path: Path) -> None:
        """Validate an explicit horizon against the artifact chunk size."""
        (tmp_path / "config.json").write_text('{"chunk_size": 4, "n_action_steps": 4}', encoding="utf-8")

        with pytest.raises(ValueError, match="chunk size"):
            SmolVLA(pretrained_name_or_path=tmp_path, n_action_steps=5)

    def test_random_initialization_default_horizon(self) -> None:
        """Keep the default execution horizon for random initialization."""
        policy = SmolVLA(pretrained_name_or_path=None)

        assert policy.n_action_steps == 50
        assert policy._n_action_steps == 50
        assert policy.hparams["n_action_steps"] == 50

    def test_remote_repo_requires_a_pinned_revision(self) -> None:
        with pytest.raises(ValueError, match="commit SHA"):
            SmolVLA(pretrained_name_or_path="someone/smolvla_finetune")

    def test_base_repo_is_pinned_by_default(self) -> None:
        from physicalai.policies.smolvla.policy import SMOLVLA_BASE_REVISION

        with (
            patch("physicalai.policies.smolvla.policy.hf_hub_download", side_effect=RuntimeError("stop")) as download,
            pytest.raises(RuntimeError, match="stop"),
        ):
            SmolVLA()
        assert download.call_args.kwargs["revision"] == SMOLVLA_BASE_REVISION

    @pytest.mark.parametrize("name", ["../model.safetensors", "a/b.safetensors", "stats.pkl", ""])
    def test_unsafe_state_file_names_are_rejected(self, name: str) -> None:
        from physicalai.policies.smolvla.pretrained_utils import validate_hub_filename

        with pytest.raises(ValueError, match="Unsafe"):
            validate_hub_filename(name)

    @staticmethod
    @pytest.mark.parametrize("policy_name", ["pi05", "smolvla"])
    def test_local_unsafe_state_file_fails_stats_extraction(policy_name: str, tmp_path: Path) -> None:
        """Reject unsafe filenames instead of falling back to default statistics."""
        preprocessor_file = tmp_path / "policy_preprocessor.json"
        preprocessor_file.write_text(
            '{"steps": [{"registry_name": "normalizer", "state_file": "../stats.safetensors"}]}', encoding="utf-8",
        )
        extract_stats = extract_pi05_stats if policy_name == "pi05" else extract_smolvla_stats

        with pytest.raises(ValueError, match="Unsafe file name"):
            extract_stats({}, preprocessor_file, tmp_path)


class TestFullgraphCompilable:
    """The image/time-embedding paths of ``sample_actions`` must not graph-break."""

    @staticmethod
    def _embeddings() -> torch.nn.Module:
        from transformers.models.idefics3.configuration_idefics3 import Idefics3VisionConfig
        from transformers.models.idefics3.modeling_idefics3 import Idefics3VisionEmbeddings

        torch.manual_seed(0)
        cfg = Idefics3VisionConfig(hidden_size=32, image_size=64, patch_size=16, num_channels=3)
        return Idefics3VisionEmbeddings(cfg).eval()

    @pytest.mark.parametrize("shape", [(1, 3, 64, 64), (2, 3, 64, 64), (1, 3, 32, 48), (3, 3, 48, 32)])
    def test_all_valid_patch_embedding_matches_transformers(self, shape: tuple[int, ...]) -> None:
        from physicalai.policies.smolvla.model import _embed_patches_all_valid

        emb = self._embeddings()
        pixels = torch.randn(*shape)
        mask = torch.ones(shape[0], shape[2] // 16, shape[3] // 16, dtype=torch.bool)
        with torch.no_grad():
            assert torch.equal(_embed_patches_all_valid(emb, pixels), emb(pixels, mask))

    def test_all_valid_patch_embedding_compiles_fullgraph(self) -> None:
        from physicalai.policies.smolvla.model import _embed_patches_all_valid

        emb = self._embeddings()
        pixels = torch.randn(1, 3, 64, 64)
        compiled = torch.compile(_embed_patches_all_valid, backend="eager", fullgraph=True)
        with torch.no_grad():
            assert torch.equal(compiled(emb, pixels), _embed_patches_all_valid(emb, pixels))

    @pytest.mark.parametrize(("device", "has_fp64", "expected"), [("xpu", False, torch.float32), ("xpu", True, torch.float64)])
    def test_safe_dtype_follows_xpu_fp64_capability(
        self, monkeypatch: pytest.MonkeyPatch, device: str, has_fp64: bool, expected: torch.dtype
    ) -> None:
        from physicalai.policies.smolvla.model import _get_safe_dtype

        monkeypatch.setattr(torch.xpu, "get_device_capability", lambda *_: {"has_fp64": has_fp64}, raising=False)
        assert _get_safe_dtype(torch.float64, device) == expected
        assert _get_safe_dtype(torch.float32, device) == torch.float32

    def test_safe_dtype_other_devices(self) -> None:
        from physicalai.policies.smolvla.model import _get_safe_dtype

        assert _get_safe_dtype(torch.float64, "cpu") == torch.float64
        assert _get_safe_dtype(torch.float64, torch.device("mps")) == torch.float32

    @pytest.mark.parametrize(("has_fp64", "expected"), [(False, torch.float32), (True, torch.float64)])
    def test_safe_dtype_compiles_fullgraph_and_queries_capability_once(
        self, monkeypatch: pytest.MonkeyPatch, has_fp64: bool, expected: torch.dtype
    ) -> None:
        """Without ``assume_constant_result`` the capability dict query graph-breaks, which fullgraph rejects."""
        from physicalai.policies.smolvla.model import _get_safe_dtype

        torch._dynamo.reset()  # noqa: SLF001  # Dynamo caches the constant result across traces.
        queries: list[int] = []

        def capability(*_: object) -> dict[str, bool]:
            queries.append(1)
            return {"has_fp64": has_fp64}

        monkeypatch.setattr(torch.xpu, "get_device_capability", capability, raising=False)

        def fn(x: torch.Tensor) -> torch.Tensor:
            return x.to(_get_safe_dtype(torch.float64, "xpu")) + 1

        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        x = torch.ones(2)
        assert compiled(x).dtype == expected
        traced = len(queries)
        assert traced >= 1
        compiled(x)
        compiled(x)
        assert len(queries) == traced


class TestCompileOptions:
    """``compile_model`` limits Inductor fusion where the model runs on Intel XPU, where default fusion miscompiles it."""

    @staticmethod
    def _build_with_recorded_compile(
        monkeypatch: pytest.MonkeyPatch,
    ) -> tuple[Any, list[tuple[str, dict[str, Any]]]]:
        from physicalai.policies.smolvla import model as smolvla_model

        calls: list[tuple[str, dict[str, Any]]] = []

        def record(fn: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            calls.append((fn.__name__, kwargs))
            return fn

        monkeypatch.setattr(smolvla_model, "VLAFlowMatching", lambda **_: torch.nn.Identity())
        monkeypatch.setattr(torch, "compile", record)
        monkeypatch.setattr(torch, "set_float32_matmul_precision", lambda *_: None)
        return smolvla_model.SmolVLAModel(1, compile_model=True), calls

    def test_options_limit_fusion_on_xpu(self) -> None:
        from physicalai.policies.smolvla.model import _compile_kwargs

        assert _compile_kwargs("xpu") == {"options": {"max_fusion_size": 1}}

    @pytest.mark.parametrize("device_type", ["cpu", "cuda", "mps"])
    def test_default_mode_on_other_devices(self, device_type: str) -> None:
        from physicalai.policies.smolvla.model import _compile_kwargs

        assert _compile_kwargs(device_type) == {"mode": "default"}

    def test_option_name_exists_in_inductor_config(self) -> None:
        inductor_config = pytest.importorskip("torch._inductor.config")
        # No skip on a missing option: torch.compile raises on unknown options, so XPU users would hit it.
        assert hasattr(inductor_config, "max_fusion_size")

    def test_cpu_model_on_xpu_host_keeps_default_compilation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
        _, calls = self._build_with_recorded_compile(monkeypatch)

        assert [name for name, _ in calls] == ["predict_action_chunk", "forward"]
        assert all(kwargs == {"mode": "default"} for _, kwargs in calls)
        # torch.compile rejects `mode` together with `options`
        assert all(not ({"mode", "options"} <= kwargs.keys()) for _, kwargs in calls)

    def test_moving_between_device_types_reselects_options(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from physicalai.policies.smolvla.model import SmolVLAModel

        model, calls = self._build_with_recorded_compile(monkeypatch)
        calls.clear()

        device_type = "xpu"
        monkeypatch.setattr(SmolVLAModel, "_execution_device_type", lambda _self: device_type)
        model._apply(lambda t: t)  # noqa: SLF001
        assert calls == [
            ("predict_action_chunk", {"options": {"max_fusion_size": 1}}),
            ("forward", {"options": {"max_fusion_size": 1}}),
        ]

        calls.clear()
        model._apply(lambda t: t)  # noqa: SLF001
        assert calls == []  # same device type: nothing is re-wrapped

        device_type = "cpu"
        model._apply(lambda t: t)  # noqa: SLF001
        assert [kwargs for _, kwargs in calls] == [{"mode": "default"}, {"mode": "default"}]

    def test_moving_without_compile_model_does_not_compile(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from physicalai.policies.smolvla import model as smolvla_model

        calls: list[str] = []

        def record(fn: Any, **_kwargs: Any) -> Any:  # noqa: ANN401
            calls.append(fn.__name__)
            return fn

        monkeypatch.setattr(smolvla_model, "VLAFlowMatching", lambda **_: torch.nn.Identity())
        monkeypatch.setattr(torch, "compile", record)
        model = smolvla_model.SmolVLAModel(1)
        model._apply(lambda t: t)  # noqa: SLF001
        assert calls == []
