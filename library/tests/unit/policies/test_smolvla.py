# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for SmolVLA policy.

Fast, self-contained tests with no external dependencies (no HuggingFace model downloads).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from physicalai.config import Config
from physicalai.policies.smolvla import SmolVLA, SmolVLAConfig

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
            optimizer_lr=2e-4,
            freeze_vision_encoder=False,
            num_vlm_layers=8,
        )
        assert config.chunk_size == 100
        assert config.n_action_steps == 50
        assert config.optimizer_lr == 2e-4
        assert config.freeze_vision_encoder is False
        assert config.num_vlm_layers == 8

    def test_training_config_values(self) -> None:
        """Test training-related configuration values."""
        config = SmolVLAConfig()
        assert config.optimizer_betas == (0.9, 0.95)
        assert config.optimizer_eps == 1e-8
        assert config.optimizer_weight_decay == 1e-10
        assert config.optimizer_grad_clip_norm == 10
        assert config.scheduler_warmup_steps == 1_000
        assert config.scheduler_decay_steps is None
        assert config.scheduler_decay_lr == 2.5e-6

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
        """Test config inherits from base Config and supports serialization."""
        config = SmolVLAConfig(chunk_size=100, optimizer_lr=2e-4)
        assert isinstance(config, Config)

        # to_dict / from_dict round-trip
        config_dict = config.to_dict()
        assert config_dict["chunk_size"] == 100
        assert config_dict["optimizer_lr"] == 2e-4

        restored = SmolVLAConfig.from_dict(config_dict)
        assert restored.chunk_size == 100
        assert restored.optimizer_lr == 2e-4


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
        """Test hyperparameters are saved for checkpoint."""
        policy = SmolVLA(
            pretrained_name_or_path=None,
            chunk_size=100,
            optimizer_lr=2e-4,
            freeze_vision_encoder=False,
        )
        assert policy.hparams.chunk_size == 100
        assert policy.hparams.optimizer_lr == 2e-4
        assert policy.hparams.freeze_vision_encoder is False
        # Config dict stored in hparams
        assert "config" in policy.hparams
        assert policy.hparams["config"]["chunk_size"] == 100

    def test_save_hyperparameters_ignores_compile_model(self) -> None:
        """Test compile_model is excluded from saved hyperparameters."""
        policy = SmolVLA(pretrained_name_or_path=None, compile_model=True)
        assert "compile_model" not in policy.hparams

    def test_config_attribute(self) -> None:
        """Test SmolVLA policy has config attribute."""
        policy = SmolVLA(pretrained_name_or_path=None, chunk_size=100, optimizer_lr=2e-4)

        assert policy.config is not None
        assert policy.config.chunk_size == 100
        assert policy.config.optimizer_lr == 2e-4

    def test_n_action_steps(self) -> None:
        """Test n_action_steps is correctly set."""
        policy = SmolVLA(pretrained_name_or_path=None, n_action_steps=25, chunk_size=50)
        assert policy._n_action_steps == 25
        assert policy.config.n_action_steps == 25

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

        policy.on_load_checkpoint(checkpoint)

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
            stats=None,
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

    def test_make_preprocessors_with_stats(self) -> None:
        """Test make_smolvla_preprocessors with dataset statistics."""
        from physicalai.policies.smolvla.preprocessor import make_smolvla_preprocessors

        stats: dict[str, dict[str, list[float] | str | tuple]] = {
            "observation.state": {
                "name": "observation.state",
                "shape": (10,),
                "mean": [0.0] * 10,
                "std": [1.0] * 10,
            },
            "action": {
                "name": "action",
                "shape": (7,),
                "mean": [0.0] * 7,
                "std": [1.0] * 7,
            },
        }

        preprocessor, postprocessor = make_smolvla_preprocessors(
            max_state_dim=32,
            max_action_dim=32,
            stats=stats,
        )

        assert preprocessor is not None
        assert postprocessor is not None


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
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=valid[:, None, None, :]
        ).transpose(1, 2).reshape(batch, seq, heads * head_dim)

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
    def _call_sample_input(dataset_stats: dict) -> dict:
        """Invoke the SmolVLA.sample_input property on a minimal stub."""
        from physicalai.policies.smolvla import SmolVLA, SmolVLAConfig

        class _InnerStub:
            def __init__(self) -> None:
                # sample_input only reads device from this module's parameters.
                self._model = torch.nn.Linear(1, 1)

        class _ModelStub:
            def __init__(self) -> None:
                self._model = _InnerStub()._model

        class _Stub:
            def __init__(self, stats: dict) -> None:
                self._dataset_stats = stats
                self.model = _ModelStub()
                self.config = SmolVLAConfig()
                self.rtc_enabled = False

        stub = _Stub(dataset_stats)
        # inputs_schema is consumed by the base sample_input property.
        stub.inputs_schema = SmolVLA.inputs_schema.fget(stub)  # type: ignore[attr-defined]
        return SmolVLA.sample_input.fget(stub)  # type: ignore[attr-defined]

    def test_sample_input_single_visual_feature_with_image_in_id(self) -> None:
        """Single visual feature whose id contains 'image' produces IMAGES key."""
        from physicalai.data.observation import IMAGES, STATE

        stats = {
            "observation.state": {"name": "state", "shape": (10,), "type": "STATE"},
            "observation.image": {"name": "image", "shape": (3, 512, 512), "type": "VISUAL"},
        }
        sample_input = self._call_sample_input(stats)
        assert STATE in sample_input
        assert IMAGES in sample_input
        assert sample_input[STATE].shape == (1, 10)
        assert sample_input[IMAGES].shape == (1, 3, 512, 512)

    def test_sample_input_single_visual_feature_without_image_in_id(self) -> None:
        """Visual feature without 'image' in id is still detected via the 'type' field."""
        from physicalai.data.observation import IMAGES, STATE

        stats = {
            "observation.state": {"name": "state", "shape": (10,), "type": "STATE"},
            "observation.front_cam": {
                "name": "front_cam",
                "shape": (3, 512, 512),
                "type": "VISUAL",
            },
        }
        sample_input = self._call_sample_input(stats)
        assert STATE in sample_input
        assert IMAGES in sample_input
        assert sample_input[IMAGES].shape == (1, 3, 512, 512)

    def test_sample_input_multiple_visual_features_without_image_in_id(self) -> None:
        """Multiple visual features without 'image' in id produce per-feature IMAGES.<name> keys."""
        from physicalai.data.observation import IMAGES, STATE

        stats = {
            "observation.state": {"name": "state", "shape": (10,), "type": "STATE"},
            "observation.front_cam": {
                "name": "front_cam",
                "shape": (3, 512, 512),
                "type": "VISUAL",
            },
            "observation.wrist_cam": {
                "name": "wrist_cam",
                "shape": (3, 512, 512),
                "type": "VISUAL",
            },
        }
        sample_input = self._call_sample_input(stats)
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
        from physicalai.policies.smolvla import SmolVLA, SmolVLAConfig

        class _ModelStub:
            def __init__(self) -> None:
                self._model = torch.nn.Linear(1, 1)

        class _Stub:
            def __init__(self) -> None:
                self._dataset_stats = {
                    "observation.state": {"name": "state", "shape": (10,), "type": "STATE"},
                    "observation.image": {"name": "image", "shape": (3, 512, 512), "type": "VISUAL"},
                    "action": {"name": "action", "shape": (action_dim,), "type": "ACTION"},
                }
                self.model = _ModelStub()
                self.config = SmolVLAConfig(chunk_size=chunk_size, n_action_steps=chunk_size)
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
            _dataset_stats={ACTION: {"shape": (action_dim,)}},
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
            _dataset_stats={ACTION: {"shape": (2,)}},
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
            _dataset_stats={ACTION: {"shape": (2,)}},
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
            _dataset_stats={ACTION: {"shape": (action_dim,)}},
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
        assert SmolVLA(pretrained_name_or_path=None).config.use_random_input_noise is True


class TestNoiseInput:
    """Exports take the start noise as an input; the runtime's ``noise`` preprocessor draws it per call.

    OpenVINO's GPU plugin returns the same values from in-graph random ops on every call.
    """

    @staticmethod
    def _stub(*, rtc: bool, random_noise: bool = True) -> Any:
        from physicalai.policies.smolvla import SmolVLA, SmolVLAConfig

        class _ModelStub:
            def __init__(self) -> None:
                self._model = torch.nn.Linear(1, 1)

        stub = SimpleNamespace(
            _dataset_stats={
                "observation.state": {"name": "state", "shape": (10,), "type": "STATE"},
                "observation.image": {"name": "image", "shape": (3, 512, 512), "type": "VISUAL"},
                "action": {"name": "action", "shape": (7,), "type": "ACTION"},
            },
            model=_ModelStub(),
            config=SmolVLAConfig(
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
        return smolvla_model.SmolVLAModel({}, compile_model=True), calls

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
        model = smolvla_model.SmolVLAModel({})
        model._apply(lambda t: t)  # noqa: SLF001
        assert calls == []
