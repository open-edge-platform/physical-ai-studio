# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Configuration for Pi05 model.

This module provides dataclass configurations for the Pi05 flow matching
vision-language-action model.

Example (CLI):
    physicalai fit --config configs/physicalai/pi05/aloha/default.yaml

Example (API):
    >>> from physicalai.policies.pi05 import Pi05Config
    >>> config = Pi05Config()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from physicalai.config import Config

from physicalai.data import Feature, FeatureType
from physicalai.policies.mixins import SnapFlowConfigMixin
from physicalai.policies.mixins.peft import PeftConfigMixin
from physicalai.policies.utils.features import validate_features


@dataclass(frozen=True)
class Pi05Config(PeftConfigMixin, SnapFlowConfigMixin, Config):
    """Configuration for Pi05 flow matching model.

    Features preserve observation and action ordering. Pi05 requires exactly one state
    feature, at least one camera, and exactly one action feature no wider than
    ``max_action_dim``. Empty feature lists are allowed while a policy waits for dataset
    setup. Normalization metadata travels with the features. LoRA fields stay here
    because adapters change the model's state dict. Optimizer, scheduler, fine-tuning,
    gradient checkpointing and compilation settings belong to the policy.

    Attributes:
        input_features: Ordered state and camera features without batch or temporal dimensions.
        output_features: Ordered action features without batch or temporal dimensions.
        paligemma_variant: Gemma variant for the VLM backbone. Defaults to "gemma_2b".
        action_expert_variant: Gemma variant for the action expert. Defaults to "gemma_300m".
        dtype: Precision for model weights. Options: "bfloat16", "float32". Defaults to "bfloat16".
        n_obs_steps: Number of observation steps to use. Defaults to 1.
        chunk_size: Number of action steps to predict. Defaults to 50.
        n_action_steps: Number of action steps to execute. Defaults to 50.
        max_state_dim: Maximum dimension for state vectors. Kept for LeRobot config compatibility;
            Pi05 discretizes the unpadded state into its prompt. Defaults to 32.
        max_action_dim: Maximum dimension for action vectors; shorter vectors will be padded. Defaults to 32.
        num_inference_steps: Number of decoding steps for flow matching. Defaults to 10.
        time_sampling_beta_alpha: Alpha parameter for beta distribution time sampling. Defaults to 1.5.
        time_sampling_beta_beta: Beta parameter for beta distribution time sampling. Defaults to 1.0.
        time_sampling_scale: Scale factor for time sampling. Defaults to 0.999.
        time_sampling_offset: Offset for time sampling. Defaults to 0.001.
        min_period: Minimum period for sine-cosine positional encoding. Defaults to 4e-3.
        max_period: Maximum period for sine-cosine positional encoding. Defaults to 4.0.
        image_resolution: Target image resolution (height, width). Defaults to (224, 224).
        empty_cameras: Number of empty camera slots to add. Defaults to 0.
        tokenizer_max_length: Maximum length for tokenizer output. Defaults to 200.
        lora_*: LoRA/DoRA fine-tuning fields, see
            ``physicalai.policies.mixins.peft.PeftConfigMixin``. The default LoRA target modules
            (when ``lora_target_modules`` is ``None``) come from
            ``Pi05Model.get_default_peft_targets()``: full attention (``q``/``k``/``v``/
            ``o_proj``) and MLP (``gate``/``up``/``down_proj``) on *both* the action expert
            and the PaliGemma VLM's language model, plus the action/time projection heads
            (``action_in_proj``, ``action_out_proj``, ``time_mlp_in``, ``time_mlp_out``).
            This excludes the SnapFlow-only ``target_time_mlp_*`` heads and the vision
            tower (SigLIP backbone); pass an explicit ``lora_target_modules`` to target
            those.
        normalization_mode: Normalization method for state/action features.
            ``"QUANTILES"`` maps data to [-1, 1] using the 1st and 99th percentiles,
            which is robust to outliers. ``"MEAN_STD"`` uses zero-mean unit-variance
            normalization. Defaults to ``"QUANTILES"`` (matching lerobot pi0/pi05).
        use_random_input_noise: Whether to use random noise as the initial input for the denoising process
            during inference. If False, zeros are used instead. Defaults to True.

    See :class:`~physicalai.policies.mixins.SnapFlowConfigMixin` for the
    inherited ``snapflow_*`` attributes.
    """

    input_features: list[Feature] = field(default_factory=list)
    output_features: list[Feature] = field(default_factory=list)

    paligemma_variant: Literal["gemma_300m", "gemma_2b"] = "gemma_2b"
    action_expert_variant: Literal["gemma_300m", "gemma_2b"] = "gemma_300m"
    dtype: Literal["bfloat16", "float32"] = "bfloat16"

    n_obs_steps: int = 1
    chunk_size: int = 50
    n_action_steps: int = 50

    max_state_dim: int = 32
    max_action_dim: int = 32

    num_inference_steps: int = 10
    time_sampling_beta_alpha: float = 1.5
    time_sampling_beta_beta: float = 1.0
    time_sampling_scale: float = 0.999
    time_sampling_offset: float = 0.001
    min_period: float = 4e-3
    max_period: float = 4.0

    image_resolution: tuple[int, int] = (224, 224)

    empty_cameras: int = 0

    tokenizer_max_length: int = 200

    normalization_mode: Literal["MEAN_STD", "QUANTILES"] = "QUANTILES"

    use_random_input_noise: bool = True

    def __post_init__(self) -> None:
        """Validate configuration parameters after initialization.

        Raises:
            ValueError: If configuration parameters are invalid.
        """
        if self.n_action_steps > self.chunk_size:
            msg = f"n_action_steps ({self.n_action_steps}) cannot be greater than chunk_size ({self.chunk_size})"
            raise ValueError(msg)

        if self.paligemma_variant not in {"gemma_300m", "gemma_2b"}:
            msg = f"Invalid paligemma_variant: {self.paligemma_variant}"
            raise ValueError(msg)

        if self.action_expert_variant not in {"gemma_300m", "gemma_2b"}:
            msg = f"Invalid action_expert_variant: {self.action_expert_variant}"
            raise ValueError(msg)

        if self.dtype not in {"bfloat16", "float32"}:
            msg = f"Invalid dtype: {self.dtype}"
            raise ValueError(msg)

        if self.normalization_mode not in {"MEAN_STD", "QUANTILES"}:
            msg = f"Invalid normalization_mode: {self.normalization_mode}"
            raise ValueError(msg)

        self._validate_snapflow()
        self._validate_features()

        super().__post_init__()

    def _validate_features(self) -> None:
        validate_features(self.input_features)
        validate_features(self.output_features)
        if self.input_features:
            if sum(feature.ftype is FeatureType.STATE for feature in self.input_features) != 1:
                msg = "Pi05 requires exactly one state feature."
                raise ValueError(msg)
            if not any(feature.ftype is FeatureType.VISUAL for feature in self.input_features):
                msg = "Pi05 requires at least one visual feature."
                raise ValueError(msg)
            if any(feature.ftype not in {FeatureType.STATE, FeatureType.VISUAL} for feature in self.input_features):
                msg = "Pi05 input features must be state or visual features."
                raise ValueError(msg)
        if self.output_features:
            if len(self.output_features) != 1 or self.output_features[0].ftype is not FeatureType.ACTION:
                msg = "Pi05 requires exactly one action feature."
                raise ValueError(msg)
            action_dim = self.output_features[0].shape[-1]  # type: ignore[index]
            if action_dim > self.max_action_dim:
                msg = f"Action width {action_dim} exceeds max_action_dim={self.max_action_dim}."
                raise ValueError(msg)
