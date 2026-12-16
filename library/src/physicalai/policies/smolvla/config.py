# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Configuration for SmolVLA model.

This module provides dataclass configurations for the SmolVLA flow matching
vision-language-action model.
For CLI usage, use the YAML config in
`configs/physicalai/smolvla/pusht/default.yaml`:
    physicalai fit --config configs/physicalai/smolvla/pusht/default.yaml
The YAML config is set up for minimum hardware (~8GB VRAM) with clear
comments on how to adjust for different GPU sizes.
Example (API):
    >>> from physicalai.policies.smolvla import SmolVLAConfig
    >>> config = SmolVLAConfig(
    ... )
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from physicalai.config import Config

from physicalai.data import Feature, FeatureType
from physicalai.policies.mixins import SnapFlowConfigMixin
from physicalai.policies.utils.features import validate_features


@dataclass(frozen=True)
class SmolVLAConfig(SnapFlowConfigMixin, Config):
    """Configuration for SmolVLA flow matching model.

    Features preserve observation and action ordering. SmolVLA requires exactly one
    state feature, at least one camera, and exactly one action feature; state and action
    widths must fit ``max_state_dim``/``max_action_dim``. Empty feature lists are allowed
    while a policy waits for dataset setup. Normalization metadata travels with the
    features. Missing state or action means and standard deviations default to zero and one,
    respectively, until dataset statistics are bound. Optimizer, scheduler, fine-tuning and
    compilation settings belong to the policy.

    Attributes:
        input_features: Ordered state and camera features without batch or temporal dimensions.
        output_features: Ordered action features without batch or temporal dimensions.
        dtype: Model precision type, either "bfloat16" or "float32". Defaults to "bfloat16".
        n_obs_steps: Number of observation steps to use. Defaults to 1.
        chunk_size: Size of action chunks for prediction. Defaults to 50.
        n_action_steps: Number of action steps to execute per model invocation. Defaults to 50.
        max_state_dim: Maximum dimension for state vectors; shorter vectors will be padded. Defaults to 32.
        max_action_dim: Maximum dimension for action vectors; shorter vectors will be padded. Defaults to 32.
        resize_imgs_with_padding: Target size (height, width) for image preprocessing with padding.
            Defaults to (512, 512).
        image_key_reorder_map: Optional mapping from dataset camera keys to policy camera indices.
            This is applied in preprocessing before image stacking. Defaults to {}.
        num_cameras: Total number of camera slots expected by the policy. Slots not covered by the batch
            image keys (or by ``image_key_reorder_map``) are filled with masked empty cameras. Values <= 0
            keep only the batch cameras. Defaults to 0.
        adapt_to_pi_aloha: Whether to convert joint and gripper values from standard Aloha space to pi internal
            runtime space. Defaults to False.
        tokenizer_max_length: Maximum length for tokenizer output. Defaults to 48.
        num_steps: Number of decoding steps for flow matching. Defaults to 10.
        use_cache: Whether to use attention caching for efficiency. Defaults to True.
        vlm_model_name: Name or path of the VLM backbone model to use.
            Defaults to "HuggingFaceTB/SmolVLM2-500M-Video-Instruct".
        add_image_special_tokens: Whether to add special tokens around image features. Defaults to False.
        attention_mode: Type of attention mechanism to use. Defaults to "cross_attn".
        prefix_length: Length of prefix for attention. Negative values indicate default behavior. Defaults to -1.
        pad_language_to: Padding strategy for language tokens ("longest" or "max_length"). Defaults to "longest".
        num_expert_layers: Number of layers in the action expert. Values <= 0 use same number as VLM. Defaults to -1.
        num_vlm_layers: Number of VLM layers to use (first N layers). Defaults to 16.
        self_attn_every_n_layers: Frequency of self-attention layer interleaving. Defaults to 2.
        expert_width_multiplier: Multiplier for action expert hidden size relative to VLM. Defaults to 0.75.
        min_period: Minimum period for sine-cosine positional encoding of timesteps. Defaults to 4e-3.
        max_period: Maximum period for sine-cosine positional encoding of timesteps. Defaults to 4.0.
        use_random_input_noise: Whether to use random noise as the initial input for the denoising process
            during inference. If False, zeros are used instead, also for the training noise, which
            breaks training. Defaults to True.

    See :class:`~physicalai.policies.mixins.SnapFlowConfigMixin` for the
    inherited ``snapflow_*`` attributes.
    """

    input_features: list[Feature] = field(default_factory=list)
    output_features: list[Feature] = field(default_factory=list)

    dtype: Literal["bfloat16", "float32"] = "bfloat16"

    n_obs_steps: int = 1
    chunk_size: int = 50
    n_action_steps: int = 50

    max_state_dim: int = 32
    max_action_dim: int = 32

    resize_imgs_with_padding: tuple[int, int] = (512, 512)

    image_key_reorder_map: dict[str, int] = field(default_factory=dict)

    num_cameras: int = 0

    adapt_to_pi_aloha: bool = False

    tokenizer_max_length: int = 48

    num_steps: int = 10

    use_cache: bool = True

    vlm_model_name: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"

    add_image_special_tokens: bool = False

    attention_mode: str = "cross_attn"

    prefix_length: int = -1

    # NOTE max_length is fixed for export compatibility (avoids dynamic input shapes).
    # It should not impact performance since masking ignores unused tokens.
    pad_language_to: str = "max_length"  # "longest"

    num_expert_layers: int = -1
    num_vlm_layers: int = 16
    self_attn_every_n_layers: int = 2
    expert_width_multiplier: float = 0.75

    min_period: float = 4e-3
    max_period: float = 4.0

    use_random_input_noise: bool = True

    def __post_init__(self) -> None:
        """Validate configuration parameters and supplied feature contracts.

        Raises:
            ValueError: If horizons, dtype, SnapFlow flags, or features are invalid.
        """
        if self.n_action_steps > self.chunk_size:
            msg = (
                f"The chunk size is the upper bound for the number of action steps per model invocation. Got "
                f"{self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
            )
            raise ValueError(msg)

        self._validate_snapflow()

        if self.dtype not in {"bfloat16", "float32"}:
            msg = f"Invalid dtype: {self.dtype}"
            raise ValueError(msg)

        self._validate_features()

    def _validate_features(self) -> None:
        validate_features(self.input_features)
        validate_features(self.output_features)
        if self.input_features:
            states = [feature for feature in self.input_features if feature.ftype is FeatureType.STATE]
            if len(states) != 1:
                msg = "SmolVLA requires exactly one state feature."
                raise ValueError(msg)
            if states[0].shape[-1] > self.max_state_dim:  # type: ignore[index]
                msg = f"State width {states[0].shape[-1]} exceeds max_state_dim={self.max_state_dim}."  # type: ignore[index]
                raise ValueError(msg)
            if not any(feature.ftype is FeatureType.VISUAL for feature in self.input_features):
                msg = "SmolVLA requires at least one visual feature."
                raise ValueError(msg)
        if self.output_features:
            if len(self.output_features) != 1 or self.output_features[0].ftype is not FeatureType.ACTION:
                msg = "SmolVLA requires exactly one action feature."
                raise ValueError(msg)
            action_dim = self.output_features[0].shape[-1]  # type: ignore[index]
            if action_dim > self.max_action_dim:
                msg = f"Action width {action_dim} exceeds max_action_dim={self.max_action_dim}."
                raise ValueError(msg)
