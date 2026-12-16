# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""ACT policy config."""

from __future__ import annotations

from dataclasses import dataclass, field

from physicalai.config import Config

from physicalai.data import Feature, FeatureType


@dataclass(frozen=True)
class ACTConfig(Config):
    """Configuration class for the Action Chunking Transformers policy.

    Defaults are configured for training on bimanual Aloha tasks like "insertion" or "transfer".

        Features preserve observation and action ordering. ACT requires exactly one
        state feature, at least one camera, and exactly one action feature. Empty
        feature lists are allowed for standalone configs, but a policy resolves
        its config only after the feature contract is known.
        Normalization metadata travels with the features; normalization remains on
        the model. Optimizer and compilation settings belong to the policy.

    Args:
        input_features: Ordered state and camera features without batch or temporal dimensions.
        output_features: Ordered action features without batch or temporal dimensions.
        tasks: Ordered task prompts; zero tasks disables conditioning.
        n_obs_steps: Number of environment steps worth of observations to pass to the policy (takes the
            current step and additional steps going back).
        chunk_size: The size of the action prediction "chunks" in units of environment steps.
        n_action_steps: The number of action steps to run in the environment for one invocation of the policy.
            This should be no greater than the chunk size. For example, if the chunk size size 100, you may
            set this to 50. This would mean that the model predicts 100 steps worth of actions, runs 50 in the
            environment, and throws the other 50 out.
        vision_backbone: Name of the torchvision resnet backbone to use for encoding images.
        pretrained_backbone_weights: Pretrained weights from torchvision to initialize the backbone.
            `None` means no pretrained weights.
        replace_final_stride_with_dilation: Whether to replace the ResNet's final 2x2 stride with a dilated
            convolution.
        use_imagenet_stats: Whether to normalize 3-channel visual observations using ImageNet
            mean and std ([0.485, 0.456, 0.406] and [0.229, 0.224, 0.225]) instead of empirical
            dataset statistics. Matches LeRobot's default behavior for ACT.
        pre_norm: Whether to use "pre-norm" in the transformer blocks.
        dim_model: The transformer blocks' main hidden dimension.
        n_heads: The number of heads to use in the transformer blocks' multi-head attention.
        dim_feedforward: The dimension to expand the transformer's hidden dimension to in the feed-forward
            layers.
        feedforward_activation: The activation to use in the transformer block's feed-forward layers.
        n_encoder_layers: The number of transformer layers to use for the transformer encoder.
        n_decoder_layers: The number of transformer layers to use for the transformer decoder.
        use_vae: Whether to use a variational objective during training. This introduces another transformer
            which is used as the VAE's encoder (not to be confused with the transformer encoder - see
            documentation in the policy class).
        latent_dim: The VAE's latent dimension.
        n_vae_encoder_layers: The number of transformer layers to use for the VAE's encoder.
        temporal_ensemble_coeff: Coefficient for the exponential weighting scheme to apply for temporal
            ensembling. Defaults to None which means temporal ensembling is not used. `n_action_steps` must be
            1 when using this feature, as inference needs to happen at every step to form an ensemble. For
            more information on how ensembling works, please see `ACTTemporalEnsembler`.
        dropout: Dropout to use in the transformer layers (see code for details).
        kl_weight: The weight to use for the KL-divergence component of the loss if the variational objective
            is enabled. Loss is then calculated as: `reconstruction_loss + kl_weight * kld_loss`.
    """

    input_features: list[Feature] = field(default_factory=list)
    output_features: list[Feature] = field(default_factory=list)
    tasks: list[str] = field(default_factory=list)

    # Input / output structure.
    n_obs_steps: int = 1
    chunk_size: int = 100
    n_action_steps: int = 100

    # Architecture.
    # Vision backbone.
    vision_backbone: str = "resnet18"
    pretrained_backbone_weights: str | None = "ResNet18_Weights.IMAGENET1K_V1"
    replace_final_stride_with_dilation: bool = False
    image_size: tuple[int, int] = (384, 384)
    use_imagenet_stats: bool = True
    # Transformer layers.
    pre_norm: bool = False
    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 3200
    feedforward_activation: str = "relu"
    n_encoder_layers: int = 4
    # Note: Although the original ACT implementation has 7 for `n_decoder_layers`, there is a bug in the code
    # that means only the first layer is used. Here we match the original implementation by setting this to 1.
    # See this issue https://github.com/tonyzhaozh/act/issues/25#issue-2258740521.
    n_decoder_layers: int = 1
    # VAE.
    use_vae: bool = True
    latent_dim: int = 32
    n_vae_encoder_layers: int = 4

    # Inference.
    # Note: the value used in ACT when temporal ensembling is enabled is 0.01.
    temporal_ensemble_coeff: float | None = None

    # Training and loss computation.
    dropout: float = 0.1
    kl_weight: float = 10.0

    def __post_init__(self) -> None:
        """Validate architecture, horizons, and supplied feature contracts.

        Raises:
            ValueError: If architecture dimensions, horizons, features, or tasks are invalid.
            NotImplementedError: If temporal ensembling is combined with multiple executed steps.
        """
        if self.n_obs_steps != 1:
            msg = "ACT supports exactly one observation step."
            raise ValueError(msg)
        if not 0 < self.n_action_steps <= self.chunk_size:
            msg = "n_action_steps must be in [1, chunk_size]."
            raise ValueError(msg)
        if not self.vision_backbone.startswith("resnet"):
            msg = "ACT requires a ResNet vision backbone."
            raise ValueError(msg)
        if self.temporal_ensemble_coeff is not None and self.n_action_steps != 1:
            msg = "Temporal ensembling requires n_action_steps=1."
            raise NotImplementedError(msg)
        if self.dim_model <= 0 or self.n_heads <= 0 or self.dim_model % self.n_heads:
            msg = "dim_model must be positive and divisible by n_heads."
            raise ValueError(msg)
        if len(self.image_size) != _IMAGE_DIMENSIONS or any(size <= 0 for size in self.image_size):
            msg = "image_size must contain two positive dimensions."
            raise ValueError(msg)
        if (
            len(self.tasks) == 1
            or any(not task.strip() for task in self.tasks)
            or len(set(self.tasks)) != len(self.tasks)
        ):
            msg = "tasks must contain zero or at least two unique, non-empty prompts."
            raise ValueError(msg)
        _validate_features(self.input_features)
        _validate_features(self.output_features)
        if self.input_features:
            if sum(feature.ftype is FeatureType.STATE for feature in self.input_features) != 1:
                msg = "ACT requires exactly one state feature."
                raise ValueError(msg)
            if not any(feature.ftype is FeatureType.VISUAL for feature in self.input_features):
                msg = "ACT requires at least one visual feature."
                raise ValueError(msg)
        if self.output_features and (
            len(self.output_features) != 1 or self.output_features[0].ftype is not FeatureType.ACTION
        ):
            msg = "ACT requires exactly one action feature."
            raise ValueError(msg)


_IMAGE_DIMENSIONS = 2


def _validate_features(features: list[Feature]) -> None:
    """Validate an ordered feature list before model construction.

    Raises:
        ValueError: If names or feature shapes are invalid.
    """
    names = [feature.name for feature in features]
    if any(not name for name in names) or len(names) != len(set(names)):
        msg = "Feature names must be non-empty and unique."
        raise ValueError(msg)
    if any(not feature.shape or any(size <= 0 for size in feature.shape) for feature in features):
        msg = "Features require concrete, positive shapes."
        raise ValueError(msg)
