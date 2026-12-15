# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Copyright 2025 HuggingFace Inc. team.
# SPDX-License-Identifier: Apache-2.0

"""SmolVLA Policy - Lightning wrapper for training and inference."""

from __future__ import annotations

import copy
import json
import logging
import re
from collections import deque
from collections.abc import Mapping
from dataclasses import fields, replace
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Literal

import torch
from huggingface_hub import hf_hub_download
from physicalai.inference.data import InferenceFeature, InferenceFeatureDtype, InferenceFeatureType
from physicalai.inference.manifest import ComponentSpec
from safetensors.torch import load_file

from physicalai.data import Feature, FeatureType
from physicalai.data.constants import NOISE, RTC_EXECUTION_HORIZON, RTC_INFERENCE_DELAY, RTC_MAX_GUIDANCE_WEIGHT
from physicalai.data.observation import ACTION, IMAGES, PREV_CHUNK_LEFT_OVER, STATE, TASK
from physicalai.export import ExportablePolicyMixin, ExportBackend
from physicalai.export.backends import (
    ExecuTorchExportParameters,
    ExportParameters,
    ONNXExportParameters,
    OpenVINOExportParameters,
    TorchExportParameters,
)
from physicalai.policies.base import Policy
from physicalai.policies.mixins import RTCPolicyMixin, SnapFlowPolicyMixin
from physicalai.policies.utils.features import (
    canonical_feature_name,
    closest_feature,
    feature_contract,
    feature_from_normalizer,
    features_from_stats,
    without_normalization,
)
from physicalai.train.optimizers import build_adamw_auto_precision
from physicalai.train.schedulers import cosine_decay_with_warmup_scheduler
from physicalai.train.utils import reformat_dataset_to_match_policy

from .config import SmolVLAConfig
from .model import SmolVLAModel, VLAFlowMatching
from .pretrained_utils import extract_dataset_stats, fix_state_dict_keys, validate_hub_filename

if TYPE_CHECKING:
    from physicalai.data import Observation

    from .preprocessor import SmolVLAPostprocessor, SmolVLAPreprocessor

logger = logging.getLogger(__name__)

SMOLVLA_BASE_REPO = "lerobot/smolvla_base"
SMOLVLA_BASE_REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
_POLICY_CONFIG_VERSION = 1

# Config fields a caller may override on a restored checkpoint: they change inference, not the architecture.
_RUNTIME_FIELDS = (
    "n_action_steps",
    "num_steps",
    "use_cache",
    "use_random_input_noise",
    "snapflow_enabled",
    "snapflow_alpha",
    "snapflow_lambda",
    "snapflow_num_inference_steps",
)
_RECIPE_HPARAMS = (
    "freeze_vision_encoder",
    "train_expert_only",
    "train_state_proj",
    "optimizer_lr",
    "optimizer_betas",
    "optimizer_eps",
    "optimizer_weight_decay",
    "optimizer_grad_clip_norm",
    "scheduler_warmup_steps",
    "scheduler_decay_steps",
    "scheduler_decay_lr",
)
_FEATURE_FIELDS = frozenset({"input_features", "output_features"})


class SmolVLA(SnapFlowPolicyMixin, RTCPolicyMixin, ExportablePolicyMixin, Policy):
    """SmolVLA Policy - Hugging Face's flow matching VLA model.

    Lightning wrapper for training and inference with SmolVLA model.

    Ordered features and architecture live in ``SmolVLAConfig``. All construction routes
    materialize the model and its processors through ``configure_model()``. Optimizer,
    scheduler, fine-tuning and compilation settings belong to the policy.

    Features read from a pretrained artifact only describe the data it was trained on:
    dataset or explicit features replace them without rebuilding the model, because the
    architecture depends only on ``max_state_dim``/``max_action_dim``. Features restored
    from a checkpoint are binding.

    Args:
        pretrained_name_or_path: HuggingFace repo ID or local path for pretrained weights and config.
            Default: "lerobot/smolvla_base". Pass ``None`` to train from random initialization.
        pretrained_revision: Concrete Hugging Face commit SHA of a remote pretrained artifact.
            Required for remote repos other than ``lerobot/smolvla_base``, which is pinned.
        input_features: Ordered state and camera features for eager construction. Otherwise
            resolved from the pretrained artifact or the dataset.
        output_features: Ordered action features for eager construction. Otherwise resolved
            from the pretrained artifact or the dataset.
        dtype : Precision used for model weights. Can be either "bfloat16" or "float32". Default: "bfloat16".
        n_obs_steps: Number of observation steps to use. Default: 1.
        chunk_size: Size of action chunks for prediction. Default: 50.
        n_action_steps: Number of action steps to execute. Default: 50.
        max_state_dim: Maximum state dimension (shorter vectors are padded). Default: 32.
        max_action_dim: Maximum action dimension (shorter vectors are padded). Default: 32.
        adapt_to_pi_aloha: Optional override for converting joint and gripper values to Pi Aloha runtime space.
            When omitted, retain the pretrained config value (or False for random initialization).
        resize_imgs_with_padding: Target image resolution (height, width). Default: (512, 512).
        tokenizer_max_length: Maximum length for tokenizer. Default: 48.
        vlm_model_name: VLM backbone model name. Default: "HuggingFaceTB/SmolVLM2-500M-Video-Instruct".
        load_vlm_weights: Whether to load pretrained VLM weights. Default: False.
        add_image_special_tokens: Whether to use special image tokens around image features. Default: False.
        attention_mode: Attention mode for the model. Default: "cross_attn".
        prefix_length: Prefix length for attention. Default: -1.
        pad_language_to: Padding strategy for language tokens. Default: "longest".
        num_expert_layers: Number of expert layers (-1 matches VLM layers). Default: -1.
        num_vlm_layers: Number of layers used in the VLM. Default: 16.
        self_attn_every_n_layers: Interleave self-attention layers frequency. Default: 2.
        expert_width_multiplier: Action expert hidden size ratio to VLM. Default: 0.75.
        min_period: Minimum period for sine-cosine positional encoding. Default: 4e-3.
        max_period: Maximum period for sine-cosine positional encoding. Default: 4.0.
        use_random_input_noise: Whether to use random noise as the initial input for the denoising
            process during inference. If False, zeros are used instead, also for the training noise,
            which breaks training. Default: True.
        num_steps: Number of decoding steps. Default: 10.
        use_cache: Whether to use attention cache. Default: True.
        freeze_vision_encoder: Whether to freeze vision encoder during training. Default: True.
        train_expert_only: Whether to train only the expert layers. Default: True.
        train_state_proj: Whether to train state projection layers. Default: True.
        optimizer_lr: Learning rate for optimizer. Default: 1e-4.
        optimizer_betas: Beta parameters for AdamW optimizer. Default: (0.9, 0.95).
        optimizer_eps: Epsilon for optimizer numerical stability. Default: 1e-8.
        optimizer_weight_decay: Weight decay for optimizer. Default: 1e-10.
        optimizer_grad_clip_norm: Gradient clipping norm value. Default: 10.
        scheduler_warmup_steps: Number of warmup steps for scheduler. Default: 1_000.
        scheduler_decay_steps: Explicit cosine decay horizon in steps. When ``None``, the horizon
            follows the trainer's total step budget. Default: None.
        scheduler_decay_lr: Learning rate decay factor. Default: 2.5e-6.

    Example:
        Training:

        >>> policy = SmolVLA(learning_rate=2.5e-5)
        >>> trainer = physicalai.Trainer(max_epochs=100)
        >>> trainer.fit(policy, datamodule)

        Inference:

        >>> policy = SmolVLA.load_from_checkpoint("checkpoint.ckpt")
        >>> action = policy.select_action(obs)
    """

    skip_pretrained_on_checkpoint_load = True
    policy_config_class = SmolVLAConfig

    model: Any
    _preprocessor: Any
    input_features: list[Feature] | None
    output_features: list[Feature] | None
    model_dtype: Literal["bfloat16", "float32"]
    n_obs_steps: int
    chunk_size: int
    n_action_steps: int
    max_state_dim: int
    max_action_dim: int
    resize_imgs_with_padding: tuple[int, int]
    image_key_reorder_map: dict[str, int]
    num_cameras: int
    adapt_to_pi_aloha: bool
    tokenizer_max_length: int
    num_steps: int
    use_cache: bool
    vlm_model_name: str
    add_image_special_tokens: bool
    attention_mode: str
    prefix_length: int
    pad_language_to: str
    num_expert_layers: int
    num_vlm_layers: int
    self_attn_every_n_layers: int
    expert_width_multiplier: float
    min_period: float
    max_period: float
    use_random_input_noise: bool
    snapflow_enabled: bool
    snapflow_alpha: float
    snapflow_lambda: float
    snapflow_num_inference_steps: int

    def __init__(  # noqa: PLR0913
        self,
        # Pretrained model id
        pretrained_name_or_path: str | Path | None = SMOLVLA_BASE_REPO,
        dtype: Literal["bfloat16", "float32"] = "bfloat16",
        # Input / output structure.
        n_obs_steps: int = 1,
        chunk_size: int = 50,
        n_action_steps: int = 50,
        # Shorter state and action vectors will be padded
        max_state_dim: int = 32,
        max_action_dim: int = 32,
        # Image preprocessing
        resize_imgs_with_padding: tuple[int, int] = (512, 512),
        image_key_reorder_map: dict[str, int] | None = None,
        num_cameras: int = 0,
        *,
        input_features: list[Feature] | None = None,
        output_features: list[Feature] | None = None,
        pretrained_revision: str | None = None,
        adapt_to_pi_aloha: bool | None = None,
        # Architecture
        tokenizer_max_length: int = 48,
        vlm_model_name: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",  # Select the VLM backbone.
        load_vlm_weights: bool = False,  # Set to True in case of training the expert from scratch.
        # True when init from pretrained SmolVLA weights
        add_image_special_tokens: bool = False,  # Whether to use special image tokens around image features.
        attention_mode: str = "cross_attn",
        prefix_length: int = -1,
        pad_language_to: str = "max_length",  # "longest"
        num_expert_layers: int = -1,  # Less or equal to 0 is the default where the action expert has the same
        # number of layers of VLM. Otherwise, the expert have less layers.
        num_vlm_layers: int = 16,  # Number of layers used in the VLM (first num_vlm_layers layers)
        self_attn_every_n_layers: int = 2,  # Interleave SA layers each self_attn_every_n_layers
        expert_width_multiplier: float = 0.75,  # The action expert hidden size (wrt to the VLM)
        min_period: float = 4e-3,  # sensitivity range for the timestep used in sine-cosine positional encoding
        max_period: float = 4.0,
        use_random_input_noise: bool = True,
        # Compilation
        compile_model: bool = False,
        snapflow_enabled: bool = False,
        snapflow_alpha: float = 0.5,
        snapflow_lambda: float = 1.0,
        snapflow_num_inference_steps: int = 1,
        # Decoding
        num_steps: int = 10,
        # Attention utils
        use_cache: bool = True,
        # Finetuning settings
        freeze_vision_encoder: bool = True,
        train_expert_only: bool = True,
        train_state_proj: bool = True,
        # Training presets
        optimizer_lr: float = 1e-4,
        optimizer_betas: tuple[float, float] = (0.9, 0.95),
        optimizer_eps: float = 1e-8,
        optimizer_weight_decay: float = 1e-10,
        optimizer_grad_clip_norm: float = 10,
        scheduler_warmup_steps: int = 1_000,
        scheduler_decay_steps: int | None = None,
        scheduler_decay_lr: float = 2.5e-6,
    ) -> None:
        """Initialize SmolVLA policy.

        Store policy settings and materialize the model once its feature contract is known.
        """
        super().__init__(n_action_steps=n_action_steps)
        self.pretrained_name_or_path = pretrained_name_or_path
        self.pretrained_revision = pretrained_revision
        self._adapt_to_pi_aloha_override = adapt_to_pi_aloha
        self._set_config_members(
            {
                "input_features": input_features,
                "output_features": output_features,
                "dtype": dtype,
                "n_obs_steps": n_obs_steps,
                "chunk_size": chunk_size,
                "n_action_steps": n_action_steps,
                "max_state_dim": max_state_dim,
                "max_action_dim": max_action_dim,
                "resize_imgs_with_padding": resize_imgs_with_padding,
                "image_key_reorder_map": image_key_reorder_map or {},
                "num_cameras": num_cameras,
                "adapt_to_pi_aloha": adapt_to_pi_aloha or False,
                "tokenizer_max_length": tokenizer_max_length,
                "num_steps": num_steps,
                "use_cache": use_cache,
                "vlm_model_name": vlm_model_name,
                "add_image_special_tokens": add_image_special_tokens,
                "attention_mode": attention_mode,
                "prefix_length": prefix_length,
                "pad_language_to": pad_language_to,
                "num_expert_layers": num_expert_layers,
                "num_vlm_layers": num_vlm_layers,
                "self_attn_every_n_layers": self_attn_every_n_layers,
                "expert_width_multiplier": expert_width_multiplier,
                "min_period": min_period,
                "max_period": max_period,
                "use_random_input_noise": use_random_input_noise,
                "snapflow_enabled": snapflow_enabled,
                "snapflow_alpha": snapflow_alpha,
                "snapflow_lambda": snapflow_lambda,
                "snapflow_num_inference_steps": snapflow_num_inference_steps,
            },
        )

        self.load_vlm_weights = load_vlm_weights
        self.compile_model = compile_model
        self.freeze_vision_encoder = freeze_vision_encoder
        self.train_expert_only = train_expert_only
        self.train_state_proj = train_state_proj
        self.optimizer_lr = optimizer_lr
        self.optimizer_betas = tuple(optimizer_betas)
        self.optimizer_eps = optimizer_eps
        self.optimizer_weight_decay = optimizer_weight_decay
        self.optimizer_grad_clip_norm = optimizer_grad_clip_norm
        self.scheduler_warmup_steps = scheduler_warmup_steps
        self.scheduler_decay_steps = scheduler_decay_steps
        self.scheduler_decay_lr = scheduler_decay_lr
        self._config: SmolVLAConfig | None = None
        self._weights_file: Path | None = None
        self._materialized_config: SmolVLAConfig | None = None
        # True while features come from a pretrained artifact rather than the dataset or the caller.
        self._provisional_features = False

<<<<<<< HEAD
        overrides: dict[str, Any] = {
            "dtype": dtype,
            "tokenizer_max_length": tokenizer_max_length,
            "pad_language_to": pad_language_to,
            "use_random_input_noise": use_random_input_noise,
            "image_key_reorder_map": dict(image_key_reorder_map or {}),
            "num_cameras": num_cameras,
            "snapflow_enabled": snapflow_enabled,
            "snapflow_alpha": snapflow_alpha,
            "snapflow_lambda": snapflow_lambda,
            "snapflow_num_inference_steps": snapflow_num_inference_steps,
            "num_steps": num_steps,
            "use_cache": use_cache,
        }
        if pretrained_name_or_path is not None:
            self.config, self._weights_file = self._from_hf(
                pretrained_name_or_path,
                revision=pretrained_revision,
                overrides=overrides,
            )
            self._provisional_features = bool(self.config.input_features)
        else:
            self.config = SmolVLAConfig(
                **overrides,
                n_obs_steps=n_obs_steps,
                chunk_size=chunk_size,
                n_action_steps=n_action_steps,
                max_state_dim=max_state_dim,
                max_action_dim=max_action_dim,
                resize_imgs_with_padding=(*resize_imgs_with_padding,),
                vlm_model_name=vlm_model_name,
                add_image_special_tokens=add_image_special_tokens,
                attention_mode=attention_mode,
                prefix_length=prefix_length,
                num_expert_layers=num_expert_layers,
                num_vlm_layers=num_vlm_layers,
                self_attn_every_n_layers=self_attn_every_n_layers,
                expert_width_multiplier=expert_width_multiplier,
                min_period=min_period,
                max_period=max_period,
            )
        if input_features is not None or output_features is not None:
            self.config = replace(
                self.config,
                input_features=list(self.config.input_features if input_features is None else input_features),
                output_features=list(self.config.output_features if output_features is None else output_features),
            )
            self._provisional_features = False

=======
>>>>>>> vs/ref/new_policy_design_svla
        self.save_hyperparameters(*_RECIPE_HPARAMS, *_RUNTIME_FIELDS)

        self.model: SmolVLAModel | None = None
        self._preprocessor: SmolVLAPreprocessor | None = None
        self._postprocessor: SmolVLAPostprocessor | None = None
        self._set_hparam_keys()
        self.configure_model()

    def _set_hparam_keys(self) -> None:
        """Sync runtime checkpoint hparams from the resolved config and the fine-tuning recipe."""
        for key in _RUNTIME_FIELDS:
            self.hparams[key] = getattr(self, key)
        self.hparams["train_expert_only"] = self.train_expert_only

    def _set_config_members(self, values: Mapping[str, Any]) -> None:
        """Copy config field values onto their policy-owned members."""
        for field_name, field_value in values.items():
            value = field_value
            if field_name in _FEATURE_FIELDS and value is not None:
                value = list(value)
            elif field_name == "resize_imgs_with_padding" and value is not None:
                value = tuple(value)
            elif field_name == "image_key_reorder_map" and value is not None:
                value = dict(value)
            member_name = "model_dtype" if field_name == "dtype" else field_name
            setattr(self, member_name, value)

    @property
    def config(self) -> SmolVLAConfig:
        """The resolved feature and architecture contract.

        Raises:
            RuntimeError: If policy features have not been resolved.
        """
        if self._config is None:
            msg = "SmolVLA config is not initialized."
            raise RuntimeError(msg)
        return self._config

    @classmethod
    def from_config(cls, config: SmolVLAConfig, **recipe: Any) -> SmolVLA:  # noqa: ANN401
        """Construct from an ordered feature and architecture contract.

        Args:
            config: Config with resolved input and output features.
            **recipe: Policy-owned settings such as ``optimizer_lr``, ``train_expert_only`` or ``compile_model``.

        Returns:
            An initialized policy using the supplied config and recipe settings.

        Raises:
            ValueError: If either feature list is unresolved.
            TypeError: If ``recipe`` contains a config-owned or unknown setting.
        """
        if not config.input_features or not config.output_features:
            msg = "from_config requires resolved input and output features."
            raise ValueError(msg)
        unknown = set(recipe) - {*_RECIPE_HPARAMS, "compile_model", "load_vlm_weights"}
        if unknown:
            msg = f"from_config only accepts policy recipe settings, got {sorted(unknown)}."
            raise TypeError(msg)
        policy = cls(pretrained_name_or_path=None, **recipe)
        policy._config = copy.deepcopy(config)
        policy._sync_config_settings(policy._config)
        policy._set_hparam_keys()
        policy.configure_model()
        return policy

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str | Path | IO[bytes],
        *args: Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> SmolVLA:
        """Restore config and tensors from the checkpoint alone.

        Returns:
            The policy reconstructed from the checkpoint's saved config and tensors.
        """
        kwargs.update(input_features=None, output_features=None)
        return super().load_from_checkpoint(checkpoint_path, *args, **kwargs)

    def _resolve_config(self) -> SmolVLAConfig:
        """Resolve config from saved config, pretrained artifacts, or policy members.

        Returns:
            The resolved model and feature configuration.
        """
        if self._config is not None:
            return replace(
                self._config,
                input_features=list(
                    self._config.input_features if self.input_features is None else self.input_features,
                ),
                output_features=list(
                    self._config.output_features if self.output_features is None else self.output_features,
                ),
            )

        if self.pretrained_name_or_path is not None:
            overrides: dict[str, Any] = {
                "dtype": self.model_dtype,
                "tokenizer_max_length": self.tokenizer_max_length,
                "pad_language_to": self.pad_language_to,
                "use_random_input_noise": self.use_random_input_noise,
                "image_key_reorder_map": dict(self.image_key_reorder_map),
                "num_cameras": self.num_cameras,
                "n_action_steps": self.n_action_steps,
                "snapflow_enabled": self.snapflow_enabled,
                "snapflow_alpha": self.snapflow_alpha,
                "snapflow_lambda": self.snapflow_lambda,
                "snapflow_num_inference_steps": self.snapflow_num_inference_steps,
                "num_steps": self.num_steps,
                "use_cache": self.use_cache,
            }
            if self._adapt_to_pi_aloha_override is not None:
                overrides["adapt_to_pi_aloha"] = self._adapt_to_pi_aloha_override
            config, self._weights_file = self._from_hf(
                self.pretrained_name_or_path,
                revision=self.pretrained_revision,
                overrides=overrides,
            )
            self._provisional_features = bool(config.input_features)
            if self.input_features is not None or self.output_features is not None:
                config = replace(
                    config,
                    input_features=list(
                        config.input_features if self.input_features is None else self.input_features,
                    ),
                    output_features=list(
                        config.output_features if self.output_features is None else self.output_features,
                    ),
                )
                self._provisional_features = False
            return config

        return SmolVLAConfig(
            input_features=list(self.input_features or []),
            output_features=list(self.output_features or []),
            dtype=self.model_dtype,
            n_obs_steps=self.n_obs_steps,
            chunk_size=self.chunk_size,
            n_action_steps=self.n_action_steps,
            max_state_dim=self.max_state_dim,
            max_action_dim=self.max_action_dim,
            resize_imgs_with_padding=self.resize_imgs_with_padding,
            image_key_reorder_map=dict(self.image_key_reorder_map),
            num_cameras=self.num_cameras,
            adapt_to_pi_aloha=self.adapt_to_pi_aloha,
            tokenizer_max_length=self.tokenizer_max_length,
            num_steps=self.num_steps,
            use_cache=self.use_cache,
            vlm_model_name=self.vlm_model_name,
            add_image_special_tokens=self.add_image_special_tokens,
            attention_mode=self.attention_mode,
            prefix_length=self.prefix_length,
            pad_language_to=self.pad_language_to,
            num_expert_layers=self.num_expert_layers,
            num_vlm_layers=self.num_vlm_layers,
            self_attn_every_n_layers=self.self_attn_every_n_layers,
            expert_width_multiplier=self.expert_width_multiplier,
            min_period=self.min_period,
            max_period=self.max_period,
            use_random_input_noise=self.use_random_input_noise,
            snapflow_enabled=self.snapflow_enabled,
            snapflow_alpha=self.snapflow_alpha,
            snapflow_lambda=self.snapflow_lambda,
            snapflow_num_inference_steps=self.snapflow_num_inference_steps,
        )

    def _sync_config_settings(self, config: SmolVLAConfig) -> None:
        """Copy resolved config values onto policy members used by construction and training."""
        self._set_config_members({field.name: getattr(config, field.name) for field in fields(SmolVLAConfig)})
        self._n_action_steps = config.n_action_steps
        self._action_queue: deque[torch.Tensor] = deque(maxlen=config.n_action_steps)

    def configure_model(self) -> None:
        """Materialize the model and processors once from the resolved config.

        Raises:
            ValueError: If the config no longer matches an initialized model.
        """
        if self.model is not None:
            if self._materialized_config is None or self.config != self._materialized_config:
                msg = "Resolved SmolVLA config does not match the initialized model."
                raise ValueError(msg)
            return
        if self.pretrained_name_or_path is None and (not self.input_features or not self.output_features):
            return
        config = self._resolve_config()
        self._config = config
        self._sync_config_settings(config)
        self._set_hparam_keys()
        if not config.input_features or not config.output_features:
            return
        weights_file = self._weights_file

        self.model = SmolVLAModel(
            action_dim=_action_dim(config),
            dtype=config.dtype,
            chunk_size=config.chunk_size,
            max_state_dim=config.max_state_dim,
            max_action_dim=config.max_action_dim,
            adapt_to_pi_aloha=config.adapt_to_pi_aloha,
            num_steps=config.num_steps,
            use_cache=config.use_cache,
            freeze_vision_encoder=self.freeze_vision_encoder,
            train_expert_only=self.train_expert_only,
            train_state_proj=self.train_state_proj,
            vlm_model_name=config.vlm_model_name,
            # Pretrained SmolVLA weights already contain the VLM.
            load_vlm_weights=self.load_vlm_weights and weights_file is None,
            add_image_special_tokens=config.add_image_special_tokens,
            attention_mode=config.attention_mode,
            prefix_length=config.prefix_length,
            num_expert_layers=config.num_expert_layers,
            num_vlm_layers=config.num_vlm_layers,
            self_attn_every_n_layers=config.self_attn_every_n_layers,
            expert_width_multiplier=config.expert_width_multiplier,
            min_period=config.min_period,
            max_period=config.max_period,
            use_random_input_noise=config.use_random_input_noise,
            tokenizer_max_length=config.tokenizer_max_length,
            compile_model=self.compile_model,
            snapflow_enabled=config.snapflow_enabled,
            snapflow_alpha=config.snapflow_alpha,
            snapflow_lambda=config.snapflow_lambda,
            snapflow_num_inference_steps=config.snapflow_num_inference_steps,
        )
        if weights_file is not None:
            self._load_pretrained_weights(weights_file)
        self._build_processors()
        self.model.train(self.training)
        self._materialized_config = copy.deepcopy(config)
        self._weights_file = None
        # Apply any RTC state requested before the model was built.
        self._sync_rtc_to_model()

    def _load_pretrained_weights(self, weights_file: Path) -> None:
        """Load a LeRobot SmolVLA ``model.safetensors`` into the materialized model."""
        model = self.model
        if model is None:
            return
        fixed_sd = fix_state_dict_keys(load_file(str(weights_file)))
        missing, unexpected = model.load_state_dict(fixed_sd, strict=False, assign=False)
        if missing:
            logger.warning("Missing keys when loading pretrained weights: %d keys", len(missing))
            for key in missing[:10]:
                logger.warning("  - %s", key)
        if unexpected:
            logger.warning("Unexpected keys when loading pretrained weights: %d keys", len(unexpected))
            for key in unexpected[:10]:
                logger.warning("  - %s", key)
        model._model.to_bfloat16_for_selected_params(self.config.dtype)  # noqa: SLF001
        model._model.set_requires_grad()  # noqa: SLF001
        model._model.vlm_with_expert.set_requires_grad()  # noqa: SLF001

    def _build_processors(self) -> None:
        """Rebuild pre- and postprocessors from the config features and their normalization."""
        from .preprocessor import make_smolvla_preprocessors  # noqa: PLC0415

        self._preprocessor, self._postprocessor = make_smolvla_preprocessors(
            max_state_dim=self.config.max_state_dim,
            max_action_dim=self.config.max_action_dim,
            features=[*self.config.input_features, *self.config.output_features],
            image_resolution=self.config.resize_imgs_with_padding,
            image_key_reorder_map=self.config.image_key_reorder_map,
            num_cameras=self.config.num_cameras,
            max_token_len=self.config.tokenizer_max_length,
            token_pad_type=self.config.pad_language_to,
            tokenizer_name=self.config.vlm_model_name,
        )
        self._preprocessor.to(device=self.device).train(self.training)
        self._postprocessor.to(device=self.device).train(self.training)

    def _bind_features(self, input_features: list[Feature], output_features: list[Feature]) -> None:
        """Adopt features (and their normalization) without rebuilding an existing model."""
        self.input_features = list(input_features)
        self.output_features = list(output_features)
        self._provisional_features = False
        if self.model is None:
            self.configure_model()
            return
        self._config = replace(self.config, input_features=self.input_features, output_features=self.output_features)
        self._sync_config_settings(self._config)
        self.model.action_dim = _action_dim(self.config)
        self._build_processors()
        self._materialized_config = copy.deepcopy(self.config)

    def _update_snapflow_config(self, **changes: Any) -> None:  # noqa: ANN401
        """Replace the frozen config so the materialized contract stays in sync.

        Raises:
            RuntimeError: If the policy config is unresolved.
        """
        if self._config is None:
            msg = "Cannot update SnapFlow settings before SmolVLA config is resolved."
            raise RuntimeError(msg)
        self._config = replace(self._config, **changes)
        self._sync_config_settings(self._config)
        if self.model is not None:
            self._materialized_config = copy.deepcopy(self._config)

    @staticmethod
    def _from_hf(
        pretrained_name_or_path: str | Path,
        *,
        revision: str | None,
        overrides: dict[str, Any],
    ) -> tuple[SmolVLAConfig, Path]:
        """Resolve a LeRobot SmolVLA artifact (local dir or HF Hub repo) without constructing a model.

        Architecture comes from the artifact's ``config.json``; ``overrides`` carry the caller's
        runtime and preprocessing choices. The artifact's features are provisional.

        Returns:
            Tuple of (config, weights_file).

        Raises:
            ValueError: If a remote revision is not a concrete commit SHA.
        """
        path = Path(pretrained_name_or_path)
        if path.is_dir():
            config_file = path / "config.json"
            weights_file = path / "model.safetensors"
            preprocessor_file: Path | None = path / "policy_preprocessor.json"
            preprocessor_dir: Path | None = path
        else:
            repo_id = str(pretrained_name_or_path)
            if revision is None and repo_id == SMOLVLA_BASE_REPO:
                revision = SMOLVLA_BASE_REVISION
            if revision is None or re.fullmatch(r"[0-9a-fA-F]{40}", revision) is None:
                msg = "Remote SmolVLA artifacts require pretrained_revision to be a concrete commit SHA."
                raise ValueError(msg)
            config_file = Path(hf_hub_download(repo_id, "config.json", revision=revision))
            weights_file = Path(hf_hub_download(repo_id, "model.safetensors", revision=revision))
            try:
                preprocessor_file = Path(hf_hub_download(repo_id, "policy_preprocessor.json", revision=revision))
                preprocessor_dir = preprocessor_file.parent
                with preprocessor_file.open(encoding="utf-8") as f:
                    preproc_data = json.load(f)
                for step in preproc_data.get("steps", []):
                    if state_file := step.get("state_file"):
                        hf_hub_download(repo_id, validate_hub_filename(state_file), revision=revision)
            except Exception:  # noqa: BLE001
                preprocessor_file = None
                preprocessor_dir = None

        with config_file.open(encoding="utf-8") as f:
            hf_config = json.load(f)

        stats = extract_dataset_stats(hf_config, preprocessor_file, preprocessor_dir)
        features = features_from_stats(stats)
        config_data = {key: value for key, value in hf_config.items() if key not in _FEATURE_FIELDS}
        config_data.update(overrides)
        # strict=False: ignore LeRobot config.json keys that are not part of SmolVLAConfig.
        config = SmolVLAConfig.from_dict(config_data, strict=False)
        config = replace(
            config,
            input_features=[f for f in features if f.ftype in {FeatureType.STATE, FeatureType.VISUAL}],
            output_features=[f for f in features if f.ftype is FeatureType.ACTION],
        )
        return config, weights_file

    def setup(self, stage: str) -> None:
        """Resolve features from the training dataset and materialize the model if needed.

        Pretrained (provisional) features are replaced by the dataset's. Binding features must
        match the dataset; when fitting, the dataset's normalization statistics are adopted.

        Args:
            stage: Lightning stage. Only ``fit`` and ``validate`` read the datamodule.

        Raises:
            TypeError: If train dataset is not a physicalai Dataset.
            ValueError: If the dataset feature contract differs from binding config features.
        """
        if stage not in {"fit", "validate"}:
            return

        from physicalai.data.dataset import Dataset  # noqa: PLC0415

        datamodule = self.trainer.datamodule  # type: ignore[attr-defined]
        train_dataset = datamodule.train_dataset

        if not isinstance(train_dataset, Dataset):
            msg = f"Expected physicalai Dataset, got {type(train_dataset)}"
            raise TypeError(msg)

        input_features = [
            feature
            for feature in train_dataset.observation_features.values()
            if feature.ftype in {FeatureType.STATE, FeatureType.VISUAL}
        ]
        output_features = list(train_dataset.action_features.values())
        configured_inputs = self.input_features or []
        configured_outputs = self.output_features or []
        binding = bool(configured_inputs or configured_outputs) and not self._provisional_features
        if binding:
            for configured, observed in (
                (configured_inputs, input_features),
                (configured_outputs, output_features),
            ):
                if configured and feature_contract(configured) != feature_contract(observed):
                    msg = "Configured SmolVLA features do not match the training dataset features."
                    raise ValueError(msg)
        if not binding or stage == "fit" or not configured_inputs or not configured_outputs:
            self._bind_features(input_features, output_features)

        reformat_dataset_to_match_policy(self, datamodule)

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Persist a complete, versioned config next to the tensors.

        Raises:
            RuntimeError: If the policy is not initialized.
        """
        if self.model is None:
            msg = "Cannot save SmolVLA before its feature contract is resolved."
            raise RuntimeError(msg)
        self.configure_model()
        checkpoint["policy_config_version"] = _POLICY_CONFIG_VERSION
        checkpoint["policy_config"] = self.config.to_dict()
        super().on_save_checkpoint(checkpoint)

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Restore the checkpoint's config, materialize the model, and migrate legacy checkpoints.

        Architecture and features come from the checkpoint; runtime fields (``num_steps``,
        ``snapflow_*``, ...) follow the constructor, which Lightning resolves from caller
        overrides and saved hparams. Older checkpoints without target-time MLP parameters
        get them from the current initialization so strict loading still works.

        Raises:
            ValueError: If the checkpoint metadata is invalid or does not match an initialized model.
            TypeError: If the checkpoint config is not a mapping.
        """
        if "policy_config" in checkpoint:
            if checkpoint.get("policy_config_version") != _POLICY_CONFIG_VERSION:
                msg = "Unsupported SmolVLA policy_config_version."
                raise ValueError(msg)
            if not isinstance(checkpoint["policy_config"], Mapping):
                msg = "SmolVLA checkpoint policy_config must be a mapping."
                raise TypeError(msg)
            saved = SmolVLAConfig.from_dict(checkpoint["policy_config"])
        else:
            saved = _legacy_checkpoint_config(checkpoint)
        if not saved.input_features or not saved.output_features:
            msg = "SmolVLA checkpoint must contain resolved input and output features."
            raise ValueError(msg)
        config = replace(saved, **{key: getattr(self, key) for key in _RUNTIME_FIELDS})

        if self.model is not None:
            current = self.config
            if self._provisional_features:
                current = replace(current, input_features=config.input_features, output_features=config.output_features)
            if _model_contract(current) != _model_contract(config):
                msg = "Checkpoint config does not match the initialized SmolVLA policy."
                raise ValueError(msg)
            self._bind_features(config.input_features, config.output_features)
        self._config = config
        self._sync_config_settings(config)
        self._provisional_features = False
        self._weights_file = None
        if self.model is not None:
            self._materialized_config = copy.deepcopy(config)
        self.configure_model()

        state_dict = checkpoint.get("state_dict")
        if isinstance(state_dict, dict):
            _migrate_legacy_normalizer_keys(state_dict, config, checkpoint)
        if isinstance(state_dict, Mapping) and self._preprocessor is not None:
            self._config = _config_with_checkpoint_normalization(config, self._preprocessor, state_dict)
            self._sync_config_settings(self._config)
            self._materialized_config = copy.deepcopy(self._config)
        self._set_hparam_keys()

        super().on_load_checkpoint(checkpoint)

        if isinstance(state_dict, dict):
            self._fill_missing_target_time_params(state_dict)

    def _fill_missing_target_time_params(self, state_dict: dict[str, Any]) -> None:
        """Populate target-time MLP tensors absent from checkpoints saved before they existed."""
        if self.model is None:
            return

        defaults = {
            "model._model.target_time_mlp_in.weight": self.model._model.target_time_mlp_in.weight,  # noqa: SLF001
            "model._model.target_time_mlp_in.bias": self.model._model.target_time_mlp_in.bias,  # noqa: SLF001
            "model._model.target_time_mlp_out.weight": self.model._model.target_time_mlp_out.weight,  # noqa: SLF001
            "model._model.target_time_mlp_out.bias": self.model._model.target_time_mlp_out.bias,  # noqa: SLF001
        }

        inserted: list[str] = []
        for key, value in defaults.items():
            if key in state_dict:
                continue
            state_dict[key] = value.detach().clone()
            inserted.append(key)

        if inserted:
            logger.warning(
                "Loaded legacy SmolVLA checkpoint missing %d target-time parameter(s): %s",
                len(inserted),
                ", ".join(inserted),
            )

    def forward(self, batch: Observation) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Forward pass through the model.

        Processes the input batch and either trains the model or predicts actions
        depending on the current mode.

        Args:
            batch: An Observation object containing the input data for the model.

        Returns:
            If training: Returns the model output, either a tensor or a tuple
                containing a tensor and a dictionary of loss metrics.
            If not training: Returns the predicted action chunk as a tensor.

        Raises:
            ValueError: If the model is not initialized during training mode.
        """
        if self.training:
            if self.model is None or self._preprocessor is None:
                msg = "Model is not initialized"
                raise ValueError(msg)

            processed_batch = self._preprocessor(batch.to_dict())
            return self.model(processed_batch)
        return self.predict_action_chunk(batch)

    @torch.no_grad()
    def predict_action_chunk(self, batch: Observation) -> torch.Tensor:
        """Predict a chunk of actions from the given observation batch.

        Args:
            batch: An Observation object containing the input data for action prediction.

        Returns:
            torch.Tensor: The predicted action chunk after post-processing.

        Raises:
            ValueError: If the model has not been initialized, or if RTC is enabled
                and the batch carries out-of-range RTC control values.
        """
        if self.model is None or self._preprocessor is None or self._postprocessor is None:
            msg = "Model is not initialized"
            raise ValueError(msg)

        processed_batch = self._preprocessor(batch.to(self.device).to_dict())
        self._validate_rtc_inputs(processed_batch)
        chunk = self.model.predict_action_chunk(processed_batch)
        return self._postprocessor({ACTION: chunk})[ACTION]

    def training_step(self, batch: Observation, batch_idx: int) -> torch.Tensor:
        """Lightning training step.

        Args:
            batch: Input batch.
            batch_idx: Batch index (unused, required by Lightning API).

        Returns:
            Loss tensor for backpropagation.
        """
        del batch_idx
        loss, loss_dict = self(batch)

        # Log metrics
        self.log("train/loss", loss_dict["loss"], prog_bar=True)

        return loss

    def compute_val_loss(self, batch: Observation) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Compute validation loss on a batch.

        Delegates to the model's ``compute_val_loss`` without toggling
        train mode.

        Args:
            batch: Observation batch (must contain ground-truth actions).

        Returns:
            Tuple of (loss tensor, loss dict), with the denormalized prediction under ``"action_pred"``.

        Raises:
            ValueError: If the model is not initialized.
        """
        if self.model is None or self._preprocessor is None or self._postprocessor is None:
            msg = "Model is not initialized"
            raise ValueError(msg)
        loss, loss_dict = self.model.compute_val_loss(self._preprocessor(batch.to_dict()))
        loss_dict["action_pred"] = self._postprocessor({ACTION: loss_dict["action_pred"]})[ACTION]
        return loss, loss_dict

    def configure_optimizers(self) -> dict[str, Any]:
        """Configure optimizer and scheduler.

        The cosine decay horizon defaults to the total training step budget
        (``self.trainer.estimated_stepping_batches``, derived from ``max_steps``
        or ``max_epochs``), so the LR reaches ``scheduler_decay_lr`` exactly at
        the end of training. Set ``scheduler_decay_steps`` to override it.

        Returns:
            Optimizer configuration dict.
        """
        # Get trainable parameters
        params = [p for p in self.parameters() if p.requires_grad]

        # Create optimizer (use policy recipe values)
        optimizer = build_adamw_auto_precision(
            params,
            lr=self.optimizer_lr,
            weight_decay=self.optimizer_weight_decay,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
        )

        num_decay_steps = self.scheduler_decay_steps
        if num_decay_steps is None:
            num_decay_steps = int(self.trainer.estimated_stepping_batches)

        scheduler = cosine_decay_with_warmup_scheduler(
            optimizer,
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=num_decay_steps,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }

    @property
    def inner_model(self) -> VLAFlowMatching:
        """The unwrapped SmolVLA flow-matching module.

        Raises:
            RuntimeError: If accessed before ``setup()`` has initialized the model.
        """
        if self.model is None:
            msg = "inner_model accessed before the model was initialized (setup() has not run yet)."
            raise RuntimeError(msg)
        return self.model._model  # noqa: SLF001

    def freeze_vlm(self) -> None:
        """Freeze the VLM so only the action expert and target-time embedding train."""
        inner = self.inner_model
        self.train_expert_only = True
        inner.vlm_with_expert.train_expert_only = True
        inner.vlm_with_expert.set_requires_grad()
        self.model.train()

    def configure_gradient_clipping(
        self,
        optimizer: torch.optim.Optimizer,
        gradient_clip_val: float | None = None,
        gradient_clip_algorithm: str | None = None,
    ) -> None:
        """Configure gradient clipping from policy config.

        This overrides Lightning's default gradient clipping to use
        the policy's grad_clip_norm config value.

        Args:
            optimizer: The optimizer being used.
            gradient_clip_val: Ignored (uses config value instead).
            gradient_clip_algorithm: Ignored (always uses 'norm').
        """
        # Use Trainer's value if set, otherwise fall back to policy config
        clip_val = gradient_clip_val if gradient_clip_val is not None else self.optimizer_grad_clip_norm

        if clip_val and clip_val > 0:
            self.clip_gradients(
                optimizer,
                gradient_clip_val=clip_val,
                gradient_clip_algorithm=gradient_clip_algorithm or "norm",
            )

    @staticmethod
    def get_supported_export_backends() -> list[str | ExportBackend]:
        """Get a list of export backends supported by policy.

        This method returns a list of supported export backends as strings.

        Returns:
            list[str | ExportBackend]: A list of supported export backends.
        """
        return [ExportBackend.TORCH, ExportBackend.OPENVINO, ExportBackend.EXECUTORCH]

    @property
    def inputs_schema(self) -> list[InferenceFeature] | None:
        """Describe the policy's expected model inputs for export tracing.

        Returns:
            A list of feature descriptors matching the model's expected input format,
            covering the robot state, image observations, the language task, and any
            real-time chunking control tensors when :attr:`rtc_enabled` is ``True``.
            Returns ``None`` if the underlying model has not been initialized yet.
        """
        if self.model is None:
            return None

        schema: list[InferenceFeature] = []
        num_image_features = sum(feature.ftype is FeatureType.VISUAL for feature in self.config.input_features)

        for feature in self.config.input_features:
            if feature.ftype is FeatureType.STATE:
                schema.append(
                    InferenceFeature(
                        ftype=InferenceFeatureType.STATE,
                        shape=tuple(feature.shape or ()),
                        name=STATE,
                        dtype=InferenceFeatureDtype.FLOAT32,
                    ),
                )
            elif feature.ftype is FeatureType.VISUAL:
                name = IMAGES if num_image_features == 1 else f"{IMAGES}.{canonical_feature_name(feature)}"
                schema.append(
                    InferenceFeature(
                        ftype=InferenceFeatureType.VISUAL,
                        shape=tuple(feature.shape or ()),
                        name=name,
                        dtype=InferenceFeatureDtype.FLOAT32,
                    ),
                )

        schema.append(
            InferenceFeature(
                ftype=InferenceFeatureType.LANGUAGE,
                shape=(self.config.tokenizer_max_length,),
                name=TASK,
                dtype=InferenceFeatureDtype.STRING,
            ),
        )
        # The start noise is a graph input: OpenVINO's GPU plugin repeats in-graph random values.
        # Without random noise the graph keeps its zero start, like eager inference.
        if self.config.use_random_input_noise:
            schema.append(
                InferenceFeature(
                    ftype=InferenceFeatureType.COMMON,
                    shape=(self.config.chunk_size, self.config.max_action_dim),
                    name=NOISE,
                    dtype=InferenceFeatureDtype.FLOAT32,
                ),
            )

        if self.rtc_enabled:
            action_shape = tuple(self.config.output_features[0].shape or ())
            schema.extend(
                [
                    InferenceFeature(
                        ftype=InferenceFeatureType.COMMON,
                        shape=(self.config.chunk_size, *action_shape),
                        name=PREV_CHUNK_LEFT_OVER,
                        dtype=InferenceFeatureDtype.FLOAT32,
                    ),
                    InferenceFeature(
                        ftype=InferenceFeatureType.COMMON,
                        shape=(),
                        name=RTC_INFERENCE_DELAY,
                        dtype=InferenceFeatureDtype.INT64,
                    ),
                    InferenceFeature(
                        ftype=InferenceFeatureType.COMMON,
                        shape=(),
                        name=RTC_MAX_GUIDANCE_WEIGHT,
                        dtype=InferenceFeatureDtype.FLOAT32,
                    ),
                    InferenceFeature(
                        ftype=InferenceFeatureType.COMMON,
                        shape=(),
                        name=RTC_EXECUTION_HORIZON,
                        dtype=InferenceFeatureDtype.INT64,
                    ),
                ],
            )

        return schema

    @property
    def outputs_schema(self) -> list[InferenceFeature] | None:
        """Describe the policy's model output for export.

        Returns:
            A list with a single ``action`` feature of shape
            ``(chunk_size, *action_dim)``, where ``action_dim`` is the actual
            action dimension of the configured action feature. Returns ``None`` if the
            underlying model has not been initialized yet.
        """
        if self.model is None:
            return None

        action_shape = tuple(self.config.output_features[0].shape or ())

        return [
            InferenceFeature(
                ftype=InferenceFeatureType.ACTION,
                shape=(self.config.chunk_size, *action_shape),
                name=ACTION,
                dtype=InferenceFeatureDtype.FLOAT32,
            ),
        ]

    @property
    def extra_export_args(self) -> dict[str, ExportParameters]:
        """Additional export arguments for model conversion.

        Returns:
            dict[str, ExportParameters]: A dictionary mapping format names to their export parameters.

        Raises:
            ValueError: If the policy has no resolved features to export.
        """
        from .preprocessor import mean_std_for_feature  # noqa: PLC0415

        extra_args: dict[str, ExportParameters] = {}
        if self.model is None:
            msg = "SmolVLA export requires resolved features. Construct with features, load a checkpoint, or fit first."
            raise ValueError(msg)

        state_feature = next(f for f in self.config.input_features if f.ftype is FeatureType.STATE)
        action_feature = self.config.output_features[0]
        normalize_stats: dict[str, Any] = {STATE: mean_std_for_feature(state_feature)}
        noise_specs = (
            [ComponentSpec(type="noise", shape=[self.config.chunk_size, self.config.max_action_dim])]
            if self.config.use_random_input_noise
            else []
        )
        if self.rtc_enabled:
            normalize_stats[PREV_CHUNK_LEFT_OVER] = mean_std_for_feature(action_feature)

        base_preproc_specs = [
            ComponentSpec(
                type="smolvla_resize",
                image_resolution=self.config.resize_imgs_with_padding,
                image_key_reorder_map=self.config.image_key_reorder_map,
                num_cameras=self.config.num_cameras,
            ),
            ComponentSpec(type="new_line"),
            ComponentSpec(
                type="normalize",
                stats=normalize_stats,
                mode="mean_std",
            ),
            *noise_specs,
        ]
        postproc_specs = [
            ComponentSpec(
                type="denormalize",
                stats={ACTION: mean_std_for_feature(action_feature)},
                mode="mean_std",
            ),
        ]
        torch_postproc_specs = []
        if self.config.chunk_size != self.config.n_action_steps:
            chunk_trimmer = ComponentSpec(
                type="action_chunk_trimmer",
                n_action_steps=self.config.n_action_steps,
            )
            postproc_specs.append(chunk_trimmer)
            torch_postproc_specs.append(chunk_trimmer)

        output_names = [feature.name for feature in (self.outputs_schema or [])]
        extra_args["onnx"] = ONNXExportParameters(
            exporter_kwargs={
                "output_names": output_names,
            },
            preprocessors_specs=[
                *base_preproc_specs,
                ComponentSpec(
                    type="hf_tokenizer",
                    tokenizer_name=self.config.vlm_model_name,
                    revision="7b375e1b73b11138ff12fe22c8f2822d8fe03467",
                    max_token_len=self.config.tokenizer_max_length,
                ),
            ],
            postprocessors_specs=postproc_specs,
            export_tokenizer=False,
        )
        extra_args["openvino"] = OpenVINOExportParameters(
            # Tracing leaves aliases on these inputs; the runtime routes them by name.
            inputs=[NOISE, PREV_CHUNK_LEFT_OVER, RTC_INFERENCE_DELAY, RTC_MAX_GUIDANCE_WEIGHT, RTC_EXECUTION_HORIZON],
            outputs=output_names,
            compress_to_fp16=False,
            export_tokenizer=True,
            exporter_kwargs={},
            preprocessors_specs=[
                *base_preproc_specs,
                ComponentSpec(
                    type="ov_tokenizer",
                    artifact="tokenizer.xml",
                ),
            ],
            postprocessors_specs=postproc_specs,
        )
        extra_args["torch"] = TorchExportParameters(
            # Eager torch samples the noise itself; Observation has no noise field.
            preprocessors_specs=[ComponentSpec(type="to_float_tensor")],
            postprocessors_specs=torch_postproc_specs,
        )
        extra_args["executorch"] = ExecuTorchExportParameters(
            preprocessors_specs=[
                *base_preproc_specs,
                ComponentSpec(
                    type="hf_tokenizer",
                    tokenizer_name=self.config.vlm_model_name,
                    revision="7b375e1b73b11138ff12fe22c8f2822d8fe03467",
                    max_token_len=self.config.tokenizer_max_length,
                ),
            ],
            postprocessors_specs=postproc_specs,
            delegate="portable",
        )

        return extra_args


def _action_dim(config: SmolVLAConfig) -> int:
    """Return the unpadded action width of a resolved config."""
    return int(config.output_features[0].shape[-1])  # type: ignore[index]


def _migrate_legacy_normalizer_keys(
    state_dict: dict[str, Any],
    config: SmolVLAConfig,
    checkpoint: Mapping[str, Any],
) -> None:
    """Map legacy feature-name normalizer buffers to model batch keys.

    Raises:
        ValueError: If a legacy alias is ambiguous or both key versions exist.
    """
    aliases = _legacy_normalizer_aliases(config, checkpoint)
    for key in tuple(state_dict):
        current_key = _migrated_normalizer_key(key, aliases)
        if current_key is None:
            continue
        if current_key in state_dict:
            msg = f"Checkpoint contains both legacy and current normalizer keys for {current_key!r}."
            raise ValueError(msg)
        state_dict[current_key] = state_dict.pop(key)


def _legacy_normalizer_aliases(config: SmolVLAConfig, checkpoint: Mapping[str, Any]) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for feature in [*config.input_features, *config.output_features]:
        _register_normalizer_alias(aliases, feature.name, feature.ftype)
        _register_normalizer_alias(aliases, canonical_feature_name(feature), feature.ftype)
    _register_normalizer_alias(aliases, "observation.state", FeatureType.STATE)

    hparams = checkpoint.get("hyper_parameters")
    stats = hparams.get("dataset_stats") if isinstance(hparams, Mapping) else None
    if isinstance(stats, Mapping):
        for name, metadata in stats.items():
            if not isinstance(metadata, Mapping):
                continue
            try:
                feature_type = FeatureType(metadata.get("type"))
            except (TypeError, ValueError):
                continue
            _register_normalizer_alias(aliases, name, feature_type)
            _register_normalizer_alias(aliases, metadata.get("name"), feature_type)
    return aliases


def _register_normalizer_alias(
    aliases: dict[str, str],
    name: object,
    feature_type: FeatureType | None,
) -> None:
    if not isinstance(name, str):
        return
    if feature_type is FeatureType.STATE:
        batch_key = STATE
    elif feature_type is FeatureType.ACTION:
        batch_key = ACTION
    else:
        return
    component = name.replace(".", "_")
    if component == batch_key:
        return
    existing = aliases.get(component)
    if existing is not None and existing != batch_key:
        msg = f"Legacy normalizer key {component!r} maps to both {existing!r} and {batch_key!r}."
        raise ValueError(msg)
    aliases[component] = batch_key


def _migrated_normalizer_key(key: str, aliases: Mapping[str, str]) -> str | None:
    prefixes = (
        "_preprocessor._state_action_normalizer.buffer_",
        "_postprocessor._action_denormalizer.buffer_",
    )
    for prefix in prefixes:
        if not key.startswith(prefix):
            continue
        component, separator, statistic = key[len(prefix) :].partition(".")
        current_component = aliases.get(component)
        if separator and current_component is not None:
            return f"{prefix}{current_component}.{statistic}"
        return None
    return None


def _model_contract(config: SmolVLAConfig) -> SmolVLAConfig:
    """Separate reconstruction identity from feature statistics.

    Returns:
        A config suitable for comparing initialized architecture contracts.
    """
    return replace(
        config,
        input_features=without_normalization(config.input_features),
        output_features=without_normalization(config.output_features),
    )


def _config_with_checkpoint_normalization(
    config: SmolVLAConfig,
    preprocessor: SmolVLAPreprocessor,
    state_dict: Mapping[str, torch.Tensor],
) -> SmolVLAConfig:
    """Replace saved feature statistics that disagree with the checkpoint's normalizer tensors.

    Returns:
        Config whose state/action normalization matches the checkpoint tensors.
    """
    prefix = "_preprocessor."
    normalizer_state = {
        key.removeprefix(prefix): value
        for key, value in state_dict.items()
        if key.startswith(f"{prefix}_state_action_normalizer.")
    }
    if not normalizer_state:
        return config
    preprocessor.load_state_dict(normalizer_state, strict=False)
    normalizer = preprocessor._state_action_normalizer  # noqa: SLF001

    def sync(feature: Feature) -> Feature:
        if feature.ftype not in {FeatureType.STATE, FeatureType.ACTION}:
            return feature
        key = STATE if feature.ftype is FeatureType.STATE else ACTION
        actual = feature_from_normalizer(feature, key, normalizer)
        return closest_feature(feature, actual)

    return replace(
        config,
        input_features=[sync(feature) for feature in config.input_features],
        output_features=[sync(feature) for feature in config.output_features],
    )


def _legacy_checkpoint_config(checkpoint: Mapping[str, Any]) -> SmolVLAConfig:
    """Convert a checkpoint saved before ``policy_config`` existed to the versioned contract.

    Returns:
        The complete config reconstructed from legacy ``config`` and ``dataset_stats`` hparams.

    Raises:
        TypeError: If feature reconstruction metadata is missing.
    """
    hparams = checkpoint.get("hyper_parameters")
    if not isinstance(hparams, Mapping):
        msg = "Legacy SmolVLA checkpoint is missing hyper_parameters."
        raise TypeError(msg)
    config_data = hparams.get("config")
    if not isinstance(config_data, Mapping):
        config_data = hparams
    config_data = {
        field.name: config_data[field.name]
        for field in fields(SmolVLAConfig)
        if field.name in config_data and field.name not in _FEATURE_FIELDS
    }
    stats = hparams.get("dataset_stats")
    if not isinstance(stats, Mapping) or not stats:
        msg = "Legacy SmolVLA checkpoint is missing dataset_stats required to reconstruct its features."
        raise TypeError(msg)
    features = features_from_stats(stats)
    return replace(
        SmolVLAConfig.from_dict(config_data),
        input_features=[f for f in features if f.ftype in {FeatureType.STATE, FeatureType.VISUAL}],
        output_features=[f for f in features if f.ftype is FeatureType.ACTION],
    )
