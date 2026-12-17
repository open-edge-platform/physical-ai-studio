# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team.

# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pi05 Policy - Lightning wrapper for training and inference."""

from __future__ import annotations

import copy
import json
import logging
import math
from collections import deque
from collections.abc import Mapping
from dataclasses import fields, replace
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Literal

import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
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
from physicalai.policies.mixins.peft import PeftPolicyMixin
from physicalai.policies.utils.features import (
    canonical_feature_name,
    closest_feature,
    feature_contract,
    feature_from_normalizer,
    features_from_stats,
    normalization_stats,
    with_normalization_mode,
    without_normalization,
)
from physicalai.policies.utils.normalization import NormalizationType
from physicalai.train.optimizers import build_adamw_auto_precision
from physicalai.train.schedulers import cosine_decay_with_warmup_scheduler
from physicalai.train.utils import reformat_dataset_to_match_policy

from .config import Pi05Config
from .model import Pi05Model
from .preprocessor import make_pi05_preprocessors
from .pretrained_utils import detect_normalization_mode, fix_state_dict_keys, pretrained_features, validate_hub_filename

if TYPE_CHECKING:
    from physicalai.data import Observation

    from .preprocessor import Pi05Postprocessor, Pi05Preprocessor

logger = logging.getLogger(__name__)

_POLICY_CONFIG_VERSION = 1

# Config fields a caller may override on a restored checkpoint: they change inference, not the architecture.
_RUNTIME_FIELDS = (
    "n_action_steps",
    "num_inference_steps",
    "use_random_input_noise",
    "snapflow_enabled",
    "snapflow_alpha",
    "snapflow_lambda",
    "snapflow_num_inference_steps",
    "lora_lr_scale",
)
_RECIPE_HPARAMS = (
    "gradient_checkpointing",
    "compile_mode",
    "freeze_vision_encoder",
    "train_expert_only",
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
_NORMALIZER_KEYS = {FeatureType.STATE: STATE, FeatureType.ACTION: ACTION}


class Pi05(PeftPolicyMixin, SnapFlowPolicyMixin, RTCPolicyMixin, ExportablePolicyMixin, Policy):
    """Pi05 Policy - Physical Intelligence's flow matching VLA model.

    Lightning wrapper for training and inference with Pi05 model.

    Ordered features and architecture live in ``Pi05Config``. All construction routes
    materialize the model and its processors through ``configure_model()``. Optimizer,
    scheduler, fine-tuning, gradient checkpointing and compilation settings belong to
    the policy. LoRA settings stay in the config because adapters change the state dict.

    Features read from a pretrained artifact only describe the data it was trained on:
    dataset or explicit features replace them without rebuilding the model, because the
    architecture depends only on ``max_action_dim``. Features restored from a checkpoint
    are binding.

    Args:
        pretrained_name_or_path: HuggingFace repo ID or local path for pretrained weights and config.
            Default: "lerobot/pi05_base". Pass ``None`` to train from random initialization.
        paligemma_variant: Gemma variant for VLM backbone. Default: "gemma_2b".
        action_expert_variant: Gemma variant for action expert. Default: "gemma_300m".
        dtype: Model precision. Default: "bfloat16".
        n_obs_steps: Number of observation steps. Default: 1.
        chunk_size: Size of action chunks. Default: 50.
        n_action_steps: Number of action steps to execute. Default: 50.
        max_state_dim: Maximum state dimension. Kept for LeRobot config compatibility. Default: 32.
        max_action_dim: Maximum action dimension (padded). Default: 32.
        num_inference_steps: Denoising steps for inference. Default: 10.
        time_sampling_beta_alpha: Alpha for beta distribution time sampling. Default: 1.5.
        time_sampling_beta_beta: Beta for beta distribution time sampling. Default: 1.0.
        time_sampling_scale: Scale factor for time sampling. Default: 0.999.
        time_sampling_offset: Offset for time sampling. Default: 0.001.
        min_period: Minimum period for sine-cosine positional encoding. Default: 4e-3.
        max_period: Maximum period for sine-cosine positional encoding. Default: 4.0.
        use_random_input_noise: Use random noise as initial denoising input. Default: True.
        image_resolution: Target image resolution. Default: (224, 224).
        empty_cameras: Number of empty camera slots to add. Default: 0.
        tokenizer_max_length: Maximum tokenizer length. Default: 200.
        gradient_checkpointing: Enable gradient checkpointing. Default: True.
        compile_model: Whether to use torch.compile. Default: False.
        compile_mode: Torch compile mode. Default: "default".
        freeze_vision_encoder: Freeze vision encoder. Default: False.
        train_expert_only: Train only action expert. Default: False.
        normalization_mode: Normalization method for state/action features — ``"QUANTILES"``
            (percentile-based, robust to outliers) or ``"MEAN_STD"``. Default: ``"QUANTILES"``.

        optimizer_lr: Learning rate. Default: 2.5e-5.
        optimizer_betas: Adam beta coefficients. Default: (0.9, 0.95).
        optimizer_eps: Optimizer epsilon for numerical stability. Default: 1e-8.
        optimizer_weight_decay: Weight decay coefficient. Default: 0.01.
        optimizer_grad_clip_norm: Maximum gradient norm for clipping. Default: 1.0.
        scheduler_warmup_steps: Number of linear warmup steps. Default: 1000.
        scheduler_decay_steps: Cosine decay horizon in steps. Shorter runs scale
            down both warmup and decay. ``None`` requires a finite step budget and
            uses it as the horizon. Default: 30000.
        scheduler_decay_lr: Final learning rate after cosine decay. Default: 2.5e-6.
        input_features: Ordered state and camera features for eager construction. Otherwise
            resolved from the pretrained artifact or the dataset.
        output_features: Ordered action features for eager construction. Otherwise resolved
            from the pretrained artifact or the dataset.
        pretrained_revision: Hugging Face branch, tag or commit of a remote pretrained artifact.
            ``None`` resolves the repo's default branch.
        lora_*: LoRA/DoRA settings, see :class:`Pi05Config`.
        snapflow_*: SnapFlow settings, see :class:`Pi05Config`.

    Example:
        Training:

        >>> policy = Pi05(optimizer_lr=2.5e-5)
        >>> trainer = physicalai.train.Trainer(max_epochs=100)
        >>> trainer.fit(policy, datamodule)

        Inference:

        >>> policy = Pi05.load_from_checkpoint("checkpoint.ckpt")
        >>> action = policy.select_action(obs)
    """

    skip_pretrained_on_checkpoint_load = True
    policy_config_class = Pi05Config

    def __init__(  # noqa: PLR0913
        self,
        # Pretrained model id
        pretrained_name_or_path: str | Path | None = "lerobot/pi05_base",
        # Model architecture
        paligemma_variant: Literal["gemma_300m", "gemma_2b"] = "gemma_2b",
        action_expert_variant: Literal["gemma_300m", "gemma_2b"] = "gemma_300m",
        dtype: Literal["bfloat16", "float32"] = "bfloat16",
        # Input / output structure
        n_obs_steps: int = 1,
        chunk_size: int = 50,
        n_action_steps: int = 50,
        max_state_dim: int = 32,
        max_action_dim: int = 32,
        *,
        # Flow matching
        num_inference_steps: int = 10,
        time_sampling_beta_alpha: float = 1.5,
        time_sampling_beta_beta: float = 1.0,
        time_sampling_scale: float = 0.999,
        time_sampling_offset: float = 0.001,
        min_period: float = 4e-3,
        max_period: float = 4.0,
        use_random_input_noise: bool = True,
        snapflow_enabled: bool = False,
        snapflow_alpha: float = 0.5,
        snapflow_lambda: float = 1.0,
        snapflow_num_inference_steps: int = 1,
        # Image preprocessing
        image_resolution: tuple[int, int] = (224, 224),
        empty_cameras: int = 0,
        # Tokenizer
        tokenizer_max_length: int = 200,
        # Optimization
        gradient_checkpointing: bool = True,
        compile_model: bool = False,
        compile_mode: str = "default",
        # Finetuning
        freeze_vision_encoder: bool = False,
        train_expert_only: bool = False,
        # LoRA
        lora_enabled: bool = False,
        lora_rank: int = 32,
        lora_alpha: int | None = None,
        lora_dropout: float = 0.05,
        lora_target_modules: str | tuple[str, ...] | None = None,
        lora_adapter_dtype: Literal["float32", "auto"] = "float32",
        lora_use_dora: bool = False,
        lora_lr_scale: float = 10.0,
        # Normalization
        normalization_mode: Literal["MEAN_STD", "QUANTILES"] = "QUANTILES",
        # Optimizer
        optimizer_lr: float = 2.5e-5,
        optimizer_betas: tuple[float, float] = (0.9, 0.95),
        optimizer_eps: float = 1e-8,
        optimizer_weight_decay: float = 0.01,
        optimizer_grad_clip_norm: float = 1.0,
        # Scheduler
        scheduler_warmup_steps: int = 1_000,
        scheduler_decay_steps: int | None = 30_000,
        scheduler_decay_lr: float = 2.5e-6,
        # Explicit features and pretrained revision
        input_features: list[Feature] | None = None,
        output_features: list[Feature] | None = None,
        pretrained_revision: str | None = None,
    ) -> None:
        """Initialize Pi05 policy.

        Store recipe settings and resolve the ordered config before materialization.

        Raises:
            ValueError: If the scheduler horizon is not positive.
        """
        super().__init__(n_action_steps=n_action_steps)
        if scheduler_decay_steps is not None and scheduler_decay_steps < 1:
            msg = f"scheduler_decay_steps must be positive or None, got {scheduler_decay_steps}."
            raise ValueError(msg)
        self.gradient_checkpointing = gradient_checkpointing
        self.compile_model = compile_model
        self.compile_mode = compile_mode
        self.freeze_vision_encoder = freeze_vision_encoder
        self.train_expert_only = train_expert_only
        self.optimizer_lr = optimizer_lr
        self.optimizer_betas = tuple(optimizer_betas)
        self.optimizer_eps = optimizer_eps
        self.optimizer_weight_decay = optimizer_weight_decay
        self.optimizer_grad_clip_norm = optimizer_grad_clip_norm
        self.scheduler_warmup_steps = scheduler_warmup_steps
        self.scheduler_decay_steps = scheduler_decay_steps
        self.scheduler_decay_lr = scheduler_decay_lr
        self._weights_file: Path | None = None
        self._config: Pi05Config | None = None
        self._materialized_config: Pi05Config | None = None
        # Feature lists read from a pretrained artifact rather than the dataset or the caller.
        self._provisional_inputs = False
        self._provisional_outputs = False

        overrides: dict[str, Any] = {
            "dtype": dtype,
            "n_action_steps": n_action_steps,
            "max_state_dim": max_state_dim,
            "num_inference_steps": num_inference_steps,
            "use_random_input_noise": use_random_input_noise,
            "snapflow_enabled": snapflow_enabled,
            "snapflow_alpha": snapflow_alpha,
            "snapflow_lambda": snapflow_lambda,
            "snapflow_num_inference_steps": snapflow_num_inference_steps,
            "lora_enabled": lora_enabled,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "lora_target_modules": lora_target_modules,
            "lora_adapter_dtype": lora_adapter_dtype,
            "lora_use_dora": lora_use_dora,
            "lora_lr_scale": lora_lr_scale,
        }
        if pretrained_name_or_path is not None:
            settings, artifact_inputs, artifact_outputs, self._weights_file = self._from_hf(
                pretrained_name_or_path,
                revision=pretrained_revision,
                overrides=overrides,
            )
            self._provisional_inputs = input_features is None and bool(artifact_inputs)
            self._provisional_outputs = output_features is None and bool(artifact_outputs)
            if input_features is None:
                input_features = artifact_inputs
            if output_features is None:
                output_features = artifact_outputs
        else:
            settings = dict(
                **overrides,
                paligemma_variant=paligemma_variant,
                action_expert_variant=action_expert_variant,
                n_obs_steps=n_obs_steps,
                chunk_size=chunk_size,
                max_action_dim=max_action_dim,
                time_sampling_beta_alpha=time_sampling_beta_alpha,
                time_sampling_beta_beta=time_sampling_beta_beta,
                time_sampling_scale=time_sampling_scale,
                time_sampling_offset=time_sampling_offset,
                min_period=min_period,
                max_period=max_period,
                image_resolution=image_resolution,
                empty_cameras=empty_cameras,
                tokenizer_max_length=tokenizer_max_length,
                normalization_mode=normalization_mode,
            )
        self._config_settings = settings
        self.input_features = None if input_features is None else list(input_features)
        self.output_features = None if output_features is None else list(output_features)
        self._check_peft_flags(lora_enabled=lora_enabled)

        if lora_enabled and pretrained_name_or_path is None:
            logger.warning(
                "LoRA is enabled (lora_rank=%d) but no pretrained_name_or_path was given. "
                "LoRA fine-tuning on a randomly initialized model is unlikely to be useful.",
                lora_rank,
            )

        self.save_hyperparameters(*_RECIPE_HPARAMS, *_RUNTIME_FIELDS)
        self._set_hparam_keys()

        self.model: Pi05Model | None = None
        self._preprocessor: Pi05Preprocessor | None = None
        self._postprocessor: Pi05Postprocessor | None = None
        self.configure_model()

    @property
    def config(self) -> Pi05Config:
        """The resolved feature and architecture contract.

        Raises:
            RuntimeError: If features have not been resolved.
        """
        if self._config is None:
            msg = "Pi05 config is not initialized."
            raise RuntimeError(msg)
        return self._config

    def _check_peft_flags(self, *, lora_enabled: bool) -> None:
        """Reject trainability flags that LoRA injection would silently override.

        Raises:
            ValueError: If LoRA is combined with ``freeze_vision_encoder`` or ``train_expert_only``.
        """
        conflicting = [name for name in ("freeze_vision_encoder", "train_expert_only") if getattr(self, name)]
        if lora_enabled and conflicting:
            msg = (
                f"lora_enabled=True is incompatible with {conflicting}: LoRA injection freezes all base "
                "parameters, so these flags would be silently overridden. Control which submodules "
                "train via lora_target_modules instead."
            )
            raise ValueError(msg)

    def _set_hparam_keys(self) -> None:
        """Sync runtime checkpoint hparams from the resolved config and the fine-tuning recipe."""
        for key in _RUNTIME_FIELDS:
            self.hparams[key] = self._config_settings[key] if self._config is None else getattr(self._config, key)
        self.hparams["train_expert_only"] = self.train_expert_only

    @classmethod
    def from_config(cls, config: Pi05Config, **recipe: Any) -> Pi05:  # noqa: ANN401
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
        unknown = set(recipe) - {*_RECIPE_HPARAMS, "compile_model"}
        if unknown:
            msg = f"from_config only accepts policy recipe settings, got {sorted(unknown)}."
            raise TypeError(msg)
        policy = cls(pretrained_name_or_path=None, **recipe)
        policy._config = copy.deepcopy(config)
        policy.configure_model()
        return policy

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str | Path | IO[bytes],
        *args: Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> Pi05:
        """Restore config and tensors from the checkpoint alone.

        The checkpoint supplies architecture and features; caller runtime overrides
        are applied when the saved config is restored.

        Returns:
            The policy reconstructed from the checkpoint's saved config and tensors.
        """
        kwargs.update(input_features=None, output_features=None)
        return super().load_from_checkpoint(checkpoint_path, *args, **kwargs)

    def configure_model(self) -> None:
        """Materialize the model and processors once from the resolved config."""
        if self.model is not None:
            self._check_materialized()
            return
        if self._config is None:
            if not self.input_features or not self.output_features:
                return
            self._config = Pi05Config.from_dict(
                {
                    **self._config_settings,
                    "input_features": self.input_features,
                    "output_features": self.output_features,
                },
                strict=False,
            )
        config = self.config
        self._check_peft_flags(lora_enabled=config.lora_enabled)
        self.input_features = config.input_features
        self.output_features = config.output_features
        self._set_hparam_keys()
        weights_file = self._weights_file
        self._n_action_steps = config.n_action_steps
        self._action_queue: deque[torch.Tensor] = deque(maxlen=self._n_action_steps)

        self.model = Pi05Model(
            _action_dim(config),
            paligemma_variant=config.paligemma_variant,
            action_expert_variant=config.action_expert_variant,
            dtype=config.dtype,
            chunk_size=config.chunk_size,
            max_action_dim=config.max_action_dim,
            n_action_steps=config.n_action_steps,
            num_inference_steps=config.num_inference_steps,
            time_sampling_beta_alpha=config.time_sampling_beta_alpha,
            time_sampling_beta_beta=config.time_sampling_beta_beta,
            time_sampling_scale=config.time_sampling_scale,
            time_sampling_offset=config.time_sampling_offset,
            min_period=config.min_period,
            max_period=config.max_period,
            snapflow_enabled=config.snapflow_enabled,
            snapflow_alpha=config.snapflow_alpha,
            snapflow_lambda=config.snapflow_lambda,
            snapflow_num_inference_steps=config.snapflow_num_inference_steps,
            image_resolution=config.image_resolution,
            tokenizer_max_length=config.tokenizer_max_length,
            freeze_vision_encoder=self.freeze_vision_encoder,
            train_expert_only=self.train_expert_only,
            gradient_checkpointing=self.gradient_checkpointing,
            compile_model=self.compile_model,
            use_random_input_noise=config.use_random_input_noise,
        )
        if weights_file is not None:
            self._load_pretrained_weights(weights_file)
        if config.use_lora:
            self._inject_lora()
        self._build_processors()
        self.model.train(self.training)
        self._materialized_config = copy.deepcopy(config)
        self._weights_file = None
        # Apply any RTC state requested before the model was built.
        self._sync_rtc_to_model()

    def _check_materialized(self) -> None:
        """Fail when the config was edited after the model was built.

        Raises:
            ValueError: If the config differs from the materialized one.
        """
        if self.model is not None and (self._materialized_config is None or self.config != self._materialized_config):
            msg = "Resolved Pi05 config does not match the initialized model."
            raise ValueError(msg)

    def _load_pretrained_weights(self, weights_file: Path) -> None:
        """Load a LeRobot Pi0.5 ``model.safetensors`` into the materialized model."""
        model = self.model
        if model is None:
            return
        fixed_sd = fix_state_dict_keys(load_file(str(weights_file)))
        missing, unexpected = model.load_state_dict(fixed_sd, strict=False, assign=True)
        if missing:
            logger.warning("Missing keys when loading pretrained weights: %d keys", len(missing))
            for key in missing[:10]:
                logger.warning("  - %s", key)
        if unexpected:
            logger.warning("Unexpected keys when loading pretrained weights: %d keys", len(unexpected))
            for key in unexpected[:10]:
                logger.warning("  - %s", key)
        model.paligemma_with_expert.to_bfloat16_for_selected_params(self.config.dtype)
        model.paligemma_with_expert._set_requires_grad()  # noqa: SLF001

    def _build_processors(self) -> None:
        """Rebuild pre- and postprocessors from the config features and their normalization."""
        cameras = [
            str(canonical_feature_name(feature))
            for feature in self.config.input_features
            if feature.ftype is FeatureType.VISUAL
        ]
        self._preprocessor, self._postprocessor = make_pi05_preprocessors(
            max_action_dim=self.config.max_action_dim,
            features=[*self.config.input_features, *self.config.output_features],
            image_resolution=self.config.image_resolution,
            max_token_len=self.config.tokenizer_max_length,
            empty_cameras=self.config.empty_cameras,
            normalization_mode=self.config.normalization_mode,
            # Artifact camera names describe its training data, not the batches it will see.
            camera_names=None if self._provisional_inputs else cameras,
        )
        self._preprocessor.train(self.training)
        self._postprocessor.train(self.training)

    def _bind_features(self, input_features: list[Feature], output_features: list[Feature]) -> None:
        """Adopt features (and their normalization) without rebuilding an existing model."""
        self._check_materialized()
        mode = NormalizationType(
            self._config_settings["normalization_mode"] if self._config is None else self._config.normalization_mode,
        )
        self.input_features = [with_normalization_mode(feature, mode) for feature in input_features]
        self.output_features = [with_normalization_mode(feature, mode) for feature in output_features]
        self._provisional_inputs = False
        self._provisional_outputs = False
        if self.model is None:
            self.configure_model()
            return
        self._config = replace(self.config, input_features=self.input_features, output_features=self.output_features)
        self.model.action_dim = _action_dim(self.config)
        self._build_processors()
        self._materialized_config = copy.deepcopy(self.config)

    def _update_snapflow_config(self, **changes: Any) -> None:  # noqa: ANN401
        """Replace the frozen config so the materialized contract stays in sync."""
        self._check_materialized()
        self._config = replace(self.config, **changes)
        self._set_hparam_keys()
        if self.model is not None:
            self._materialized_config = copy.deepcopy(self.config)

    @staticmethod
    def _from_hf(
        pretrained_name_or_path: str | Path,
        *,
        revision: str | None,
        overrides: dict[str, Any],
    ) -> tuple[dict[str, Any], list[Feature], list[Feature], Path]:
        """Resolve a LeRobot Pi0.5 artifact (local dir or HF Hub repo) without constructing a model.

        Architecture comes from the artifact's ``config.json`` and its normalization mode from
        the preprocessor; ``overrides`` carry the caller's runtime and LoRA choices. The
        artifact's features are provisional.

        Returns:
            Config settings, provisional input and output features, and the weights path.
        """
        path = Path(pretrained_name_or_path)
        preprocessor_file: Path | None
        if path.is_dir():
            config_file = path / "config.json"
            weights_file = path / "model.safetensors"
            preprocessor_file = path / "policy_preprocessor.json"
            if not preprocessor_file.is_file():
                preprocessor_file = None
        else:
            repo_id = str(pretrained_name_or_path)
            config_file = Path(hf_hub_download(repo_id, "config.json", revision=revision))
            weights_file = Path(hf_hub_download(repo_id, "model.safetensors", revision=revision))
            try:
                preprocessor_file = Path(hf_hub_download(repo_id, "policy_preprocessor.json", revision=revision))
            except EntryNotFoundError:
                preprocessor_file = None
            if preprocessor_file is not None:
                with preprocessor_file.open(encoding="utf-8") as f:
                    preproc_data = json.load(f)
                for step in preproc_data.get("steps", []):
                    if state_file := step.get("state_file"):
                        hf_hub_download(repo_id, validate_hub_filename(state_file), revision=revision)
        preprocessor_dir = None if preprocessor_file is None else preprocessor_file.parent

        with config_file.open(encoding="utf-8") as f:
            hf_config = json.load(f)

        config_data = {key: value for key, value in hf_config.items() if key not in _FEATURE_FIELDS}
        config_data.update(overrides)
        # The pretrained normalization mode wins: its statistics only make sense in that mode.
        if preprocessor_file is not None and (detected := detect_normalization_mode(preprocessor_file)) is not None:
            config_data["normalization_mode"] = detected
        config_data.setdefault("normalization_mode", Pi05Config.normalization_mode)
        features = pretrained_features(
            hf_config,
            preprocessor_file,
            preprocessor_dir,
            NormalizationType(config_data["normalization_mode"]),
        )
        return (
            config_data,
            [f for f in features if f.ftype in {FeatureType.STATE, FeatureType.VISUAL}],
            [f for f in features if f.ftype is FeatureType.ACTION],
            weights_file,
        )

    def setup(self, stage: str) -> None:
        """Resolve features from the training dataset and materialize the model if needed.

        Pretrained (provisional) or missing feature lists are replaced by the dataset's.
        Binding feature lists must match the dataset; when fitting, the dataset's
        normalization statistics are adopted.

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

        observed_inputs = list(train_dataset.observation_features.values())
        if unsupported := [f.name for f in observed_inputs if f.ftype not in {FeatureType.STATE, FeatureType.VISUAL}]:
            msg = f"Pi05 only supports state and camera inputs, but the training dataset also provides {unsupported}."
            raise ValueError(msg)
        observed_outputs = list(train_dataset.action_features.values())
        resolved: list[list[Feature]] = []
        for configured, observed, provisional in (
            (self.input_features, observed_inputs, self._provisional_inputs),
            (self.output_features, observed_outputs, self._provisional_outputs),
        ):
            if configured and not provisional:
                if feature_contract(configured) != feature_contract(observed):
                    msg = "Configured Pi05 features do not match the training dataset features."
                    raise ValueError(msg)
                if stage != "fit":
                    resolved.append(configured)
                    continue
            resolved.append(observed)
        if (
            self._provisional_inputs
            or self._provisional_outputs
            or resolved != [self.input_features, self.output_features]
            or self.model is None
        ):
            self._bind_features(*resolved)

        reformat_dataset_to_match_policy(self, datamodule)

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Persist a complete, versioned config next to the tensors.

        Raises:
            RuntimeError: If the policy is not initialized.
        """
        if self.model is None:
            msg = "Cannot save Pi05 before its feature contract is resolved."
            raise RuntimeError(msg)
        self.configure_model()
        checkpoint["policy_config_version"] = _POLICY_CONFIG_VERSION
        checkpoint["policy_config"] = self.config.to_dict()
        super().on_save_checkpoint(checkpoint)

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Restore the checkpoint's config, materialize the model, and migrate legacy checkpoints.

        Architecture, LoRA and features come from the checkpoint; runtime fields
        (``num_inference_steps``, ``snapflow_*``, ...) follow the constructor, which
        Lightning resolves from caller overrides and saved hparams.

        Raises:
            ValueError: If the checkpoint metadata is invalid or does not match an initialized model.
            TypeError: If the checkpoint config is not a mapping.
        """
        if "policy_config" in checkpoint:
            if checkpoint.get("policy_config_version") != _POLICY_CONFIG_VERSION:
                msg = "Unsupported Pi05 policy_config_version."
                raise ValueError(msg)
            if not isinstance(checkpoint["policy_config"], Mapping):
                msg = "Pi05 checkpoint policy_config must be a mapping."
                raise TypeError(msg)
            saved = Pi05Config.from_dict(checkpoint["policy_config"])
        else:
            saved = _legacy_checkpoint_config(checkpoint)
        if not saved.input_features or not saved.output_features:
            msg = "Pi05 checkpoint must contain resolved input and output features."
            raise ValueError(msg)
        config = replace(saved, **{key: self.hparams[key] for key in _RUNTIME_FIELDS})
        self._check_peft_flags(lora_enabled=config.lora_enabled)

        if self.model is not None:
            current = self.config
            if self._provisional_inputs or self._provisional_outputs:
                current = replace(current, input_features=config.input_features, output_features=config.output_features)
            if _model_contract(current) != _model_contract(config):
                msg = "Checkpoint config does not match the initialized Pi05 policy."
                raise ValueError(msg)
            self._bind_features(config.input_features, config.output_features)
        self._config = config
        self.input_features = config.input_features
        self.output_features = config.output_features
        self._provisional_inputs = False
        self._provisional_outputs = False
        self._weights_file = None
        if self.model is not None:
            self._materialized_config = copy.deepcopy(config)
        self.configure_model()

        state_dict = checkpoint.get("state_dict")
        if isinstance(state_dict, dict):
            # Checkpoints saved before Transformers 5.15 nest the vision tower one level deeper.
            checkpoint["state_dict"] = state_dict = {
                key.replace(".vision_tower.vision_model.", ".vision_tower."): value for key, value in state_dict.items()
            }
            if self._preprocessor is not None:
                self._config = _config_with_checkpoint_normalization(self.config, self._preprocessor, state_dict)
                self.input_features = self.config.input_features
                self.output_features = self.config.output_features
                self._materialized_config = copy.deepcopy(self.config)
        self._set_hparam_keys()

        super().on_load_checkpoint(checkpoint)

    def forward(self, batch: Observation) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Forward pass through the model.

        Training mode: returns flow matching (loss, loss_dict) with gradients.
        Eval mode: returns action chunk predictions.

        Returns:
            Loss tuple in training mode, or action tensor in eval mode.

        Raises:
            ValueError: If the model is not initialized.
        """
        if self.training:
            if self.model is None or self._preprocessor is None:
                msg = "Model is not initialized"
                raise ValueError(msg)
            processed_batch = self._preprocessor(batch.to_dict())
            return self.model(processed_batch)
        return self.predict_action_chunk(batch)

    def compute_val_loss(self, batch: Observation) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Compute action prediction MSE on a batch (for validation).

        Runs the full denoising loop and compares predicted actions to
        ground-truth.  This is deterministic and directly measures action
        prediction quality, unlike the stochastic flow matching training loss.

        Args:
            batch: Observation batch (must contain ground-truth actions).

        Returns:
            Tuple of (MSE loss tensor, loss dict), with the denormalized prediction under ``"action_pred"``.

        Raises:
            ValueError: If the model is not initialized.
        """
        if self.model is None or self._preprocessor is None or self._postprocessor is None:
            msg = "Model is not initialized"
            raise ValueError(msg)

        loss, loss_dict = self.model.compute_val_loss(self._preprocessor(batch.to_dict()))
        loss_dict["action_pred"] = self._postprocessor({ACTION: loss_dict["action_pred"]})[ACTION]
        return loss, loss_dict

    @torch.no_grad()
    def predict_action_chunk(self, batch: Observation) -> torch.Tensor:
        """Predict a chunk of actions from observation.

        Args:
            batch: Input observation batch.

        Returns:
            Action chunk tensor after post-processing.

        Raises:
            ValueError: If the model is not initialized, or if RTC is enabled and
                the batch carries out-of-range RTC control values.
        """
        if self.model is None or self._preprocessor is None or self._postprocessor is None:
            msg = "Model is not initialized"
            raise ValueError(msg)

        processed_batch = self._preprocessor(batch.to(self.device).to_dict())
        self._validate_rtc_inputs(processed_batch)
        actions = self.model.predict_action_chunk(processed_batch)

        return self._postprocessor({ACTION: actions})[ACTION]

    def training_step(self, batch: Observation, batch_idx: int) -> torch.Tensor:
        """Lightning training step.

        Returns:
            Training loss tensor.
        """
        del batch_idx
        loss, loss_dict = self(batch)
        self.log("train/loss", loss_dict["loss"], prog_bar=True)
        return loss

    @property
    def inner_model(self) -> Pi05Model:
        """The unwrapped Pi05 flow-matching module.

        Raises:
            RuntimeError: If accessed before ``setup()`` has initialized the model.
        """
        if self.model is None:
            msg = "inner_model accessed before the model was initialized (setup() has not run yet)."
            raise RuntimeError(msg)
        return self.model

    def freeze_vlm(self) -> None:
        """Freeze PaliGemma so only the action expert and target-time embedding train."""
        inner = self.inner_model
        self.train_expert_only = True
        inner.paligemma_with_expert.train_expert_only = True
        inner.paligemma_with_expert._set_requires_grad()  # noqa: SLF001
        inner.train()

    def configure_optimizers(self) -> dict[str, Any]:
        """Configure optimizer and scheduler.

        Follows openpi/LeRobot: the cosine decays over ``scheduler_decay_steps``
        and then holds at ``scheduler_decay_lr``. When the total training step
        budget (``self.trainer.estimated_stepping_batches``) is shorter, warmup and
        decay are compressed to fit it. ``scheduler_decay_steps=None`` requires a
        finite, positive budget and decays over the whole budget.

        When LoRA/DoRA is enabled, ``optimizer_lr`` and ``scheduler_decay_lr`` are scaled
        by ``self.config.lora_lr_scale`` (see ``PeftConfigMixin``), since adapter training
        tolerates a much higher learning rate than full fine-tuning.

        Returns:
            Dict with optimizer and lr_scheduler config.

        Raises:
            ValueError: If ``scheduler_decay_steps`` is ``None`` and no positive, finite step budget is available.
        """
        params = [p for p in self.parameters() if p.requires_grad]

        peak_lr = self.optimizer_lr
        decay_lr = self.scheduler_decay_lr
        if self.config.lora_enabled:
            lr_multiplier = self.config.lora_lr_scale
            peak_lr *= lr_multiplier
            decay_lr *= lr_multiplier
            logger.info(
                "LoRA/DoRA enabled: scaling optimizer_lr %.3g -> %.3g and scheduler_decay_lr %.3g -> %.3g (x%.3g)",
                self.optimizer_lr,
                peak_lr,
                self.scheduler_decay_lr,
                decay_lr,
                lr_multiplier,
            )

        optimizer = build_adamw_auto_precision(
            params,
            lr=peak_lr,
            weight_decay=self.optimizer_weight_decay,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
        )

        total_steps = self.trainer.estimated_stepping_batches
        has_step_budget = math.isfinite(total_steps) and total_steps > 0
        num_decay_steps = self.scheduler_decay_steps
        num_warmup_steps = self.scheduler_warmup_steps
        if num_decay_steps is None:
            if not has_step_budget:
                msg = "Set scheduler_decay_steps explicitly when the trainer has no positive, finite step budget."
                raise ValueError(msg)
            num_decay_steps = int(total_steps)
        elif has_step_budget and total_steps < num_decay_steps:
            num_warmup_steps = int(num_warmup_steps * total_steps / num_decay_steps)
            num_decay_steps = int(total_steps)
            logger.info(
                "Compressed Pi0.5 LR schedule to %d warmup steps and a %d-step horizon.",
                num_warmup_steps,
                num_decay_steps,
            )

        scheduler = cosine_decay_with_warmup_scheduler(
            optimizer,
            peak_lr=peak_lr,
            decay_lr=decay_lr,
            num_warmup_steps=num_warmup_steps,
            num_decay_steps=num_decay_steps,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }

    def configure_gradient_clipping(
        self,
        optimizer: torch.optim.Optimizer,
        gradient_clip_val: float | None = None,
        gradient_clip_algorithm: str | None = None,
    ) -> None:
        """Configure gradient clipping from the policy recipe."""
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

    # export() is provided by PeftPolicyMixin (merges LoRA adapters into a disposable
    # copy of self.model before delegating to ExportablePolicyMixin.export() via
    # cooperative super()); see physicalai.policies.mixins.peft.PeftPolicyMixin.export.

    @property
    def inputs_schema(self) -> list[InferenceFeature] | None:
        """Describe the policy's expected model inputs for export tracing.

        Returns:
            A list of feature descriptors matching the model's expected input format,
            covering the robot state, image observations, language task, and any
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
                shape=(),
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
        if self.model is None:
            msg = "Pi05 export requires resolved features. Construct with features, load a checkpoint, or fit first."
            raise ValueError(msg)

        mode = NormalizationType(self.config.normalization_mode)
        state_feature = next(f for f in self.config.input_features if f.ftype is FeatureType.STATE)
        action_stats = normalization_stats(self.config.output_features[0], mode)
        normalize_stats: dict[str, Any] = {STATE: normalization_stats(state_feature, mode)}
        if self.rtc_enabled:
            normalize_stats[PREV_CHUNK_LEFT_OVER] = action_stats

        noise_specs = (
            [ComponentSpec(type="noise", shape=[self.config.chunk_size, self.config.max_action_dim])]
            if self.config.use_random_input_noise
            else []
        )
        base_preproc_specs = [
            ComponentSpec(
                type="normalize",
                stats=normalize_stats,
                mode=self.config.normalization_mode.lower(),
            ),
            ComponentSpec(
                type="pi05",
                image_resolution=self.config.image_resolution,
                empty_cameras=self.config.empty_cameras,
            ),
            *noise_specs,
        ]
        postproc_specs = [
            ComponentSpec(
                type="denormalize",
                stats={ACTION: action_stats},
                mode=self.config.normalization_mode.lower(),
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

        extra_args: dict[str, ExportParameters] = {}
        output_names = [feature.name for feature in (self.outputs_schema or [])]
        extra_args["onnx"] = ONNXExportParameters(
            exporter_kwargs={
                "output_names": output_names,
            },
            export_tokenizer=False,
            preprocessors_specs=[
                *base_preproc_specs,
                ComponentSpec(
                    type="hf_tokenizer",
                    tokenizer_name="google/paligemma-3b-pt-224",
                    revision="35e4f46485b4d07967e7e9935bc3786aad50687c",
                    max_token_len=self.config.tokenizer_max_length,
                ),
            ],
            postprocessors_specs=postproc_specs,
        )
        extra_args["openvino"] = OpenVINOExportParameters(
            outputs=output_names,
            compress_to_fp16=True,
            via_onnx=False,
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
                    tokenizer_name="google/paligemma-3b-pt-224",
                    revision="35e4f46485b4d07967e7e9935bc3786aad50687c",
                    max_token_len=self.config.tokenizer_max_length,
                ),
            ],
            postprocessors_specs=postproc_specs,
            delegate="portable",
        )

        return extra_args


def _action_dim(config: Pi05Config) -> int:
    """Return the unpadded action width of a resolved config."""
    return int(config.output_features[0].shape[-1])  # type: ignore[index]


def _model_contract(config: Pi05Config) -> Pi05Config:
    """Separate reconstruction identity from feature naming and statistics.

    Returns:
        A config suitable for comparing initialized architecture contracts.
    """

    def identity(features: list[Feature]) -> list[Feature]:
        return [replace(feature, name=canonical_feature_name(feature)) for feature in without_normalization(features)]

    return replace(
        config,
        input_features=identity(config.input_features),
        output_features=identity(config.output_features),
    )


def _config_with_checkpoint_normalization(
    config: Pi05Config,
    preprocessor: Pi05Preprocessor,
    state_dict: Mapping[str, torch.Tensor],
) -> Pi05Config:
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
    mode = NormalizationType(config.normalization_mode)

    def sync(feature: Feature) -> Feature:
        key = _NORMALIZER_KEYS.get(feature.ftype)  # type: ignore[arg-type]
        if key is None:
            return feature
        return closest_feature(feature, feature_from_normalizer(feature, key, normalizer, mode), mode)

    return replace(
        config,
        input_features=[sync(feature) for feature in config.input_features],
        output_features=[sync(feature) for feature in config.output_features],
    )


def _legacy_checkpoint_config(checkpoint: Mapping[str, Any]) -> Pi05Config:
    """Convert a checkpoint saved before ``policy_config`` existed to the versioned contract.

    Returns:
        The complete config reconstructed from legacy ``config`` and ``dataset_stats`` hparams.

    Raises:
        TypeError: If feature reconstruction metadata is missing.
    """
    hparams = checkpoint.get("hyper_parameters")
    if not isinstance(hparams, Mapping):
        msg = "Legacy Pi05 checkpoint is missing hyper_parameters."
        raise TypeError(msg)
    config_data = hparams.get("config")
    if not isinstance(config_data, Mapping):
        config_data = hparams
    config_data = {
        field.name: config_data[field.name]
        for field in fields(Pi05Config)
        if field.name in config_data and field.name not in _FEATURE_FIELDS
    }
    stats = hparams.get("dataset_stats")
    if not isinstance(stats, Mapping) or not stats:
        msg = "Legacy Pi05 checkpoint is missing dataset_stats required to reconstruct its features."
        raise TypeError(msg)
    config = Pi05Config.from_dict(config_data)
    features = features_from_stats(_typed_legacy_stats(stats), NormalizationType(config.normalization_mode))
    if not any(f.ftype is FeatureType.VISUAL for f in features):
        msg = "Legacy Pi05 checkpoint is missing camera statistics required to reconstruct its visual features."
        raise TypeError(msg)
    return replace(
        config,
        input_features=[f for f in features if f.ftype in {FeatureType.STATE, FeatureType.VISUAL}],
        output_features=[f for f in features if f.ftype is FeatureType.ACTION],
    )


def _typed_legacy_stats(stats: Mapping[str, Any]) -> dict[str, Any]:
    """Type legacy stats entries that pretrained artifacts saved without a usable feature type.

    Returns:
        The state, camera and action entries with a valid ``type``.
    """
    supported = {FeatureType.STATE.value, FeatureType.VISUAL.value, FeatureType.ACTION.value}
    typed: dict[str, Any] = {}
    for key, stat in stats.items():
        ftype = str(stat.get("type", ""))
        if ftype in {f.value for f in FeatureType} - supported:
            continue
        if ftype not in supported:
            if "image" in key:
                ftype = FeatureType.VISUAL.value
            elif ACTION in key:
                ftype = FeatureType.ACTION.value
            elif STATE in key:
                ftype = FeatureType.STATE.value
            else:
                continue
        typed[key] = {**stat, "type": ftype}
    return typed
