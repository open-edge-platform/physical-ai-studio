# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lightning module for ACT policy."""

import copy
import itertools
import json
import logging
import re
from collections import deque
from collections.abc import Mapping
from dataclasses import fields, replace
from pathlib import Path
from typing import IO, Any

import torch
from huggingface_hub import hf_hub_download
from physicalai.inference.data import InferenceFeature, InferenceFeatureDtype, InferenceFeatureType
from physicalai.inference.manifest import ComponentSpec
from safetensors.torch import load_file
from torchvision.models import get_model_weights

from physicalai.data import Dataset, Feature, FeatureType, NormalizationParameters, Observation
from physicalai.data.observation import ACTION, IMAGES, STATE, TASK_INDEX
from physicalai.export.backends import (
    ExecuTorchExportParameters,
    ExportParameters,
    ONNXExportParameters,
    OpenVINOExportParameters,
    TorchExportParameters,
)
from physicalai.export.mixin_policy import ExportablePolicyMixin, ExportBackend
from physicalai.gyms import Gym
from physicalai.policies.act.config import ACTConfig
from physicalai.policies.act.model import ACT as ACTModel  # noqa: N811
from physicalai.policies.act.model_config import ACTModelConfig
from physicalai.policies.act.preprocessor import ACTPreprocessor
from physicalai.policies.base import Policy
from physicalai.train.optimizers import build_adamw_auto_precision
from physicalai.train.utils import reformat_dataset_to_match_policy

logger = logging.getLogger(__name__)


class ACT(ExportablePolicyMixin, Policy):  # noqa: PLR0904
    """Action Chunking with Transformers (ACT) policy implementation.

    This class implements the ACT policy for imitation learning, which uses a transformer-based
    architecture to predict sequences of actions given observations.
    Policy contains model and other related modules and methods that are required
    to start training in a Lightning Trainer.

    Ordered features and architecture live in ``ACTConfig``. All construction routes
    materialize the existing model and its normalizers through ``configure_model()``.
    Optimizer and compilation settings belong to the policy.

    Args:
        n_obs_steps: Number of observation steps to pass to the policy.
        chunk_size: Size of the action prediction chunk in environment steps.
        n_action_steps: Number of action steps to execute per policy invocation.
            Should be no greater than ``chunk_size``.
        vision_backbone: Name of the torchvision ResNet backbone for encoding images.
        pretrained_backbone_weights: Pretrained weights for the vision backbone.
            ``None`` means no pretrained weights.
        replace_final_stride_with_dilation: Whether to replace the ResNet's final
            2x2 stride with a dilated convolution.
        pre_norm: Whether to use pre-norm in transformer blocks.
        dim_model: Main hidden dimension of the transformer blocks.
        n_heads: Number of attention heads in transformer blocks.
        dim_feedforward: Feedforward expansion dimension in transformer blocks.
        feedforward_activation: Activation function in transformer feedforward layers.
        n_encoder_layers: Number of transformer encoder layers.
        n_decoder_layers: Number of transformer decoder layers.
        use_vae: Whether to use a variational objective during training.
        latent_dim: Latent dimension for the VAE.
        n_vae_encoder_layers: Number of transformer layers in the VAE encoder.
        temporal_ensemble_coeff: Coefficient for temporal ensembling. ``None`` disables it.
            When enabled, ``n_action_steps`` must be 1.
        dropout: Dropout rate in transformer layers.
        kl_weight: Weight for the KL-divergence loss term when ``use_vae`` is True.
        optimizer_lr: Learning rate for the optimizer.
        optimizer_weight_decay: Weight decay for the optimizer.
        optimizer_grad_clip_norm: Maximum gradient norm for gradient clipping.
        use_imagenet_stats: Whether to normalize 3-channel visual observations using ImageNet
            mean and std instead of empirical dataset statistics.
        tasks: Task prompts to condition on, a prompt's position being its task index. With two or
            more, the model learns a task embedding and inference takes one of these prompts as
            ``task``. ``None`` reads them from the training dataset, so a multi-task dataset trains a
            multi-task policy. An empty or single-task list keeps ACT unconditioned.
        input_features: Ordered observation features for eager construction. Otherwise resolved from the dataset.
        output_features: Ordered action features for eager construction. Otherwise resolved from the dataset.

    Examples:
        Create a policy with default parameters (model built lazily during training):

            >>> policy = ACT()
            >>> trainer.fit(policy, datamodule=dm)

        Create a policy with custom architecture parameters:

            >>> policy = ACT(
            ...     chunk_size=50,
            ...     dim_model=256,
            ...     n_heads=4,
            ...     n_encoder_layers=6,
            ... )

        Export a trained policy:

            >>> policy.export("./exports", backend="openvino")
            >>> policy.export("./exports", backend="onnx")
    """

    skip_pretrained_on_checkpoint_load = True
    policy_config_class = ACTConfig

    def __init__(  # noqa: PLR0913
        self,
        input_features: list[Feature] | None = None,
        output_features: list[Feature] | None = None,
        pretrained_name_or_path: str | Path | None = None,
        n_obs_steps: int = 1,
        chunk_size: int = 100,
        n_action_steps: int = 100,
        *,
        vision_backbone: str = "resnet18",
        pretrained_backbone_weights: str | None = "ResNet18_Weights.IMAGENET1K_V1",
        replace_final_stride_with_dilation: bool = False,
        image_size: tuple[int, int] = (384, 384),
        pre_norm: bool = False,
        dim_model: int = 512,
        n_heads: int = 8,
        dim_feedforward: int = 3200,
        feedforward_activation: str = "relu",
        n_encoder_layers: int = 4,
        n_decoder_layers: int = 1,
        use_vae: bool = True,
        latent_dim: int = 32,
        n_vae_encoder_layers: int = 4,
        temporal_ensemble_coeff: float | None = None,
        dropout: float = 0.1,
        kl_weight: float = 10.0,
        optimizer_lr: float = 1e-5,
        optimizer_lr_backbone: float = 1e-5,
        optimizer_weight_decay: float = 1e-4,
        optimizer_grad_clip_norm: float = 10.0,
        compile_model: bool = False,
        use_imagenet_stats: bool = True,
        tasks: list[str] | None = None,
        pretrained_revision: str | None = None,
    ) -> None:
        """Initialize ACT policy.

        Store recipe settings and resolve the ordered model config before materialization.

        """
        super().__init__(n_action_steps=n_action_steps)
        self.optimizer_lr = optimizer_lr
        self.optimizer_lr_backbone = optimizer_lr_backbone
        self.optimizer_weight_decay = optimizer_weight_decay
        self.optimizer_grad_clip_norm = optimizer_grad_clip_norm
        self.compile_model = compile_model
        self.tasks: list[str] = list(tasks) if tasks and len(tasks) > 1 else []
        self._weights_file: Path | None = None
        self._backbone_weights: dict[str, torch.Tensor] | None = None
        self._materialized_config: ACTConfig | None = None
        self._config: ACTConfig | None = None
        self.input_features = input_features
        self.output_features = output_features
        self._chunk_size = chunk_size
        self._config_settings: dict[str, Any] = {
            "n_obs_steps": n_obs_steps,
            "chunk_size": chunk_size,
            "n_action_steps": n_action_steps,
            "vision_backbone": vision_backbone,
            "pretrained_backbone_weights": pretrained_backbone_weights,
            "replace_final_stride_with_dilation": replace_final_stride_with_dilation,
            "image_size": tuple(image_size),
            "pre_norm": pre_norm,
            "dim_model": dim_model,
            "n_heads": n_heads,
            "dim_feedforward": dim_feedforward,
            "feedforward_activation": feedforward_activation,
            "n_encoder_layers": n_encoder_layers,
            "n_decoder_layers": n_decoder_layers,
            "use_vae": use_vae,
            "latent_dim": latent_dim,
            "n_vae_encoder_layers": n_vae_encoder_layers,
            "temporal_ensemble_coeff": temporal_ensemble_coeff,
            "dropout": dropout,
            "kl_weight": kl_weight,
            "use_imagenet_stats": use_imagenet_stats,
        }
        weights_file = None
        if pretrained_name_or_path is not None:
            self.config, weights_file = self._from_hf(
                pretrained_name_or_path,
                revision=pretrained_revision,
            )
        if self._config is not None or (input_features and output_features):
            self.config = self._resolve_config(input_features, output_features)

        # Save config as hyperparameters for checkpoint restoration
        self.save_hyperparameters(
            "optimizer_lr",
            "optimizer_lr_backbone",
            "optimizer_weight_decay",
            "optimizer_grad_clip_norm",
            "tasks",
        )

        self.model: ACTModel | None = None

        self._preprocessor: ACTPreprocessor | None = None
        self._postprocessor = None

        self._weights_file = weights_file
        self._resolve_backbone_weights()
        self.configure_model()

    @property
    def config(self) -> ACTConfig:
        """The resolved feature and architecture contract.

        Raises:
            RuntimeError: If the feature contract has not been resolved.
        """
        if self._config is None:
            msg = "ACT config is not initialized."
            raise RuntimeError(msg)
        return self._config

    @config.setter
    def config(self, config: ACTConfig) -> None:
        self._config = config

    def _resolve_config(
        self,
        input_features: list[Feature] | None,
        output_features: list[Feature] | None,
    ) -> ACTConfig:
        """Resolve explicit or artifact features against the current architecture config.

        Returns:
            A complete config when features are available.

        Raises:
            ValueError: If supplied features conflict with the resolved artifact contract.
        """
        if self._config is None:
            if not input_features or not output_features:
                msg = "ACT requires resolved input and output features."
                raise ValueError(msg)
            resolved_inputs = list(input_features)
            if self._config_settings["use_imagenet_stats"]:
                resolved_inputs = _with_feature_imagenet_stats(resolved_inputs)
            return ACTConfig(
                input_features=resolved_inputs,
                output_features=list(output_features),
                tasks=list(self.tasks),
                **self._config_settings,
            )
        config = self.config
        resolved_inputs = list(config.input_features)
        resolved_outputs = list(config.output_features)

        for requested, resolved, kind in (
            (input_features, resolved_inputs, "input"),
            (output_features, resolved_outputs, "output"),
        ):
            if requested is None:
                continue
            if resolved:
                if _feature_contract(requested) != _feature_contract(resolved):
                    msg = f"Explicit ACT {kind} features do not match the resolved config."
                    raise ValueError(msg)
                continue
            features = list(requested)
            if kind == "input" and config.use_imagenet_stats:
                features = _with_feature_imagenet_stats(features)
            if kind == "input":
                resolved_inputs = features
            else:
                resolved_outputs = features

        return replace(
            config,
            input_features=resolved_inputs,
            output_features=resolved_outputs,
            tasks=list(self.tasks),
        )

    def _resolve_backbone_weights(self) -> None:
        """Resolve optional backbone assets only when fresh model features are available."""
        if self._config is None:
            return
        if (
            self.model is not None
            or not self.config.input_features
            or not self.config.output_features
            or self.config.pretrained_backbone_weights is None
            or self._weights_file is not None
        ):
            return
        weights_enum = get_model_weights(self.config.vision_backbone)
        weights = weights_enum[self.config.pretrained_backbone_weights.rsplit(".", 1)[-1]]
        self._backbone_weights = weights.get_state_dict(progress=False, check_hash=True)

    @classmethod
    def from_config(
        cls,
        config: ACTConfig,
        *,
        optimizer_lr: float = 1e-5,
        optimizer_lr_backbone: float = 1e-5,
        optimizer_weight_decay: float = 1e-4,
        optimizer_grad_clip_norm: float = 10.0,
        compile_model: bool = False,
    ) -> "ACT":
        """Construct from an ordered feature and architecture contract.

        Returns:
            An initialized policy using the supplied config and recipe settings.

        Raises:
            ValueError: If either feature list is unresolved.
        """
        if not config.input_features or not config.output_features:
            msg = "from_config requires resolved input and output features."
            raise ValueError(msg)
        policy = cls(
            tasks=config.tasks,
            n_obs_steps=config.n_obs_steps,
            chunk_size=config.chunk_size,
            n_action_steps=config.n_action_steps,
            vision_backbone=config.vision_backbone,
            pretrained_backbone_weights=config.pretrained_backbone_weights,
            replace_final_stride_with_dilation=config.replace_final_stride_with_dilation,
            image_size=config.image_size,
            use_imagenet_stats=config.use_imagenet_stats,
            pre_norm=config.pre_norm,
            dim_model=config.dim_model,
            n_heads=config.n_heads,
            dim_feedforward=config.dim_feedforward,
            feedforward_activation=config.feedforward_activation,
            n_encoder_layers=config.n_encoder_layers,
            n_decoder_layers=config.n_decoder_layers,
            use_vae=config.use_vae,
            latent_dim=config.latent_dim,
            n_vae_encoder_layers=config.n_vae_encoder_layers,
            temporal_ensemble_coeff=config.temporal_ensemble_coeff,
            dropout=config.dropout,
            kl_weight=config.kl_weight,
            optimizer_lr=optimizer_lr,
            optimizer_lr_backbone=optimizer_lr_backbone,
            optimizer_weight_decay=optimizer_weight_decay,
            optimizer_grad_clip_norm=optimizer_grad_clip_norm,
            compile_model=compile_model,
        )
        # Features are already resolved; going through _resolve_config would re-apply ImageNet stats.
        policy.config = copy.deepcopy(config)
        policy._resolve_backbone_weights()
        policy.configure_model()
        return policy

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str | Path | IO[bytes],
        *args: Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> "ACT":
        """Restore config and tensors without eagerly constructing from legacy hparams.

        Returns:
            The policy reconstructed from the checkpoint's saved config and tensors.
        """
        kwargs.update(input_features=None, output_features=None)
        return super().load_from_checkpoint(checkpoint_path, *args, **kwargs)

    @staticmethod
    def _from_hf(
        pretrained_name_or_path: str | Path,
        *,
        revision: str | None = None,
    ) -> tuple[ACTConfig, Path]:
        """Resolve pretrained config and weights without constructing a model.

        Args:
            pretrained_name_or_path: HuggingFace repo ID or local directory containing
                ``config.json`` and ``model.safetensors``.
            revision: Concrete Hugging Face commit SHA, required for remote artifacts.

        Returns:
            Complete ordered config and the local weights file.

        Raises:
            ValueError: If a remote revision or artifact feature metadata is invalid.
        """
        path = Path(pretrained_name_or_path)
        if path.is_dir():
            config_file = path / "config.json"
            weights_file = path / "model.safetensors"
        else:
            if revision is None or re.fullmatch(r"[0-9a-fA-F]{40}", revision) is None:
                msg = "Remote ACT artifacts require pretrained_revision to be a concrete commit SHA."
                raise ValueError(msg)
            config_file = Path(hf_hub_download(str(pretrained_name_or_path), "config.json", revision=revision))
            weights_file = Path(hf_hub_download(str(pretrained_name_or_path), "model.safetensors", revision=revision))

        with config_file.open(encoding="utf-8") as f:
            hf_config = json.load(f)

        if not isinstance(hf_config, dict) or any(
            not isinstance(hf_config.get(key), dict) for key in ("input_features", "output_features")
        ):
            msg = "Pretrained ACT config requires input_features and output_features mappings."
            raise ValueError(msg)

        image_size = None
        dataset_stats: dict[str, dict[str, list[float] | str | tuple]] = {}
        for name, feature in {**hf_config["input_features"], **hf_config["output_features"]}.items():
            if not isinstance(name, str) or not name or not isinstance(feature, dict):
                msg = "Pretrained ACT features require non-empty names and mapping metadata."
                raise ValueError(msg)
            if (
                not isinstance(feature.get("shape"), (list, tuple))
                or not feature["shape"]
                or any(not isinstance(size, int) or isinstance(size, bool) or size <= 0 for size in feature["shape"])
            ):
                msg = f"Pretrained ACT feature {name!r} requires positive integer dimensions."
                raise ValueError(msg)
            shape = tuple(feature["shape"])
            ftype = FeatureType(feature["type"])
            if ftype is FeatureType.VISUAL and image_size is None:
                image_size = (shape[-2], shape[-1])
            dataset_stats[name] = {
                "name": name,
                "type": ftype,
                "shape": shape,
                # Placeholder normalization stats: overwritten below by the checkpoint's own
                # normalizer buffers once the real state dict is loaded.
                "mean": [0.0] * shape[0],
                "std": [1.0] * shape[0],
            }

        config = ACTConfig(
            input_features=[
                feature
                for feature in _features_from_stats(dataset_stats)
                if feature.ftype in {FeatureType.STATE, FeatureType.VISUAL}
            ],
            output_features=[
                feature for feature in _features_from_stats(dataset_stats) if feature.ftype is FeatureType.ACTION
            ],
            n_obs_steps=hf_config.get("n_obs_steps", 1),
            chunk_size=hf_config["chunk_size"],
            n_action_steps=hf_config["n_action_steps"],
            vision_backbone=hf_config["vision_backbone"],
            pretrained_backbone_weights=hf_config["pretrained_backbone_weights"],
            replace_final_stride_with_dilation=hf_config["replace_final_stride_with_dilation"],
            image_size=image_size or (384, 384),
            pre_norm=hf_config["pre_norm"],
            dim_model=hf_config["dim_model"],
            n_heads=hf_config["n_heads"],
            dim_feedforward=hf_config["dim_feedforward"],
            feedforward_activation=hf_config["feedforward_activation"],
            n_encoder_layers=hf_config["n_encoder_layers"],
            n_decoder_layers=hf_config["n_decoder_layers"],
            use_vae=hf_config["use_vae"],
            latent_dim=hf_config["latent_dim"],
            n_vae_encoder_layers=hf_config["n_vae_encoder_layers"],
            temporal_ensemble_coeff=hf_config["temporal_ensemble_coeff"],
            dropout=hf_config["dropout"],
            kl_weight=hf_config["kl_weight"],
            use_imagenet_stats=hf_config.get("use_imagenet_stats", True),
        )

        return config, weights_file

    def configure_model(self) -> None:
        """Materialize the model and processors once from the resolved config.

        Raises:
            ValueError: If the config no longer matches an initialized model.
            RuntimeError: If pretrained tensors contain unexpected keys.
        """
        if self.model is not None:
            if self._materialized_config is None or self.config != self._materialized_config:
                msg = "Resolved ACT config does not match the initialized model."
                raise ValueError(msg)
            return
        if self._config is None:
            return
        if not self.config.input_features or not self.config.output_features:
            return
        weights_file = self._weights_file
        self.tasks = list(self.config.tasks)
        self._n_action_steps = self.config.n_action_steps
        self._action_queue: deque[torch.Tensor] = deque(maxlen=self._n_action_steps)

        self.model = ACTModel(
            input_features={str(feature.name): feature for feature in self.config.input_features},
            output_features={str(feature.name): feature for feature in self.config.output_features},
            n_obs_steps=self.config.n_obs_steps,
            chunk_size=self.config.chunk_size,
            n_action_steps=self.config.n_action_steps,
            vision_backbone=self.config.vision_backbone,
            pretrained_backbone_weights=None,
            replace_final_stride_with_dilation=self.config.replace_final_stride_with_dilation,
            pre_norm=self.config.pre_norm,
            dim_model=self.config.dim_model,
            n_heads=self.config.n_heads,
            dim_feedforward=self.config.dim_feedforward,
            feedforward_activation=self.config.feedforward_activation,
            n_encoder_layers=self.config.n_encoder_layers,
            n_decoder_layers=self.config.n_decoder_layers,
            use_vae=self.config.use_vae,
            latent_dim=self.config.latent_dim,
            n_vae_encoder_layers=self.config.n_vae_encoder_layers,
            temporal_ensemble_coeff=self.config.temporal_ensemble_coeff,
            dropout=self.config.dropout,
            kl_weight=self.config.kl_weight,
            compile_model=self.compile_model,
            n_tasks=len(self.tasks) if weights_file is None else 0,
        )

        if self._backbone_weights is not None:
            backbone_weights = {
                key: value for key, value in self._backbone_weights.items() if not key.startswith("fc.")
            }
            self.model._model.backbone.load_state_dict(backbone_weights, strict=True)  # noqa: SLF001

        if weights_file is not None:
            original_sd = load_file(str(weights_file))
            image_feature_names = [
                str(feature.name) for feature in self.config.input_features if feature.ftype is FeatureType.VISUAL
            ]
            remapped_sd = _remap_lerobot_act_state_dict(original_sd, image_feature_names)

            missing, unexpected = self.model.load_state_dict(remapped_sd, strict=False)
            if unexpected:
                msg = f"Unexpected keys when loading pretrained ACT weights: {unexpected}"
                raise RuntimeError(msg)
            if missing:
                msg = f"Missing keys when loading pretrained ACT weights (kept randomly initialized): {missing}"
                logger.warning(msg)
            if self.tasks:
                self.model.enable_task_conditioning(len(self.tasks))
            self.config = _config_with_model_normalization(self.config, self.model)
        self._preprocessor = ACTPreprocessor(image_resolution=self.config.image_size, tasks=self.tasks)
        self.model.train(self.training)
        self._preprocessor.train(self.training)
        self._materialized_config = copy.deepcopy(self.config)
        self._backbone_weights = None
        self._weights_file = None

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Persist a complete config rather than deriving architecture from statistics.

        Raises:
            RuntimeError: If the policy is not initialized.
        """
        if self.model is None:
            msg = "Cannot save ACT before its feature contract is resolved."
            raise RuntimeError(msg)
        self.configure_model()
        checkpoint["policy_config_version"] = 1
        checkpoint["policy_config"] = self.config.to_dict()
        super().on_save_checkpoint(checkpoint)

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Keep a restored checkpoint's task mapping, including legacy unconditioned checkpoints.

        Raises:
            ValueError: If the checkpoint was trained on different tasks than the policy resolved.
            TypeError: If reconstruction metadata is missing or invalid.
        """
        if "policy_config" in checkpoint:
            if checkpoint.get("policy_config_version") != 1:
                msg = "Unsupported ACT policy_config_version."
                raise ValueError(msg)
            if not isinstance(checkpoint["policy_config"], Mapping):
                msg = "ACT checkpoint policy_config must be a mapping."
                raise TypeError(msg)
            config = ACTConfig.from_dict(checkpoint["policy_config"])
        else:
            config = _legacy_checkpoint_config(checkpoint)
        if not config.input_features or not config.output_features:
            msg = "ACT checkpoint must contain resolved input and output features."
            raise ValueError(msg)
        if self.model is not None:
            if sorted(self.tasks) != sorted(config.tasks):
                msg = f"Checkpoint was trained on tasks {config.tasks}, but this policy uses {self.tasks}."
                raise ValueError(msg)
            if _model_contract(self.config) != _model_contract(config):
                msg = "Checkpoint config does not match the initialized ACT policy."
                raise ValueError(msg)
        self.config = config
        self.tasks = list(config.tasks)
        self.hparams["tasks"] = list(config.tasks)
        self._weights_file = None
        self._backbone_weights = None
        if self.model is not None:
            self._materialized_config = copy.deepcopy(config)
        self.configure_model()
        if self.model is not None and isinstance(state_dict := checkpoint.get("state_dict"), Mapping):
            config = _config_with_checkpoint_normalization(config, self.model, state_dict)
            self.config = config
        self._preprocessor = ACTPreprocessor(image_resolution=config.image_size, tasks=self.tasks)
        self._materialized_config = copy.deepcopy(config)
        super().on_load_checkpoint(checkpoint)

    def setup(self, stage: str) -> None:
        """Set up the policy from datamodule if not already initialized.

        This method is called by Lightning before fit/validate/test/predict.
        It resolves tasks from the training dataset and initializes the model
        or adds task conditioning to an eagerly initialized model.

        Args:
            stage: The stage of training ('fit', 'validate', 'test', or 'predict')

        Raises:
            TypeError: If the train_dataset is not a physicalai.data.Dataset.
            ValueError: If the ordered dataset feature contract differs from the config.
        """
        if stage not in {"fit", "validate"}:
            return

        datamodule = self.trainer.datamodule  # type: ignore[union-attr]
        train_dataset = datamodule.train_dataset

        # Get the underlying LeRobot dataset - handle both data formats
        if not isinstance(train_dataset, Dataset):
            msg = f"Expected train_dataset to be physicalai.data.Dataset, got {type(train_dataset)}."
            raise TypeError(msg)

        input_features = list(train_dataset.observation_features.values())
        output_features = list(train_dataset.action_features.values())
        for configured, observed in (
            (self.config.input_features if self._config is not None else self.input_features, input_features),
            (self.config.output_features if self._config is not None else self.output_features, output_features),
        ):
            if configured and _feature_contract(configured) != _feature_contract(observed):
                msg = "Configured ACT features do not match the training dataset features."
                raise ValueError(msg)
        if self.hparams.get("tasks") is None:
            tasks = list(train_dataset.tasks)
            self.tasks = tasks if len(tasks) > 1 else []
            self.hparams["tasks"] = list(self.tasks)
        if self.model is None:
            self.config = self._resolve_config(
                self.input_features if self.input_features is not None else input_features,
                self.output_features if self.output_features is not None else output_features,
            )
        elif self.tasks != self.config.tasks:
            self.model.enable_task_conditioning(len(self.tasks))
            self.config = replace(self.config, tasks=self.tasks)
            self._materialized_config = copy.deepcopy(self.config)
            self._preprocessor = ACTPreprocessor(image_resolution=self.config.image_size, tasks=self.tasks)
        self._resolve_backbone_weights()
        reformat_dataset_to_match_policy(self, datamodule)

    @property
    def action_delta_indices(self) -> list[int]:
        """Action target offsets, available before lazy model materialization.

        Returns:
            The full prediction horizon rather than the execution horizon.
        """
        chunk_size = self.config.chunk_size if self._config is not None else self._chunk_size
        return list(range(chunk_size))

    def predict_action_chunk(self, batch: Observation) -> torch.Tensor:
        """Predict a chunk of actions from observation.

        Implements the abstract method from Policy base class.
        Returns the full action chunk predicted by the model.

        Args:
            batch: Input batch of observations.

        Returns:
            Action chunk tensor from the model.

        Raises:
            RuntimeError: If the ACT model is not initialized.
        """
        # Move batch to device (observations from gym are on CPU)
        inference_batch = batch.to(self.device).to_dict()
        if self.model is None or self._preprocessor is None:
            msg = "ACT model is not initialized."
            raise RuntimeError(msg)
        return self.model.predict_action_chunk(self._preprocessor(inference_batch))

    # select_action() is inherited from Policy base class - uses queue with predict_action_chunk()

    def forward(self, batch: Observation) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Perform forward pass of the ACT policy.

        The return value depends on the model's training mode:
        - In training mode: Returns (loss, loss_dict) from the model's forward method
        - In evaluation mode: Returns action chunk predictions via predict_action_chunk

        Args:
            batch (Observation): Input batch of observations

        Returns:
            torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor | float]]: In training mode, returns
                tuple of (loss, loss_dict). In eval mode, returns action chunk tensor.

        Raises:
            RuntimeError: If the ACT model is not initialized.
        """
        if self.training:
            # During training, return loss information for backpropagation
            if self.model is None or self._preprocessor is None:
                msg = "ACT model is not initialized."
                raise RuntimeError(msg)
            processed_batch = self._preprocessor(batch.to_dict())
            return self.model(processed_batch)

        # During evaluation, return action chunk predictions
        return self.predict_action_chunk(batch)

    def compute_val_loss(self, batch: Observation) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Compute validation loss on a batch.

        Delegates to the model's ``compute_val_loss`` without toggling
        train mode (avoiding dropout noise in the validation metric).

        Args:
            batch: Observation batch (must contain ground-truth actions).

        Returns:
            Tuple of (loss tensor, loss dict).

        Raises:
            RuntimeError: If the model is not initialized.
        """
        if self.model is None or self._preprocessor is None:
            msg = "ACT model is not initialized."
            raise RuntimeError(msg)
        processed_batch = self._preprocessor(batch.to_dict())
        return self.model.compute_val_loss(processed_batch)

    def training_step(self, batch: Observation, batch_idx: int) -> dict[str, torch.Tensor]:
        """Training step for the policy.

        Args:
            batch (Observation): The training batch.
            batch_idx (int): Index of the current batch.

        Returns:
            Dict[str, torch.Tensor]: Dictionary containing the loss.

        Raises:
            RuntimeError: If the ACT model is not initialized.
        """
        del batch_idx
        if self.model is None:
            msg = "ACT model is not initialized."
            raise RuntimeError(msg)
        loss, loss_dict = self.forward(batch)  # noqa: RUF059
        self.log("train/loss", loss, prog_bar=True)
        return {"loss": loss}

    def configure_optimizers(self) -> dict[str, Any]:
        """Configure optimizer.

        Returns:
            Optimizer configuration dict.
        """
        backbone_params = []
        other_params = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if ".backbone." in name:
                backbone_params.append(param)
            else:
                other_params.append(param)

        param_groups: list[dict[str, Any]] = [
            {"params": other_params, "lr": self.optimizer_lr},
        ]
        if backbone_params:
            param_groups.append(
                {"params": backbone_params, "lr": self.optimizer_lr_backbone},
            )

        optimizer = build_adamw_auto_precision(
            param_groups,
            weight_decay=self.optimizer_weight_decay,
        )

        return {
            "optimizer": optimizer,
        }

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

    def test_step(self, batch: Gym, batch_idx: int) -> dict[str, float]:
        """Test step.

        Runs gym-based testing via rollout evaluation. The DataModule's test_dataloader
        returns Gym environment instances directly.

        Args:
            batch: Gym environment to evaluate.
            batch_idx: Index of the batch.

        Returns:
            Metrics dict from gym rollout.
        """
        return self.evaluate_gym(batch, batch_idx, stage="test")

    def reset(self) -> None:
        """Reset the policy state for a new episode.

        Clears internal state like action queues or observation history.
        For ACT, this also delegates to the model's reset method if available.
        """
        super().reset()  # Clear action queue
        if self.model is None:
            return
        if hasattr(self.model, "reset") and callable(self.model.reset):
            self.model.reset()

    @staticmethod
    def get_supported_export_backends() -> list[str | ExportBackend]:
        """Get a list of export backends supported by policy.

        This method returns a list of supported export backends as strings.

        Returns:
            list[str | ExportBackend]: A list of supported export backends.
        """
        return [
            ExportBackend.TORCH,
            ExportBackend.OPENVINO,
            ExportBackend.ONNX,
            ExportBackend.EXECUTORCH,
        ]

    @property
    def inputs_schema(self) -> list[InferenceFeature] | None:
        """Describe the policy's expected model inputs for export tracing.

        Returns:
            A list with a ``state`` feature, one or more image features keyed by
            ``images`` (single camera) or ``images.<name>`` (multi-camera), and a
            ``task_index`` feature for a multi-task policy. Returns
            ``None`` if the underlying model has not been initialized yet.

        Raises:
            RuntimeError: If the robot state or image feature shape is not defined.
        """
        if self.model is None:
            return None

        state_feature = self.model._config.robot_state_feature  # noqa: SLF001
        if state_feature is None or state_feature.shape is None:
            msg = "Robot state feature is not defined in the model configuration."
            raise RuntimeError(msg)

        schema: list[InferenceFeature] = [
            InferenceFeature(
                ftype=InferenceFeatureType.STATE,
                shape=tuple(state_feature.shape),
                name=STATE,
                dtype=InferenceFeatureDtype.FLOAT32,
            ),
        ]

        image_features = self.model._config.image_features  # noqa: SLF001
        if len(image_features) == 1:
            visual_feature = next(iter(image_features.values()))
            if visual_feature.shape is None:
                msg = "Image feature shape is not defined in the model configuration."
                raise RuntimeError(msg)
            schema.append(
                InferenceFeature(
                    ftype=InferenceFeatureType.VISUAL,
                    shape=tuple(visual_feature.shape),
                    name=IMAGES,
                    dtype=InferenceFeatureDtype.FLOAT32,
                ),
            )
        else:
            for key, visual_feature in image_features.items():
                if visual_feature.shape is None:
                    msg = f"Image feature shape for '{key}' is not defined in the model configuration."
                    raise RuntimeError(msg)
                schema.append(
                    InferenceFeature(
                        ftype=InferenceFeatureType.VISUAL,
                        shape=tuple(visual_feature.shape),
                        name=f"{IMAGES}.{key}",
                        dtype=InferenceFeatureDtype.FLOAT32,
                    ),
                )

        if self.tasks:
            schema.append(
                InferenceFeature(
                    ftype=InferenceFeatureType.COMMON,
                    shape=(1,),
                    name=TASK_INDEX,
                    dtype=InferenceFeatureDtype.INT64,
                ),
            )

        return schema

    @property
    def outputs_schema(self) -> list[InferenceFeature] | None:
        """Describe the policy's model output for export.

        Returns:
            A list with a single ``action`` feature of shape
            ``(chunk_size, *action_feature.shape)``. Returns ``None`` if the
            underlying model has not been initialized yet.

        Raises:
            RuntimeError: If the action feature shape is not defined.
        """
        if self.model is None:
            return None

        action_feature = self.model._config.action_feature  # noqa: SLF001
        if action_feature is None or action_feature.shape is None:
            msg = "Action feature is not defined in the model configuration."
            raise RuntimeError(msg)

        return [
            InferenceFeature(
                ftype=InferenceFeatureType.ACTION,
                shape=(self.config.chunk_size, *tuple(action_feature.shape)),
                name=ACTION,
                dtype=InferenceFeatureDtype.FLOAT32,
            ),
        ]

    @property
    def extra_export_args(self) -> dict[str, ExportParameters]:
        """Additional export arguments for model conversion.

        Returns:
            dict[str, ExportParameters]: A dictionary mapping format names to their export parameters.
        """
        chunk_size = self._config.chunk_size if self._config is not None else self._config_settings["chunk_size"]
        n_action_steps = (
            self._config.n_action_steps if self._config is not None else self._config_settings["n_action_steps"]
        )
        image_size = self._config.image_size if self._config is not None else self._config_settings["image_size"]
        postproc_specs = []
        if chunk_size != n_action_steps:
            postproc_specs.append(
                ComponentSpec(
                    type="action_chunk_trimmer",
                    n_action_steps=n_action_steps,
                ),
            )

        preproc_specs = [
            # Resize float pixels like training, avoiding OpenCV's uint8 interpolation rounding.
            ComponentSpec(type="to_float_tensor"),
            ComponentSpec(
                type="resize",
                image_resolution=image_size,
                mode="letterbox",
            ),
        ]
        torch_preproc_specs = [ComponentSpec(type="to_float_tensor")]
        if self.tasks:
            task_spec = ComponentSpec(type="task_index", tasks=list(self.tasks))
            preproc_specs.append(task_spec)
            torch_preproc_specs.append(task_spec)

        extra_args: dict[str, ExportParameters] = {}
        output_names = [feature.name for feature in (self.outputs_schema or [])]
        extra_args["onnx"] = ONNXExportParameters(
            exporter_kwargs={
                "output_names": output_names,
            },
            preprocessors_specs=preproc_specs,
            postprocessors_specs=postproc_specs,
        )
        extra_args["openvino"] = OpenVINOExportParameters(
            outputs=output_names,
            export_tokenizer=False,
            compress_to_fp16=False,
            exporter_kwargs={},
            preprocessors_specs=preproc_specs,
            postprocessors_specs=postproc_specs,
        )
        extra_args["executorch"] = ExecuTorchExportParameters(
            preprocessors_specs=preproc_specs,
            postprocessors_specs=postproc_specs,
        )
        extra_args["torch"] = TorchExportParameters(
            preprocessors_specs=torch_preproc_specs,
            postprocessors_specs=postproc_specs,
        )

        return extra_args


def _features_from_stats(stats: Mapping[str, Any]) -> list[Feature]:
    """Translate legacy feature metadata without changing its iteration order.

    Returns:
        Ordered features including their normalization metadata.
    """
    return [
        Feature(
            name=stat["name"],
            ftype=FeatureType(stat["type"]),
            shape=tuple(stat["shape"]),
            normalization_data=NormalizationParameters(mean=stat.get("mean"), std=stat.get("std")),
        )
        for stat in stats.values()
    ]


def _feature_contract(features: list[Feature]) -> list[tuple[str | None, FeatureType | None, tuple[int, ...] | None]]:
    """Return ordered feature identity, excluding normalization values.

    Returns:
        Ordered canonical feature names, types, and shapes.
    """
    return [(_canonical_feature_name(feature), feature.ftype, feature.shape) for feature in features]


def _canonical_feature_name(feature: Feature) -> str | None:
    """Strip LeRobot column prefixes the same way the LeRobot dataset adapter does.

    Returns:
        The feature name without ``observation.`` and, for cameras, ``images.``/``image.`` prefixes.
    """
    if feature.name is None:
        return None
    name = str(feature.name).removeprefix("observation.")
    if feature.ftype is FeatureType.VISUAL:
        name = name.removeprefix("images.").removeprefix("image.")
    return name


def _config_with_model_normalization(config: ACTConfig, model: ACTModel) -> ACTConfig:
    """Store the loaded model's actual mean/std buffers in its feature config.

    Returns:
        Config with normalization metadata copied from the model.
    """
    visual_features = [feature for feature in config.input_features if feature.ftype is FeatureType.VISUAL]
    input_features = []
    for feature in config.input_features:
        if feature.ftype is FeatureType.STATE:
            key = STATE
        elif feature.ftype is FeatureType.VISUAL:
            key = IMAGES if len(visual_features) == 1 else str(feature.name)
        else:
            input_features.append(feature)
            continue
        input_features.append(_feature_from_normalizer(feature, key, model._input_normalizer))  # noqa: SLF001

    action_feature = config.output_features[0]
    output_feature = _feature_from_normalizer(action_feature, ACTION, model._output_denormalizer)  # noqa: SLF001
    return replace(config, input_features=input_features, output_features=[output_feature])


def _config_with_checkpoint_normalization(
    config: ACTConfig,
    model: ACTModel,
    state_dict: Mapping[str, torch.Tensor],
) -> ACTConfig:
    """Replace saved feature statistics that disagree with the checkpoint's normalizer tensors.

    Legacy checkpoints saved pre-ImageNet or placeholder statistics next to the tensors actually used.

    Returns:
        Config whose normalization matches the checkpoint tensors.
    """
    prefixes = ("model._input_normalizer.", "model._output_denormalizer.")
    normalizer_state = {
        key.removeprefix("model."): value for key, value in state_dict.items() if key.startswith(prefixes)
    }
    if not normalizer_state:
        return config
    model.load_state_dict(normalizer_state, strict=False)
    loaded = _config_with_model_normalization(config, model)
    return replace(
        config,
        input_features=list(
            itertools.starmap(_closest_feature, zip(config.input_features, loaded.input_features, strict=True)),
        ),
        output_features=list(
            itertools.starmap(_closest_feature, zip(config.output_features, loaded.output_features, strict=True)),
        ),
    )


def _closest_feature(saved: Feature, actual: Feature) -> Feature:
    """Keep saved statistics unless they differ from the tensors beyond float32 rounding.

    Returns:
        ``saved`` when its mean/std match ``actual``, otherwise ``actual``.
    """
    saved_norm, actual_norm = saved.normalization_data, actual.normalization_data
    if saved_norm is None or actual_norm is None:
        return actual
    for saved_values, actual_values in ((saved_norm.mean, actual_norm.mean), (saved_norm.std, actual_norm.std)):
        if saved_values is None or actual_values is None:
            return actual
        saved_tensor = torch.as_tensor(saved_values, dtype=torch.float32).reshape(-1)
        actual_tensor = torch.as_tensor(actual_values, dtype=torch.float32).reshape(-1)
        if saved_tensor.shape != actual_tensor.shape or not torch.allclose(saved_tensor, actual_tensor):
            return actual
    return saved


def _feature_from_normalizer(feature: Feature, key: str, normalizer: Any) -> Feature:  # noqa: ANN401
    """Copy the normalizer's concrete buffers into the feature metadata.

    Returns:
        The feature with normalization values read from the model.

    Raises:
        RuntimeError: If the normalizer lacks mean or standard deviation buffers.
    """
    buffers = normalizer.buffers_lookup.get(key)
    if buffers is None or "mean" not in buffers or "std" not in buffers:
        msg = f"ACT normalizer is missing mean/std buffers for feature {feature.name!r}."
        raise RuntimeError(msg)
    mask = buffers["mask"].detach().cpu().reshape(-1).tolist() if "mask" in buffers else None
    normalization = NormalizationParameters(
        mean=buffers["mean"].detach().cpu().reshape(-1).tolist(),
        std=buffers["std"].detach().cpu().reshape(-1).tolist(),
        mask=mask,
    )
    return replace(feature, normalization_data=normalization)


def _model_contract(config: ACTConfig) -> ACTConfig:
    """Separate reconstruction identity from statistics and task ordering.

    Returns:
        A config suitable for comparing initialized architecture contracts.
    """
    return replace(
        config,
        input_features=[replace(feature, normalization_data=None) for feature in config.input_features],
        output_features=[replace(feature, normalization_data=None) for feature in config.output_features],
        tasks=sorted(config.tasks),
    )


def _with_feature_imagenet_stats(features: list[Feature]) -> list[Feature]:
    """Apply the existing ACT ImageNet normalization choice to explicit features.

    Returns:
        Features with ImageNet statistics attached to RGB cameras.
    """
    return [
        replace(
            feature,
            normalization_data=NormalizationParameters(mean=list(_IMAGENET_MEAN), std=list(_IMAGENET_STD)),
        )
        if feature.ftype is FeatureType.VISUAL and feature.shape is not None and feature.shape[0] == _RGB_CHANNELS
        else feature
        for feature in features
    ]


def _legacy_checkpoint_config(checkpoint: Mapping[str, Any]) -> ACTConfig:
    """Convert historical config and stats to the versioned policy contract.

    Returns:
        The complete config reconstructed from legacy metadata.

    Raises:
        TypeError: If feature reconstruction metadata is missing.
    """
    hparams = checkpoint.get("hyper_parameters")
    if not isinstance(hparams, Mapping):
        msg = "Legacy ACT checkpoint is missing hyper_parameters."
        raise TypeError(msg)
    config_data = hparams.get("config")
    if not isinstance(config_data, Mapping):
        config_data = {
            field.name: hparams[field.name]
            for field in fields(ACTModelConfig)
            if field.name in hparams and field.name not in {"input_features", "output_features"}
        }
    legacy = ACTModelConfig.from_dict(config_data)
    stats = hparams.get("dataset_stats")
    if not isinstance(stats, Mapping) or not stats:
        msg = "Legacy ACT checkpoint is missing dataset_stats required to reconstruct its features."
        raise TypeError(msg)
    features = _features_from_stats(stats)
    values = {
        field.name: getattr(legacy, field.name)
        for field in fields(ACTConfig)
        if field.name not in {"input_features", "output_features", "tasks"}
    }
    tasks = list(hparams.get("tasks") or [])
    return ACTConfig(
        **values,
        input_features=[feature for feature in features if feature.ftype in {FeatureType.STATE, FeatureType.VISUAL}],
        output_features=[feature for feature in features if feature.ftype is FeatureType.ACTION],
        tasks=tasks if len(tasks) > 1 else [],
    )


_RGB_CHANNELS = 3
_IMAGENET_MEAN: list[float] = [0.485, 0.456, 0.406]
_IMAGENET_STD: list[float] = [0.229, 0.224, 0.225]

# LeRobot's checkpoint state dict uses a flat "model."/"normalize_inputs."/"normalize_targets."/
# "unnormalize_outputs." prefix scheme, while physicalai's ACTModel nests the core network under
# "_model." and splits normalization buffers into "_input_normalizer"/"_output_denormalizer" modules.
_LEROBOT_ACT_PREFIX_MAP = {
    "model.": "_model.",
    "normalize_targets.buffer_action": "_input_normalizer.buffer_action",
    "normalize_inputs.buffer_observation_state": "_input_normalizer.buffer_state",
    "unnormalize_outputs.buffer_action": "_output_denormalizer.buffer_action",
}


def _remap_lerobot_act_state_dict(
    state_dict: dict[str, torch.Tensor],
    image_feature_names: list[str],
) -> dict[str, torch.Tensor]:
    """Remap a LeRobot ``ACTPolicy`` checkpoint state dict to physicalai's native ``ACT`` key names.

    Args:
        state_dict: State dict as loaded from a LeRobot ``model.safetensors`` checkpoint.
        image_feature_names: Names of the camera/image input features declared in the checkpoint's
            ``config.json`` (e.g. ``["observation.images.top"]``), used to remap per-camera
            normalizer buffers. Single-camera checkpoints use the generic ``images`` buffer name;
            multi-camera checkpoints key the buffer by feature name, matching ``ACTModel``'s layout.

    Returns:
        A new state dict with keys renamed to match physicalai's native ``ACTModel``/normalizer layout.
    """
    single_camera = len(image_feature_names) == 1
    remapped: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        new_key = key
        for old_prefix, new_prefix in _LEROBOT_ACT_PREFIX_MAP.items():
            if key.startswith(old_prefix):
                new_key = new_prefix + key[len(old_prefix) :]
                break
        else:
            image_prefix = "normalize_inputs.buffer_observation_images_"
            if key.startswith(image_prefix):
                suffix = key.split(".")[-1]
                image_key = f"buffer_{IMAGES}" if single_camera else key[len("normalize_inputs.") : -len(f".{suffix}")]
                new_key = f"_input_normalizer.{image_key}.{suffix}"
        remapped[new_key] = value
    return remapped
