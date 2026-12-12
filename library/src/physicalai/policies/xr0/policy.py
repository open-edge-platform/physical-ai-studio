# Copyright (C) 2026 Xiaomi Corporation.

# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""XR0 Policy - Lightning wrapper for training and inference."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal, cast

import torch
from physicalai.inference.data import InferenceFeature, InferenceFeatureDtype, InferenceFeatureType
from physicalai.inference.manifest import ComponentSpec

from physicalai.data.dataset import Dataset
from physicalai.data.observation import ACTION, IMAGES, STATE, TASK, Feature, FeatureType, NormalizationParameters
from physicalai.export import ExportablePolicyMixin, ExportBackend
from physicalai.export.backends import ExportParameters, OpenVINOExportParameters, TorchExportParameters
from physicalai.policies.base import Policy
from physicalai.train.optimizers import build_adamw_auto_precision
from physicalai.train.schedulers import cosine_decay_with_warmup_scheduler
from physicalai.train.utils import reformat_dataset_to_match_policy

from .config import XR0Config
from .model import XR0Model
from .preprocessor import make_xr0_preprocessors
from .pretrained_utils import (
    compute_action_chunk_stats,
    extract_xr0_dataset_stats,
    load_xr0_pretrained_weights,
    resolve_pretrained_path,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from os import PathLike
    from pathlib import Path

    from physicalai.data import Observation
    from physicalai.export.backends import ExecuTorchDelegate

    from .preprocessor import XR0Postprocessor, XR0Preprocessor

logger = logging.getLogger(__name__)

_DTYPES: dict[str, torch.dtype] = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def _build_optimizer(config: XR0Config, param_groups: list[dict[str, Any]]) -> torch.optim.Optimizer:
    """Build the AdamW variant selected by ``config.optimizer_type``.

    torchao's low-bit variants hold the Adam moments in int4/int8 blocks of 128
    elements, cutting optimizer memory roughly 4x/2x versus fp32 moments.
    Parameters whose element count is not a multiple of the block size keep
    plain fp32 moments.

    The stochastic rounding of the bf16 parameter update is also enabled when
    the weights are bf16 to prevent gradient update uderflow.

    Args:
        config: Policy config supplying the optimizer hyperparameters.
        param_groups: Parameter groups carrying their weight-decay overrides.

    Returns:
        The configured optimizer. Falls back to :class:`torch.optim.AdamW` with a
        warning when a low-bit optimizer is requested but torchao is missing.
    """
    if config.optimizer_type != "adamw":
        # Import torchao lazily to keep installs without a hardware extra working.
        try:
            from torchao.optim import AdamW4bit, AdamW8bit  # noqa: PLC0415  # pyrefly: ignore[missing-import]
        except ImportError:
            logger.warning(
                "optimizer_type=%r requires the 'torchao' package, which is not installed; "
                "falling back to torch.optim.AdamW (fp32 moments: more optimizer memory, "
                "no bf16 stochastic rounding). Install torchao with the appropriate hardware extra "
                "(`cpu`, `cu132`, or `xpu`) or set optimizer_type='adamw'.",
                config.optimizer_type,
            )
        else:
            # Explicit mapping rather than getattr(): no dynamic attribute lookup.
            optimizer_cls = AdamW4bit if config.optimizer_type == "adamw4bit" else AdamW8bit
            return optimizer_cls(
                param_groups,
                lr=config.optimizer_lr,
                betas=config.optimizer_betas,
                eps=config.optimizer_eps,
                bf16_stochastic_round=config.dtype == "bfloat16",
            )

    return build_adamw_auto_precision(
        param_groups,
        lr=config.optimizer_lr,
        betas=config.optimizer_betas,
        eps=config.optimizer_eps,
    )


class XR0ExportablePolicyMixin(ExportablePolicyMixin):
    """Export mixin that owns the XR0 self-contained OpenVINO baking.

    Encapsulates every XR0-specific export step so the base
    :class:`~physicalai.export.ExportablePolicyMixin` needs no policy-declared
    export hooks: :meth:`to_openvino` bakes the fixed vision geometry and the
    OpenVINO-friendly RMSNorm into the model in place before delegating to the
    base tracing pipeline.
    """

    config: XR0Config
    model: XR0Model | None  # type: ignore[assignment]
    _preprocessor: XR0Preprocessor | None  # type: ignore[assignment]

    def to_openvino(
        self,
        output_path: PathLike | str,
        input_sample: dict[str, torch.Tensor] | None = None,
        **export_kwargs: dict,
    ) -> None:
        """Bake the self-contained export graph, then run the base OpenVINO export.

        Args:
            output_path: Directory or file path where the OpenVINO model is saved.
            input_sample: Optional sample input for tracing; falls back to
                :meth:`_get_default_export_input_sample` when ``None``.
            **export_kwargs: Additional keyword arguments forwarded to the OpenVINO
                conversion process.
        """
        self._bake_ingraph_export()
        super().to_openvino(
            output_path,
            input_sample,
            **export_kwargs,
        )

    def to_executorch(
        self,
        output_path: PathLike | str,
        input_sample: dict[str, torch.Tensor] | None = None,
        *,
        delegate: ExecuTorchDelegate | None = None,
        delegate_config: dict[str, Any] | None = None,
        **export_kwargs: dict,
    ) -> Path:
        """Bake the self-contained export graph, then run the base ExecuTorch export.

        Args:
            output_path: Directory or file path where the ``.pte`` model is saved.
            input_sample: Optional sample input for tracing; falls back to
                :meth:`_get_default_export_input_sample` when ``None``.
            delegate: ExecuTorch delegate backend (see the base method).
            delegate_config: Optional delegate-specific configuration.
            **export_kwargs: Additional keyword arguments forwarded to ``torch.export.export``.

        Returns:
            Path to the exported ``.pte`` model file.
        """
        self._bake_ingraph_export()
        return super().to_executorch(
            output_path,
            input_sample,
            delegate=delegate,
            delegate_config=delegate_config,
            **export_kwargs,
        )

    def prepare_ingraph_export(self, processed: dict[str, torch.Tensor]) -> None:
        """Bake the fixed image geometry into the VLM for a self-contained export.

        Args:
            processed: A preprocessor output dict containing ``image_grid_thw``.

        Raises:
            ValueError: If the model is not initialized.
        """
        if self.model is None:
            msg = "Model is not initialized"
            raise ValueError(msg)
        self.model.prepare_ingraph_export(
            cast("torch.LongTensor", processed["image_grid_thw"]),
        )

    def _build_padded_export_sample(self) -> dict[str, torch.Tensor]:
        """Preprocess the policy's sample input and right-pad it to the graph length.

        Returns:
            The padded ``processed`` dict (``input_ids``, ``attention_mask``,
            ``pixel_values``, ``image_grid_thw``, ``state``).

        Raises:
            ValueError: If the model/preprocessor are not initialized, or the
                sample prompt is longer than ``tokenizer_max_length``.
        """
        if self.model is None or self._preprocessor is None or self.sample_input is None:
            msg = "Model is not initialized"
            raise ValueError(msg)

        seq_len = self.config.tokenizer_max_length
        processed = self._preprocessor(self.sample_input)
        pad_id = self._preprocessor.processor.tokenizer.pad_token_id or 0
        cur_len = processed["input_ids"].shape[1]
        if cur_len > seq_len:
            msg = f"Sample prompt ({cur_len} tokens) exceeds tokenizer_max_length={seq_len}."
            raise ValueError(msg)
        pad = seq_len - cur_len
        if pad:
            processed["input_ids"] = torch.nn.functional.pad(processed["input_ids"], (0, pad), value=pad_id)
            processed["attention_mask"] = torch.nn.functional.pad(processed["attention_mask"], (0, pad), value=0)
        return processed

    def _bake_ingraph_export(self) -> None:
        """Bake the vision geometry and OpenVINO-friendly RMSNorm into the model.

        Invoked by :meth:`to_openvino` before tracing so the exported graph is
        self-contained.
        """
        if self.model is not None:
            self.model.export_state_passthrough = self.config.action_mode == "delta"
        self.prepare_ingraph_export(self._build_padded_export_sample())

    def _get_default_export_input_sample(self) -> dict[str, torch.Tensor]:
        """Return the traced input sample for the self-contained OpenVINO graph.

        Overrides the base helper: the exported graph consumes the *padded*
        preprocessor tensors and excludes ``image_grid_thw``. The token inputs
        are renamed to the sibling OpenVINO tokenizer's output ports
        (``tokenized_prompt`` / ``tokenized_prompt_mask``) so the traced graph
        exposes those names directly and no post-conversion input rename is
        required. :meth:`XR0Model.forward` aliases them back to ``input_ids`` /
        ``attention_mask`` for the model body.

        Returns:
            The padded traced-input dict, without ``image_grid_thw``.

        Raises:
            ValueError: If the preprocessor is not initialized.
        """
        from physicalai.data.constants import TOKENIZED_PROMPT, TOKENIZED_PROMPT_MASK  # noqa: PLC0415

        if self._preprocessor is None or self.sample_input is None:
            msg = "Preprocessor is not initialized"
            raise ValueError(msg)
        export_names = {"input_ids": TOKENIZED_PROMPT, "attention_mask": TOKENIZED_PROMPT_MASK}
        processed = self._build_padded_export_sample()
        return {
            export_names.get(name, name): tensor
            for name, tensor in processed.items()
            if name != "image_grid_thw" and isinstance(tensor, torch.Tensor)
        }


class XR0(XR0ExportablePolicyMixin, Policy):
    """XR0 Policy - Xiaomi's flow-matching VLA model.

    Lightning wrapper for training and inference with :class:`XR0Model`.

    Args:
        pretrained_name_or_path: Local path or HuggingFace repo id of a
            pretrained XR0 checkpoint, loaded into the model once it is built.
            Defaults to ``"XiaomiRobotics/Xiaomi-Robotics-0-Pretrain"``; pass
            ``None`` to train from random initialization.
        input_features: Optional explicit observation feature schema
            (``list[Feature]``). When omitted, it is traced back from the
            training dataset in :meth:`setup`. Must be given together with
            ``output_features``.
        output_features: Optional explicit action feature schema
            (``list[Feature]``). Must be given together with ``input_features``.
        vlm_model_id: HuggingFace id of the Qwen3-VL backbone.
        vlm_attn_implementation: Attention backend for the VLM.
        dtype: Model precision (``"bfloat16"``, ``"float16"`` or ``"float32"``).
        n_obs_steps: Number of observation steps. Unused: XR0 always conditions
            on the single current observation (``observation_delta_indices`` is
            fixed to ``None``); kept only for config parity with other policies.
        chunk_size: Number of action steps to predict.
        n_action_steps: Number of action steps to execute.
        max_state_dim: Padded state dimension.
        max_action_dim: Padded action dimension.
        state_len: Number of state tokens.
        dit_num_layers: DiT decoder layers.
        dit_hidden_size: DiT hidden width.
        dit_head_dim: DiT attention head dim.
        dit_kv_heads: DiT key/value heads.
        num_inference_steps: Euler integration steps for inference.
        flow_sampling: Training timestep distribution.
        local_window: Local-attention window for the action tokens.
        training_repeat: Per-sample training repeat factor.
        enable_freq: Add the frequency-domain loss term.
        prefix_mask_prob: Probability of masking a prefix token in training.
        async_train: Randomly condition on an action prefix in training.
        image_resolution: Target image resolution (unused placeholder kept for
            config parity; the Qwen3-VL processor performs area-based resizing).
        tokenizer_max_length: Maximum tokenizer length.
        image_key_view_map: Mapping from dataset image key to canonical XR0 view
            name (``"ego"``, ``"base"``, ``"wrist_left"`` or ``"wrist_right"``).
            Keys must match the flattened batch image keys (e.g.
            ``"images.top_camera"``). The prompt uses canonical view order.
        gradient_checkpointing: Enable gradient checkpointing.
        compile_model: Whether to use torch.compile.
        compile_mode: Torch compile mode.
        freeze_vision_encoder: Freeze the vision encoder.
        freeze_input_embeddings: Freeze the VLM token-embedding table (matches
            the original XR0 recipe; saves the embedding grads/optimizer state).
        normalize_state: Normalize the proprioceptive state with the dataset's
            per-dimension mean/std. Defaults to False (raw state), keeping
            existing raw-state checkpoints/exports unchanged; enable it for
            embodiments whose raw state is off the pretrained checkpoint's scale.
        action_mode: ``"absolute"`` (default) predicts the raw action;
            ``"delta"`` predicts ``action[t] - state`` and re-adds the state at
            inference, matching the pretrained flow head's delta prior.
        action_mean: Optional explicit per-timestep action mean
            (``(chunk_size, max_action_dim)``). Training computes it from the
            chunked dataset when omitted. Applies to both action modes.
        action_std: Per-timestep action std, same shape as ``action_mean``.
        action_stats_max_batches: Optional cap on training batches scanned for
            action stats. ``None`` scans the full training dataset.
        normalization_mode: Normalization method for state/action features.
        optimizer_type: AdamW implementation: ``"adamw8bit"`` (default),
            ``"adamw4bit"`` or ``"adamw"``. The low-bit variants need torchao.
        optimizer_lr: Learning rate.
        optimizer_betas: Adam beta coefficients.
        optimizer_eps: Optimizer epsilon.
        optimizer_weight_decay: Weight decay coefficient.
        optimizer_grad_clip_norm: Maximum gradient norm for clipping.
        scheduler_warmup_steps: Number of warmup steps.
        scheduler_decay_steps: Cosine decay horizon in steps (``None`` auto).
        scheduler_decay_lr: Final learning rate after decay.
        dataset_stats: Dataset stats for eager initialization.

    Example:
        Training:

        >>> policy = XR0(optimizer_lr=2.5e-5)
        >>> trainer = physicalai.train.Trainer(max_epochs=100)
        >>> trainer.fit(policy, datamodule)

        Fine-tuning from the pretrained LIBERO checkpoint:

        >>> policy = XR0(pretrained_name_or_path="XiaomiRobotics/Xiaomi-Robotics-0-LIBERO")
        >>> trainer.fit(policy, datamodule)
    """

    skip_pretrained_on_checkpoint_load = True

    def __init__(  # noqa: PLR0913
        self,
        pretrained_name_or_path: str | Path | None = "XiaomiRobotics/Xiaomi-Robotics-0-Pretrain",
        vlm_model_id: str = "Qwen/Qwen3-VL-4B-Instruct",
        vlm_attn_implementation: Literal["eager", "sdpa", "flash_attention_2"] = "sdpa",
        dtype: Literal["bfloat16", "float16", "float32"] = "float32",
        n_obs_steps: int = 1,
        chunk_size: int = 30,
        n_action_steps: int = 30,
        max_state_dim: int = 32,
        max_action_dim: int = 32,
        state_len: int = 1,
        *,
        input_features: list[Feature] | None = None,
        output_features: list[Feature] | None = None,
        dit_num_layers: int = 16,
        dit_hidden_size: int = 1024,
        dit_head_dim: int = 128,
        dit_kv_heads: int = 8,
        num_inference_steps: int = 5,
        flow_sampling: Literal["beta", "logit_normal", "uniform"] = "beta",
        local_window: int = 4,
        training_repeat: int = 4,
        enable_freq: bool = True,
        prefix_mask_prob: float = 0.5,
        async_train: bool = False,
        image_resolution: tuple[int, int] = (256, 256),
        tokenizer_max_length: int = 256,
        image_key_view_map: dict[str, str] | None = None,
        gradient_checkpointing: bool = True,
        compile_model: bool = False,
        compile_mode: str = "default",
        freeze_vision_encoder: bool = False,
        freeze_input_embeddings: bool = True,
        normalize_state: bool = False,
        augment_images: bool = False,
        action_mode: Literal["absolute", "delta"] = "absolute",
        action_mean: Sequence[float] | torch.Tensor | None = None,
        action_std: Sequence[float] | torch.Tensor | None = None,
        action_stats_max_batches: int | None = None,
        normalization_mode: Literal["MEAN_STD", "QUANTILES"] = "QUANTILES",
        optimizer_type: Literal["adamw", "adamw4bit", "adamw8bit"] = "adamw8bit",
        optimizer_lr: float = 1.0e-4,
        optimizer_betas: tuple[float, float] = (0.9, 0.95),
        optimizer_eps: float = 1e-8,
        optimizer_weight_decay: float = 0.1,
        optimizer_grad_clip_norm: float = 1.0,
        scheduler_warmup_steps: int = 2_000,
        scheduler_decay_steps: int | None = 30_000,
        scheduler_decay_lr: float = 5.0e-7,
        dataset_stats: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        """Initialize the XR0 policy.

        Raises:
            ValueError: If only one of ``input_features`` / ``output_features``
                is provided.
        """
        super().__init__(n_action_steps=n_action_steps)

        # Input/output features must be provided together (or both omitted and
        # traced back from the dataset in ``setup``), mirroring MolmoAct2.
        if bool(input_features) != bool(output_features):
            msg = f"Need both input and output features: input: {input_features} - output: {output_features}"
            raise ValueError(msg)

        self.config = XR0Config(
            vlm_model_id=vlm_model_id,
            vlm_attn_implementation=vlm_attn_implementation,
            dtype=dtype,
            n_obs_steps=n_obs_steps,
            chunk_size=chunk_size,
            n_action_steps=n_action_steps,
            max_state_dim=max_state_dim,
            max_action_dim=max_action_dim,
            state_len=state_len,
            input_features=input_features,
            output_features=output_features,
            dit_num_layers=dit_num_layers,
            dit_hidden_size=dit_hidden_size,
            dit_head_dim=dit_head_dim,
            dit_kv_heads=dit_kv_heads,
            num_inference_steps=num_inference_steps,
            flow_sampling=flow_sampling,
            local_window=local_window,
            training_repeat=training_repeat,
            enable_freq=enable_freq,
            prefix_mask_prob=prefix_mask_prob,
            async_train=async_train,
            image_resolution=image_resolution,
            tokenizer_max_length=tokenizer_max_length,
            image_key_view_map=image_key_view_map or {},
            gradient_checkpointing=gradient_checkpointing,
            compile_model=compile_model,
            compile_mode=compile_mode,
            freeze_vision_encoder=freeze_vision_encoder,
            freeze_input_embeddings=freeze_input_embeddings,
            normalize_state=normalize_state,
            action_mode=action_mode,
            normalization_mode=normalization_mode,
            optimizer_type=optimizer_type,
            optimizer_lr=optimizer_lr,
            optimizer_betas=optimizer_betas,
            optimizer_eps=optimizer_eps,
            optimizer_weight_decay=optimizer_weight_decay,
            optimizer_grad_clip_norm=optimizer_grad_clip_norm,
            scheduler_warmup_steps=scheduler_warmup_steps,
            scheduler_decay_steps=scheduler_decay_steps,
            scheduler_decay_lr=scheduler_decay_lr,
        )

        self.save_hyperparameters(ignore=["config", "compile_model", "pretrained_name_or_path"])
        self._set_hparam_keys()
        self.augment_images = augment_images
        self.action_stats_max_batches = action_stats_max_batches

        # Per-timestep action stats overriding the dataset-derived ones.
        # Stored as tensors for the preprocessors and mirrored into hparams as
        # plain lists so they round-trip through Lightning checkpoints.
        self._action_mean: torch.Tensor | None = (
            None if action_mean is None else torch.as_tensor(action_mean, dtype=torch.float32)
        )
        self._action_std: torch.Tensor | None = (
            None if action_std is None else torch.as_tensor(action_std, dtype=torch.float32)
        )
        if self._action_mean is not None and self._action_std is not None:
            self.hparams["action_mean"] = self._action_mean.tolist()
            self.hparams["action_std"] = self._action_std.tolist()

        self.model: XR0Model | None = None
        self._preprocessor: XR0Preprocessor | None = None
        self._postprocessor: XR0Postprocessor | None = None
        self._dataset_stats = dataset_stats
        self._input_features = input_features
        self._output_features = output_features

        # Resolve (download) the pretrained checkpoint now; load it into the
        # model once it is built (eager path here, or lazily in ``setup``).
        self._pretrained_path: Path | None = (
            resolve_pretrained_path(pretrained_name_or_path) if pretrained_name_or_path is not None else None
        )

        # When explicit input/output features are given without dataset stats,
        # derive the normalization stats from them so the model can be built
        # eagerly (no training dataset required).
        if dataset_stats is None and input_features is not None and output_features is not None:
            dataset_stats = self._features_to_stats(input_features, output_features)
            self._dataset_stats = dataset_stats

        # When a pretrained checkpoint is given without explicit dataset stats,
        # recover the action-normalization stats from the checkpoint so the
        # policy is usable for standalone inference (no training dataset).
        if dataset_stats is None and pretrained_name_or_path is not None:
            dataset_stats = extract_xr0_dataset_stats(pretrained_name_or_path, chunk_size=chunk_size)
            self._dataset_stats = dataset_stats

        if dataset_stats is not None:
            self._initialize_model()
            self._rebuild_preprocessors(dataset_stats)

    def _set_hparam_keys(self) -> None:
        """Sync top-level checkpoint hparams from the resolved policy config."""
        for key, value in self.config.__dict__.items():
            if key == "compile_model" or key not in self.hparams:
                continue
            self.hparams[key] = value
        self.hparams["config"] = self.config.to_dict()

    def _initialize_model(self) -> None:
        """Build the model from the config and load the pretrained weights, if any."""
        cfg = self.config
        self.model = XR0Model(
            vlm_model_id=cfg.vlm_model_id,
            vlm_attn_implementation=cfg.vlm_attn_implementation,
            state_shape=(cfg.state_len, cfg.max_state_dim),
            action_shape=(cfg.chunk_size, cfg.max_action_dim),
            dit_num_layers=cfg.dit_num_layers,
            dit_hidden_size=cfg.dit_hidden_size,
            dit_head_dim=cfg.dit_head_dim,
            dit_kv_heads=cfg.dit_kv_heads,
            num_steps=cfg.num_inference_steps,
            flow_sampling=cfg.flow_sampling,
            local_window=cfg.local_window,
            training_repeat=cfg.training_repeat,
            enable_freq=cfg.enable_freq,
            prefix_mask_prob=cfg.prefix_mask_prob,
            async_train=cfg.async_train,
            gradient_checkpointing=cfg.gradient_checkpointing,
            freeze_vision_encoder=cfg.freeze_vision_encoder,
            freeze_input_embeddings=cfg.freeze_input_embeddings,
            dtype=_DTYPES[cfg.dtype],
            compile_model=cfg.compile_model,
            compile_mode=cfg.compile_mode,
        )

        if self._pretrained_path is not None:
            self._load_pretrained_weights(self._pretrained_path)

    def _rebuild_preprocessors(self, dataset_stats: dict[str, dict[str, Any]]) -> None:
        """(Re)build the pre/post-processors from dataset stats, keeping model weights."""
        cfg = self.config
        self._preprocessor, self._postprocessor = make_xr0_preprocessors(
            max_state_dim=cfg.max_state_dim,
            max_action_dim=cfg.max_action_dim,
            stats=dataset_stats,
            chunk_size=cfg.chunk_size,
            state_len=cfg.state_len,
            processor_name=cfg.vlm_model_id,
            image_key_view_map=cfg.image_key_view_map,
            normalize_state=cfg.normalize_state,
            action_mode=cfg.action_mode,
            action_mean=self._action_mean,
            action_std=self._action_std,
        )
        self._dataset_stats = dataset_stats

        # When features were not provided (or traced from a dataset) yet,
        # reconstruct the typed schema from the stats dict so the export
        # ``inputs_schema`` / ``outputs_schema`` are feature-driven.
        if self._input_features is None or self._output_features is None:
            self._input_features, self._output_features = self._stats_to_features(dataset_stats)

    def _load_pretrained_weights(self, pretrained_path: Path) -> None:
        """Load remapped pretrained weights into ``self.model`` (non-strict).

        Raises:
            ValueError: If the model has not been built yet.
        """
        if self.model is None:
            msg = "Cannot load pretrained weights before the model is initialized"
            raise ValueError(msg)

        state_dict = load_xr0_pretrained_weights(pretrained_path)
        missing, unexpected = self.model.load_state_dict(state_dict, strict=False, assign=True)
        self.model.to(_DTYPES[self.config.dtype])

        if missing:
            msg = f"Missing keys when loading pretrained XR0 weights: {len(missing)} keys"
            logger.warning(msg)
            for key in missing[:10]:
                logger.warning("  - %s", key)
        if unexpected:
            msg = f"Unexpected keys when loading pretrained XR0 weights: {len(unexpected)} keys"
            logger.warning(msg)
            for key in unexpected[:10]:
                logger.warning("  - %s", key)

    def setup(self, stage: str) -> None:
        """Build the model from the datamodule statistics (lazy path).

        Raises:
            TypeError: If the train dataset is not a physicalai Dataset.
            ValueError: If the action feature is missing, not flat, or exceeds
                ``max_action_dim``.
        """
        datamodule = self.trainer.datamodule  # type: ignore[attr-defined]
        train_dataset = datamodule.train_dataset
        if not isinstance(train_dataset, Dataset):
            msg = f"Expected physicalai Dataset, got {type(train_dataset)}"
            raise TypeError(msg)

        # Trace the input/output feature schema back from the dataset when it
        # was not provided explicitly at construction time.
        if self._input_features is None or self._output_features is None:
            input_features, output_features = self._dataset_features(train_dataset)
            self._input_features = input_features
            self._output_features = output_features
            self.hparams["input_features"] = input_features
            self.hparams["output_features"] = output_features

        action_feature = train_dataset.action_features.get(ACTION)
        if action_feature is None or action_feature.shape is None or len(action_feature.shape) != 1:
            msg = "XR0 requires a flat action feature named 'action'"
            raise ValueError(msg)
        action_dim = int(action_feature.shape[0])
        if action_dim > self.config.max_action_dim:
            msg = f"action width {action_dim} exceeds max_action_dim={self.config.max_action_dim}"
            raise ValueError(msg)

        # Build the model first to utilise ``XR0Model.action_delta_indices``.
        if self.model is None:
            self._initialize_model()

        # Make each sample an action chunk of ``chunk_size`` steps. This must run
        # before the stats scan below: XR0 normalizes each chunk timestep with
        # its own mean/std, so the per-frame ``Dataset.stats``
        # cannot be used for actions.
        reformat_dataset_to_match_policy(self, datamodule)
        stats_dict = dict(train_dataset.stats)
        # Scan only when no per-timestep stats are known yet (new run or
        # fine-tuning). Stats from ``action_mean``/``action_std`` or a loaded
        # checkpoint are kept so resume/eval use the stats the weights saw.
        if self._action_mean is None or self._action_std is None:
            mean, std = compute_action_chunk_stats(
                datamodule,
                chunk_size=self.config.chunk_size,
                action_dim=action_dim,
                max_action_dim=self.config.max_action_dim,
                action_mode=self.config.action_mode,
                max_batches=self.action_stats_max_batches,
                setup_stage=None,
                device="cpu",
            )
            self._action_mean = torch.as_tensor(mean, dtype=torch.float32)
            self._action_std = torch.as_tensor(std, dtype=torch.float32)
        # Trim scanned or explicit (possibly ``max_action_dim``-padded) stats to
        # the real action width so padding never leaks into the stats.
        self._action_mean = self._action_mean[..., :action_dim]
        self._action_std = self._action_std[..., :action_dim]
        self.hparams["action_mean"] = self._action_mean.tolist()
        self.hparams["action_std"] = self._action_std.tolist()
        # Start from the dataset's action entry (min/max/quantiles + type/name/shape),
        # or from the feature metadata when the dataset has no action stats.
        action_stats = dict(stats_dict.get(ACTION) or self._feature_stat_entry(action_feature))
        # Replace mean/std with XR0's per-timestep chunk statistics.
        action_stats["mean"] = self._action_mean.tolist()
        action_stats["std"] = self._action_std.tolist()
        stats_dict[ACTION] = action_stats
        self.hparams["dataset_stats"] = stats_dict
        # Always (re)build from the datamodule stats: an eagerly built pretrained
        # model carries another embodiment's normalization (e.g. tiny delta std),
        # which would blow up the flow target when fine-tuning.
        self._rebuild_preprocessors(stats_dict)

        # The Qwen3-VL backbone is built via ``from_pretrained``, which returns an
        # eval-mode module, and Lightning does not implicitly flip module
        # train/eval state -- it only warns ("N module(s) in eval mode at the
        # start of training"). Put the whole model into train mode for fitting so
        # the backbone trains correctly and the warning does not fire. ``setup``
        # runs before Lightning's eval-mode check, so this also clears the warning.
        if stage == "fit" and self.model is not None:
            self.model.train()

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        """Restore the action stats the checkpointed weights were trained with.

        The pre/post-processor stat buffers are not part of ``state_dict``, and
        ``trainer.fit/validate/...(ckpt_path=...)`` runs ``setup`` (and its stats
        scan) before restoring the checkpoint. Reapply the saved stats here.
        """
        super().on_load_checkpoint(checkpoint)
        stats = checkpoint.get("hyper_parameters", {}).get("dataset_stats")
        if not stats or ACTION not in stats:
            return
        self._action_mean = torch.as_tensor(stats[ACTION]["mean"], dtype=torch.float32)
        self._action_std = torch.as_tensor(stats[ACTION]["std"], dtype=torch.float32)
        self.hparams["action_mean"] = self._action_mean.tolist()
        self.hparams["action_std"] = self._action_std.tolist()
        self.hparams["dataset_stats"] = stats
        if self.model is not None:
            self._rebuild_preprocessors(stats)

    def forward(self, batch: Observation) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        """Forward pass: training loss (train) or action chunk (eval).

        Returns:
            Loss tuple in training mode, or action tensor in eval mode.

        Raises:
            ValueError: If the model is not initialized.
        """
        if self.training:
            if self.model is None or self._preprocessor is None:
                msg = "Model is not initialized"
                raise ValueError(msg)
            processed = self._preprocessor(batch.to_dict(), augment_images=self.augment_images)
            return self.model(processed)
        return self.predict_action_chunk(batch)

    def compute_val_loss(self, batch: Observation) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Compute the validation loss.

        Returns:
            Tuple of (loss tensor, loss dict).

        Raises:
            ValueError: If the model is not initialized.
        """
        if self.model is None or self._preprocessor is None:
            msg = "Model is not initialized"
            raise ValueError(msg)
        processed = self._preprocessor(batch.to_dict())
        return self.model.compute_val_loss(processed)

    @torch.no_grad()
    def predict_action_chunk(self, batch: Observation) -> torch.Tensor:
        """Predict a chunk of actions from an observation.

        Returns:
            Denormalized action chunk tensor.

        Raises:
            ValueError: If the model is not initialized.
        """
        from physicalai.data.observation import ACTION, STATE  # noqa: PLC0415

        if self.model is None or self._preprocessor is None or self._postprocessor is None:
            msg = "Model is not initialized"
            raise ValueError(msg)
        observation = batch.to(self.device).to_dict()
        processed = self._preprocessor(observation)
        actions = self.model.predict_action_chunk(processed)
        return self._postprocessor({ACTION: actions, STATE: observation[STATE]})[ACTION]

    def training_step(self, batch: Observation, batch_idx: int) -> torch.Tensor:
        """Lightning training step.

        Returns:
            Training loss tensor.
        """
        del batch_idx
        loss, loss_dict = self(batch)
        self.log("train/loss", loss_dict["loss"], prog_bar=True)
        self.log("train/loss_mse", loss_dict["loss_mse"])
        self.log("train/loss_freq", loss_dict["loss_freq"])
        return loss

    def configure_optimizers(self) -> dict[str, Any]:
        """Configure the AdamW optimizer and cosine-decay-with-warmup scheduler.

        Returns:
            Dict with optimizer and lr_scheduler config.
        """
        no_decay = ("bias", "norm", "ln", "rotary_emb", "adaln")
        decay_params: list[torch.nn.Parameter] = []
        no_decay_params: list[torch.nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if any(token in name.lower() for token in no_decay):
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        optimizer = _build_optimizer(
            self.config,
            [
                {"params": decay_params, "weight_decay": self.config.optimizer_weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
        )

        num_training_steps = int(self.trainer.estimated_stepping_batches)
        num_decay_steps = self.config.scheduler_decay_steps
        if num_decay_steps is None:
            num_decay_steps = num_training_steps

        scheduler = cosine_decay_with_warmup_scheduler(
            optimizer,
            peak_lr=self.config.optimizer_lr,
            decay_lr=self.config.scheduler_decay_lr,
            num_warmup_steps=self.config.scheduler_warmup_steps,
            num_decay_steps=num_decay_steps,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def configure_gradient_clipping(
        self,
        optimizer: torch.optim.Optimizer,
        gradient_clip_val: float | None = None,
        gradient_clip_algorithm: str | None = None,
    ) -> None:
        """Configure gradient clipping from the policy config."""
        clip_val = gradient_clip_val if gradient_clip_val is not None else self.config.optimizer_grad_clip_norm
        if clip_val and clip_val > 0:
            self.clip_gradients(
                optimizer,
                gradient_clip_val=clip_val,
                gradient_clip_algorithm=gradient_clip_algorithm or "norm",
            )

    @staticmethod
    def get_supported_export_backends() -> list[str | ExportBackend]:
        """Get the list of export backends supported by the policy.

        Returns:
            list[str | ExportBackend]: The supported export backends.
        """
        return [ExportBackend.TORCH, ExportBackend.OPENVINO]

    @staticmethod
    def _coerce_dataset_feature(feature: Feature) -> Feature:
        """Return a defensive copy of a dataset feature for the schema.

        Returns:
            A new :class:`Feature` with copied normalization data and a concrete
            integer-tuple shape.
        """
        norm = feature.normalization_data
        copied_norm: NormalizationParameters | None = None
        if norm is not None:
            copied_norm = NormalizationParameters(
                mean=norm.mean,
                std=norm.std,
                min=norm.min,
                max=norm.max,
                q01=norm.q01,
                q99=norm.q99,
            )
        shape = tuple(int(dim) for dim in feature.shape) if feature.shape is not None else ()
        return Feature(
            name=str(feature.name),
            ftype=FeatureType(feature.ftype) if feature.ftype is not None else None,
            shape=shape,
            normalization_data=copied_norm,
        )

    @staticmethod
    def _dataset_features(train_dataset: Dataset) -> tuple[list[Feature], list[Feature]]:
        """Trace the input/output feature schema back from the dataset.

        Returns:
            A ``(input_features, output_features)`` tuple built from the
            dataset's observation and action features.
        """
        input_features = [XR0._coerce_dataset_feature(f) for f in train_dataset.observation_features.values()]
        output_features = [XR0._coerce_dataset_feature(f) for f in train_dataset.action_features.values()]
        return input_features, output_features

    @staticmethod
    def _feature_stat_entry(feature: Feature) -> dict[str, Any]:
        """Serialize one feature into a LeRobot-style stats dict entry.

        Returns:
            The per-feature stats entry (normalization values + metadata).
        """
        entry: dict[str, Any] = {}
        norm = feature.normalization_data
        if norm is not None:
            for stat in ("mean", "std", "min", "max", "q01", "q99"):
                value = getattr(norm, stat, None)
                if value is not None:
                    entry[stat] = value
        entry["type"] = feature.ftype.value if feature.ftype is not None else ""
        entry["name"] = feature.name if feature.name is not None else ""
        entry["shape"] = feature.shape if feature.shape is not None else ()
        return entry

    @staticmethod
    def _features_to_stats(
        input_features: list[Feature],
        output_features: list[Feature],
    ) -> dict[str, dict[str, Any]]:
        """Build the stats dict consumed by the preprocessor from typed features.

        Returns:
            A stats dict keyed like :attr:`Dataset.stats`
            (``observation.<name>`` for inputs, ``action`` for outputs).
        """
        stats: dict[str, dict[str, Any]] = {}
        for feature in input_features:
            stats[f"observation.{feature.name}"] = XR0._feature_stat_entry(feature)
        for feature in output_features:
            stats[str(feature.name)] = XR0._feature_stat_entry(feature)
        return stats

    @staticmethod
    def _stats_to_features(
        stats: dict[str, dict[str, Any]],
    ) -> tuple[list[Feature], list[Feature]]:
        """Reconstruct typed input/output features from a stats dict.

        Used when only a stats dict is available (e.g. a pretrained checkpoint),
        so :attr:`inputs_schema` / :attr:`outputs_schema` stay feature-driven.

        Returns:
            A ``(input_features, output_features)`` tuple.
        """
        input_features: list[Feature] = []
        output_features: list[Feature] = []
        for key, stat in stats.items():
            ftype_str = str(stat.get("type", ""))
            if str(FeatureType.ACTION) in ftype_str or ACTION in key:
                ftype = FeatureType.ACTION
            elif str(FeatureType.VISUAL) in ftype_str:
                ftype = FeatureType.VISUAL
            elif str(FeatureType.STATE) in ftype_str or STATE in key:
                ftype = FeatureType.STATE
            else:
                continue
            name = str(stat.get("name", key)).removeprefix("observation.")
            feature = Feature(
                name=name,
                ftype=ftype,
                shape=tuple(stat["shape"]) if stat.get("shape") else (),
                normalization_data=NormalizationParameters(
                    mean=stat.get("mean"),
                    std=stat.get("std"),
                    min=stat.get("min"),
                    max=stat.get("max"),
                    q01=stat.get("q01"),
                    q99=stat.get("q99"),
                ),
            )
            if ftype == FeatureType.ACTION:
                output_features.append(feature)
            else:
                input_features.append(feature)
        return input_features, output_features

    @property
    def input_features(self) -> list[Feature]:
        """Explicit observation feature schema.

        Returns:
            The list of input :class:`Feature` descriptors.

        Raises:
            ValueError: If the features have not been initialized yet.
        """
        if self._input_features is None:
            msg = "Model has not been initialized, no input features exist yet."
            raise ValueError(msg)
        return self._input_features

    @property
    def output_features(self) -> list[Feature]:
        """Explicit action feature schema.

        Returns:
            The list of output :class:`Feature` descriptors.

        Raises:
            ValueError: If the features have not been initialized yet.
        """
        if self._output_features is None:
            msg = "Model has not been initialized, no output features exist yet."
            raise ValueError(msg)
        return self._output_features

    @property
    def inputs_schema(self) -> list[InferenceFeature] | None:
        """Describe the policy's expected model inputs for export.

        Derived from :attr:`input_features` (traced back from the dataset when
        not provided explicitly at construction time).

        Returns:
            A list of feature descriptors covering the robot state, one image
            feature per camera view, and the language task. Returns ``None`` if
            the model or the input features have not been initialized yet.

        Raises:
            ValueError: If an input feature is missing a concrete shape.
        """
        if self.model is None or self._input_features is None:
            return None

        schema: list[InferenceFeature] = []
        for feature in self._input_features:
            if feature.ftype not in {FeatureType.STATE, FeatureType.VISUAL}:
                continue
            if feature.shape is None:
                msg = "input feature missing concrete shape for export"
                raise ValueError(msg)
            if feature.ftype == FeatureType.STATE:
                schema.append(
                    InferenceFeature(
                        ftype=InferenceFeatureType.STATE,
                        shape=tuple(feature.shape),
                        name=STATE,
                        dtype=InferenceFeatureDtype.FLOAT32,
                    ),
                )
            else:
                feature_name = str(feature.name or "").removeprefix("observation.").removeprefix(f"{IMAGES}.")
                schema.append(
                    InferenceFeature(
                        ftype=InferenceFeatureType.VISUAL,
                        shape=tuple(feature.shape),
                        name=f"{IMAGES}.{feature_name}",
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

        return schema

    @property
    def outputs_schema(self) -> list[InferenceFeature] | None:
        """Describe the policy's model output for export.

        Derived from :attr:`output_features`. Returns ``None`` if the model or
        the output features have not been initialized yet.

        Returns:
            A list with a single ``action`` feature of shape
            ``(chunk_size, *action_dim)``, where ``action_dim`` comes from the
            action feature.

        Raises:
            ValueError: If the action feature is missing a concrete shape.
        """
        if self.model is None or self._output_features is None:
            return None

        action_feature = next(
            (feature for feature in self._output_features if feature.ftype == FeatureType.ACTION),
            None,
        )
        if action_feature is None:
            return None
        if action_feature.shape is None:
            msg = "output feature missing concrete shape for export"
            raise ValueError(msg)

        schema = [
            InferenceFeature(
                ftype=InferenceFeatureType.ACTION,
                shape=(self.config.chunk_size, *tuple(action_feature.shape)),
                name=ACTION,
                dtype=InferenceFeatureDtype.FLOAT32,
            ),
        ]
        # In delta mode the graph echoes the current-frame state as a second
        # output so the Runtime ``xr0_denormalize`` can rebuild the absolute
        # action (``delta + state``). Declare it so the manifest maps the port.
        if self.config.action_mode == "delta":
            schema.append(
                InferenceFeature(
                    ftype=InferenceFeatureType.STATE,
                    shape=tuple(self.model.state_shape),
                    name=STATE,
                    dtype=InferenceFeatureDtype.FLOAT32,
                ),
            )
        return schema

    @property
    def extra_export_args(self) -> dict[str, ExportParameters]:
        """Additional export arguments for model conversion.

        Returns:
            dict[str, ExportParameters]: A mapping from backend name to its export
            parameters.
        """
        chunk_trimmer: ComponentSpec | None = None
        if self.config.chunk_size != self.config.n_action_steps:
            chunk_trimmer = ComponentSpec(
                type="action_chunk_trimmer",
                n_action_steps=self.config.n_action_steps,
            )

        torch_postproc_specs: list[ComponentSpec] = []
        if chunk_trimmer is not None:
            torch_postproc_specs.append(chunk_trimmer)

        extra_args: dict[str, ExportParameters] = {
            "torch": TorchExportParameters(
                preprocessors_specs=[ComponentSpec(type="to_float_tensor")],
                postprocessors_specs=torch_postproc_specs,
            ),
        }

        if self.model is not None and self._preprocessor is not None and self._postprocessor is not None:
            cfg = self.config
            # The OpenVINO tokenizer pads to the graph's baked prompt length.
            self._preprocessor.max_token_len = cfg.tokenizer_max_length
            # Bake the Qwen3-VL image geometry + normalization so the lightweight
            # NumPy inference preprocessor needs no HuggingFace processor at runtime.
            image_processor = self._preprocessor.processor.image_processor
            ov_preproc = ComponentSpec(
                type="xr0",
                max_state_dim=cfg.max_state_dim,
                image_factor=self._preprocessor.image_factor,
                image_max_pixels=self._preprocessor.image_max_pixels,
                image_mean=list(image_processor.image_mean),
                image_std=list(image_processor.image_std),
                rescale_factor=float(image_processor.rescale_factor),
                patch_size=int(image_processor.patch_size),
                merge_size=int(image_processor.merge_size),
                temporal_patch_size=int(image_processor.temporal_patch_size),
                # Bake the camera-view renaming so the exported prompt carries the
                # same view titles, in the same order, as at training time.
                image_key_view_map=dict(cfg.image_key_view_map),
                # Bake the state normalization so the exported graph applies
                # the exact transform used at training time (identity when
                # ``normalize_state`` is disabled -> raw-state parity).
                normalize_state=self._preprocessor.normalize_state,
                state_mean=self._preprocessor.state_mean.tolist(),
                state_std=self._preprocessor.state_std.tolist(),
            )
            ov_postproc = ComponentSpec(
                type="xr0_denormalize",
                # The baked ``action_mean``/``action_std`` are always per-timestep
                # ``(chunk_size, max_action_dim)`` stats, which broadcast over the
                # ``(B, chunk_size, max_action_dim)`` graph output at runtime.
                action_mode=self._postprocessor.action_mode,
                action_mean=self._postprocessor.action_mean.tolist(),
                action_std=self._postprocessor.action_std.tolist(),
                action_dim=self._postprocessor.action_dim,
            )
            ov_postproc_specs: list[ComponentSpec] = [ov_postproc]
            if chunk_trimmer is not None:
                ov_postproc_specs.append(chunk_trimmer)

            extra_args["openvino"] = OpenVINOExportParameters(
                via_onnx=True,
                export_tokenizer=True,
                # Delta mode adds a second graph output: the current-frame state.
                outputs=["action", "state_passthrough"] if cfg.action_mode == "delta" else ["action"],
                # The NumPy preprocessor emits the prompt as a ``task`` string; a
                # sibling OpenVINO tokenizer (``tokenizer.xml``) turns it into
                # ``tokenized_prompt`` / ``tokenized_prompt_mask``
                preprocessors_specs=[
                    ov_preproc,
                    ComponentSpec(type="ov_tokenizer", artifact="tokenizer.xml"),
                ],
                postprocessors_specs=ov_postproc_specs,
            )

        return extra_args
