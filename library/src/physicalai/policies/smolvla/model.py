# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# Copyright 2025 HuggingFace Inc. team.
# SPDX-License-Identifier: Apache-2.0

"""SmolVLA model implementation."""

from __future__ import annotations

import copy
import logging
import math
from typing import TYPE_CHECKING, Any, Literal, Self, cast

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from physicalai.data.constants import (
    IMAGE_MASKS,
    NOISE,
    RTC_EXECUTION_HORIZON,
    RTC_INFERENCE_DELAY,
    RTC_MAX_GUIDANCE_WEIGHT,
    TOKENIZED_PROMPT,
    TOKENIZED_PROMPT_MASK,
)
from physicalai.data.observation import ACTION, IMAGES, PREV_CHUNK_LEFT_OVER, STATE
from physicalai.policies.base import Model
from physicalai.policies.mixins import RTCModelMixin, SnapFlowModelMixin
from physicalai.policies.utils import in_episode_bound, reduce_losses

if TYPE_CHECKING:
    from collections.abc import Callable


def _lazy_import_transformers() -> tuple:
    """Lazy import transformers classes to reduce initial load time.

    Returns:
        Tuple containing (AutoConfig, AutoModel, AutoModelForImageTextToText,
            AutoProcessor, SmolVLMForConditionalGeneration).

    Raises:
        ImportError: If diffusers is not installed.
    """
    try:
        from transformers import (  # noqa: PLC0415
            AutoConfig,
            AutoModel,
            AutoModelForImageTextToText,
            AutoProcessor,
            SmolVLMForConditionalGeneration,
        )
    except ImportError as e:
        msg = "SmolVLA requires transformers library.\n\nInstall with:\n    uv pip install transformers"
        raise ImportError(msg) from e
    else:
        return AutoConfig, AutoModel, AutoModelForImageTextToText, AutoProcessor, SmolVLMForConditionalGeneration


logger = logging.getLogger(__name__)


def _compile_kwargs(device_type: str) -> dict[str, Any]:
    """Keyword arguments for ``torch.compile`` of the inference/training entry points.

    Args:
        device_type: Type of the device the compiled graphs run on (``"xpu"``, ``"cpu"``, ...).

    Returns:
        ``options`` limiting Inductor kernel fusion on Intel XPU, otherwise the default mode.
    """
    # Inductor on XPU miscompiles fused kernels here (bf16 output ~40% off fp32); max_fusion_size=1 avoids it.
    if device_type == "xpu":
        return {"options": {"max_fusion_size": 1}}
    return {"mode": "default"}


def _resolve_precision_dtype(precision: Literal["bfloat16", "float32"]) -> torch.dtype:
    if precision == "bfloat16":
        return torch.bfloat16
    if precision == "float32":
        return torch.float32

    msg = f"Invalid precision: {precision}"
    raise ValueError(msg)


class SmolVLAModel(RTCModelMixin, Model):
    """SmolVLA flow matching vision-language-action model."""

    _compile_enabled: bool = False
    _compile_device_type: str | None = None

    def __init__(  # noqa: PLR0913
        self,
        dataset_stats: dict[str, dict[str, list[float] | str | tuple[int, ...]]],
        *,
        dtype: Literal["bfloat16", "float32"] = "bfloat16",
        chunk_size: int = 50,
        max_state_dim: int = 32,
        max_action_dim: int = 32,
        adapt_to_pi_aloha: bool = False,
        num_steps: int = 10,
        use_cache: bool = True,
        freeze_vision_encoder: bool = True,
        train_expert_only: bool = True,
        train_state_proj: bool = True,
        vlm_model_name: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        load_vlm_weights: bool = False,
        add_image_special_tokens: bool = False,
        attention_mode: str = "cross_attn",
        prefix_length: int = -1,
        num_expert_layers: int = -1,
        num_vlm_layers: int = 16,
        self_attn_every_n_layers: int = 2,
        expert_width_multiplier: float = 0.75,
        min_period: float = 4e-3,
        max_period: float = 4.0,
        use_random_input_noise: bool = True,
        tokenizer_max_length: int = 48,
        compile_model: bool = False,
        snapflow_enabled: bool = False,
        snapflow_alpha: float = 0.5,
        snapflow_lambda: float = 1.0,
        snapflow_num_inference_steps: int = 1,
    ) -> None:
        """Initialize the SmolVLA model.

        Args:
            dataset_stats: Dictionary containing dataset statistics with keys mapping to
                dictionaries that hold statistics values (lists of floats), string metadata,
                or tuple information used for normalization and preprocessing.
            dtype: Precision used for model weights. Can be either "bfloat16" or "float32".
            chunk_size: Size of action chunks for prediction.
            max_state_dim: Maximum dimension for state vectors; shorter vectors will be padded.
            max_action_dim: Maximum dimension for action vectors; shorter vectors will be padded.
            adapt_to_pi_aloha: Whether to convert joint and gripper values from standard Aloha space
                to pi internal runtime space.
            num_steps: Number of decoding steps for flow matching.
            use_cache: Whether to use attention caching for efficiency.
            freeze_vision_encoder: Whether to freeze the vision encoder during fine-tuning.
            train_expert_only: Whether to train only the action expert during fine-tuning.
            train_state_proj: Whether to train the state projection layer.
            vlm_model_name: Name or path of the VLM backbone model to use.
            load_vlm_weights: Whether to load pretrained VLM weights.
            add_image_special_tokens: Whether to add special tokens around image features.
            attention_mode: Type of attention mechanism to use.
            prefix_length: Length of prefix for attention. Negative values indicate default behavior.
            num_expert_layers: Number of layers in the action expert. Values <= 0 use same number as VLM.
            num_vlm_layers: Number of VLM layers to use (first N layers).
            self_attn_every_n_layers: Frequency of self-attention layer interleaving.
            expert_width_multiplier: Multiplier for action expert hidden size relative to VLM.
            min_period: Minimum period for sine-cosine positional encoding of timesteps.
            max_period: Maximum period for sine-cosine positional encoding of timesteps.
            use_random_input_noise: Whether to use random noise as the initial input for the
                denoising process during inference. If False, zeros are used instead.
            tokenizer_max_length: Maximum token length for the tokenizer. Default: 48.
            compile_model: Whether to apply torch.compile to the model.
            snapflow_enabled: Whether to enable SnapFlow self-distillation during training.
            snapflow_alpha: Probability of replacing flow-matching loss with SnapFlow
                consistency loss on each training step.
            snapflow_lambda: Weight multiplier for the SnapFlow consistency loss term.
            snapflow_num_inference_steps: Number of Euler steps used during SnapFlow
                inference at test time.
        """
        super().__init__()
        self._chunk_size = chunk_size
        self._max_state_dim = max_state_dim
        self._max_action_dim = max_action_dim
        self._adapt_to_pi_aloha = adapt_to_pi_aloha
        self._vlm_model_name = vlm_model_name
        self._tokenizer_max_length = tokenizer_max_length
        self._model = VLAFlowMatching(
            dtype=dtype,
            chunk_size=chunk_size,
            max_state_dim=max_state_dim,
            max_action_dim=max_action_dim,
            num_steps=num_steps,
            use_cache=use_cache,
            freeze_vision_encoder=freeze_vision_encoder,
            train_expert_only=train_expert_only,
            train_state_proj=train_state_proj,
            vlm_model_name=vlm_model_name,
            load_vlm_weights=load_vlm_weights,
            add_image_special_tokens=add_image_special_tokens,
            attention_mode=attention_mode,
            prefix_length=prefix_length,
            num_expert_layers=num_expert_layers,
            num_vlm_layers=num_vlm_layers,
            self_attn_every_n_layers=self_attn_every_n_layers,
            expert_width_multiplier=expert_width_multiplier,
            min_period=min_period,
            max_period=max_period,
            use_random_input_noise=use_random_input_noise,
            snapflow_enabled=snapflow_enabled,
            snapflow_alpha=snapflow_alpha,
            snapflow_lambda=snapflow_lambda,
            snapflow_num_inference_steps=snapflow_num_inference_steps,
        )
        self._dataset_stats = dataset_stats

        if compile_model:
            torch.set_float32_matmul_precision("high")
            self._compile_enabled = True
            self._compile_entry_points()

    def _execution_device_type(self) -> str:
        """Type of the device the parameters are on (``"cpu"`` before the model is moved).

        Returns:
            The device type, e.g. ``"xpu"`` or ``"cpu"``.
        """
        param = next(self.parameters(), None)
        return "cpu" if param is None else param.device.type

    def _compile_entry_points(self) -> None:
        """Compile the entry points with options for the device the model currently runs on.

        Skipped when the device type is unchanged. The class-level methods are compiled, not the previous
        wrappers, so a device change never nests compiles.
        """
        device_type = self._execution_device_type()
        if device_type == self._compile_device_type:
            return
        self._compile_device_type = device_type
        compile_kwargs = _compile_kwargs(device_type)
        cls = type(self)
        self.predict_action_chunk = torch.compile(cls.predict_action_chunk.__get__(self), **compile_kwargs)  # type: ignore[method-assign]
        self.forward = torch.compile(cls.forward.__get__(self), **compile_kwargs)  # type: ignore[method-assign]

    def _apply(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Self:  # noqa: ANN401
        """Re-select the compile options when ``.to()`` and friends move the model to another device type.

        Returns:
            The module.
        """
        module = super()._apply(fn, *args, **kwargs)
        if self._compile_enabled:
            self._compile_entry_points()
        return module

    def forward(
        self,
        batch: dict[str, torch.Tensor],
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Forward pass for the SmolVLA model.

        During training, processes the input batch to compute the loss for action prediction.
        Handles optional adaptation for PI-ALOHA format, prepares images, state, and actions,
        and applies masking for padded actions.
        During inference, delegates to predict_action_chunk for action generation.

        Args:
            batch: Dictionary containing input tensors with keys:
                - STATE: Robot state tensor
                - ACTION: Ground truth action tensor (training only)
                - TOKENIZED_PROMPT: Language instruction tokens
                - TOKENIZED_PROMPT_MASK: Attention mask for language tokens
                - extra.action_is_pad: Optional padding mask for actions
                - Image-related keys generated by SmolVLA's preprocessor

        Returns:
            If training: A tuple containing:
                - loss: Mean loss value as a tensor
                - loss_dict: Dictionary with intermediate loss values for debugging
            If inference: Output from predict_action_chunk (action predictions)
        """
        if self.training:
            return self.compute_loss(batch)
        return self.predict_action_chunk(batch)

    def compute_loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Compute training loss for action prediction.

        Args:
            batch: Raw batch dict.

        Returns:
            Tuple of (mean loss tensor, loss dict with intermediate values).
        """
        batch = self._preprocess_batch(batch)
        images, img_masks = batch[IMAGES], batch[IMAGE_MASKS]
        state = self._prepare_state(batch)
        actions = self._prepare_action(batch)

        lang_tokens = batch[TOKENIZED_PROMPT]
        lang_masks = batch[TOKENIZED_PROMPT_MASK]
        loss_dict: dict[str, torch.Tensor | float] = {}
        losses, cd_idx = self._model.forward(images, img_masks, lang_tokens, lang_masks, state, actions)

        # Truncate losses to actual action dimensions to avoid dilution from padding
        original_action_dim = int(self._dataset_stats[ACTION]["shape"][-1])
        losses = losses[:, :, :original_action_dim]

        # Mask out action steps that only exist because the chunk query was
        # clamped at an episode boundary. SnapFlow consistency-distillation
        # samples (cd_idx) are exempt: they regress onto a self-generated
        # teacher velocity rather than the dataset action, so padded steps
        # carry no bad supervision there.
        loss = reduce_losses(losses, in_episode_bound(batch, cd_idx))
        # Detached tensor, not `.item()` float: see Model.compute_loss docstring.
        loss_dict["loss"] = loss.detach()
        return loss, loss_dict

    @torch.no_grad()
    def compute_val_loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Compute validation loss: MSE between predicted and ground-truth actions.

        Runs the full denoising loop and compares predicted actions with
        ground truth.  Deterministic, unlike the stochastic flow-matching
        training loss.

        Action steps flagged by ``extra.action_is_pad`` are excluded, so the
        metric is not diluted by the repeated terminal actions LeRobot inserts
        at episode boundaries.

        Args:
            batch: Raw batch dict containing ground-truth ACTION.

        Returns:
            Tuple of (mean MSE loss tensor, loss dict with ``"loss"`` and the
            normalized predicted chunk under ``"action_pred"``).
        """
        processed = self._preprocess_batch(batch)
        gt_actions = self._prepare_action(processed)

        predicted = self.predict_action_chunk(batch)

        # Compare in the original (unpadded) action space
        original_action_dim = int(self._dataset_stats[ACTION]["shape"][-1])
        gt_trimmed = gt_actions[:, :, :original_action_dim]
        pred_trimmed = predicted[:, :, :original_action_dim]

        min_len = min(gt_trimmed.shape[1], pred_trimmed.shape[1])
        losses = F.mse_loss(pred_trimmed[:, :min_len], gt_trimmed[:, :min_len], reduction="none")

        bound = in_episode_bound(processed)
        if bound is not None:
            bound = bound[:, :min_len]
        loss = reduce_losses(losses, bound)
        return loss, {"loss": loss.item(), "action_pred": predicted}

    def predict_action_chunk(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Predict a chunk of actions from input batch.

        This method processes the input batch, prepares images, state, and language tokens,
        then uses the model to sample actions. The resulting actions are unpadded to match
        the original action dimension and optionally encoded for Pi Aloha compatibility.

        Args:
            batch: A dictionary containing input tensors including images, state information,
                and tokenized prompts with their masks. When ``self.enable_rtc`` is True,
                also expects RTC keys: ``prev_chunk_left_over``, ``inference_delay``,
                ``max_guidance_weight``, and ``execution_horizon``.

        Returns:
            torch.Tensor: A tensor of predicted actions with shape matching the original
                action dimensions from the dataset statistics.

        Raises:
            ValueError: If RTC is enabled and the batch is missing
                ``prev_chunk_left_over``.
        """
        processed_batch = self._preprocess_batch(batch)
        images, img_masks = processed_batch[IMAGES], processed_batch[IMAGE_MASKS]
        state = self._prepare_state(processed_batch)
        lang_tokens = processed_batch[TOKENIZED_PROMPT]
        lang_masks = processed_batch[TOKENIZED_PROMPT_MASK]

        rtc_kwargs: dict[str, Any] = {}
        if self.enable_rtc:
            max_guidance = batch.get(RTC_MAX_GUIDANCE_WEIGHT, 0.0)
            execution_horizon = batch.get(RTC_EXECUTION_HORIZON, 0)
            inference_delay = batch.get(RTC_INFERENCE_DELAY, 0.0)

            if PREV_CHUNK_LEFT_OVER not in batch:
                msg = f"Expected {PREV_CHUNK_LEFT_OVER} in batch when RTC is enabled."
                raise ValueError(msg)

            rtc_kwargs = {
                "rtc_max_guidance": max_guidance,
                "rtc_prefix_weights": self._compute_prefix_weights(
                    inference_delay=torch.as_tensor(inference_delay, device=state.device),
                    execution_horizon=torch.as_tensor(execution_horizon, device=state.device),
                ),
                "rtc_prev_action_chunk": self._pad_prev_chunk(batch.get(PREV_CHUNK_LEFT_OVER)),
            }

        actions = self._model.sample_actions(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state,
            noise=batch.get(NOISE),
            **rtc_kwargs,
        )

        # Unpad actions
        original_action_dim = int(self._dataset_stats[ACTION]["shape"][-1])
        actions = actions[:, :, :original_action_dim]

        if self._adapt_to_pi_aloha:
            actions = self._pi_aloha_encode_actions(actions)

        return actions

    @property
    def reward_delta_indices(self) -> None:
        """Reward indices.

        Currently returns `None` as rewards are not implemented.

        Returns:
            None
        """
        return None

    @property
    def action_delta_indices(self) -> list[int]:
        """Indices of actions relative to the current timestep.

        Returns:
            list[int]: A list of relative action indices.
        """
        return list(range(self._chunk_size))

    @property
    def observation_delta_indices(self) -> list[int]:
        """Indices of observations relative to the current timestep.

        Returns:
            list[int]: A list of relative observation indices.
        """
        return [0]

    def set_dataset_stats(self, dataset_stats: dict) -> None:
        """Update dataset statistics used for normalization."""
        self._dataset_stats = dataset_stats

    def _preprocess_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self._adapt_to_pi_aloha:
            batch[STATE] = self._pi_aloha_decode_state(batch[STATE])
            if ACTION in batch:
                batch[ACTION] = self._pi_aloha_encode_actions_inv(batch[ACTION])
        return batch

    @staticmethod
    def _pi_aloha_decode_state(state: torch.Tensor) -> torch.Tensor:
        # Flip the joints.
        for motor_idx in [1, 2, 8, 9]:
            state[:, motor_idx] *= -1
        # Reverse the gripper transformation that is being applied by the Aloha runtime.
        for motor_idx in [6, 13]:
            state[:, motor_idx] = _aloha_gripper_to_angular(state[:, motor_idx])
        return state

    @staticmethod
    def _pi_aloha_encode_actions(actions: torch.Tensor) -> torch.Tensor:
        actions = actions.clone()
        # Flip the joints.
        for motor_idx in [1, 2, 8, 9]:
            actions[:, :, motor_idx] *= -1
        # Reverse the gripper transformation that is being applied by the Aloha runtime.
        for motor_idx in [6, 13]:
            actions[:, :, motor_idx] = _aloha_gripper_from_angular(actions[:, :, motor_idx])
        return actions

    @staticmethod
    def _pi_aloha_encode_actions_inv(actions: torch.Tensor) -> torch.Tensor:
        actions = actions.clone()
        # Flip the joints again.
        for motor_idx in [1, 2, 8, 9]:
            actions[:, :, motor_idx] *= -1
        # Reverse the gripper transformation that is being applied by the Aloha runtime.
        for motor_idx in [6, 13]:
            actions[:, :, motor_idx] = _aloha_gripper_from_angular_inv(actions[:, :, motor_idx])
        return actions

    def _prepare_state(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Prepare and normalize the state tensor from the input batch.

        Extracts the state tensor from the batch dictionary, selecting the last
        timestep if the tensor has more than 2 dimensions. The state is then
        padded to match the maximum state dimension specified in the configuration.

        Args:
            batch: A dictionary containing tensors, must include a STATE key
                with a tensor of shape (batch_size, seq_len, state_dim) or
                (batch_size, state_dim).

        Returns:
            A tensor of shape (batch_size, max_state_dim) containing the
            padded state representation.
        """
        state_dim = 2
        state = batch[STATE][:, -1, :] if batch[STATE].ndim > state_dim else batch[STATE]
        return _pad_vector(state, self._max_state_dim)

    def _prepare_action(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Prepare and pad the action tensor from the batch.

        Args:
            batch: A dictionary containing tensors, must include the ACTION key
                with the action tensor to be padded.

        Returns:
            A dictionary containing the padded action tensor with dimensions
            extended to match the configured maximum action dimension.
        """
        return _pad_vector(batch[ACTION], self._max_action_dim)


def _pad_vector(vector: torch.Tensor, new_dim: int) -> torch.Tensor:
    """Pad a tensor along its last dimension with zeros to reach a new dimension size.

    Can be (batch_size x sequence_length x features_dimension)
    or (batch_size x features_dimension).

    Args:
        vector: Input tensor to pad. Can be of shape (batch_size x sequence_length x features_dimension)
            or (batch_size x features_dimension).
        new_dim: The target size for the last dimension after padding.

    Returns:
        A new tensor with the last dimension padded to `new_dim` with zeros.
        If the input tensor's last dimension already equals `new_dim`,
        the original tensor is returned unchanged.

    """
    if vector.shape[-1] == new_dim:
        return vector
    shape = list(vector.shape)
    current_dim = shape[-1]
    shape[-1] = new_dim
    new_vector = torch.zeros(*shape, dtype=vector.dtype, device=vector.device)
    new_vector[..., :current_dim] = vector
    return new_vector


def _normalize(x: torch.Tensor, min_val: float, max_val: float) -> torch.Tensor:
    return (x - min_val) / (max_val - min_val)


def _unnormalize(x: torch.Tensor, min_val: float, max_val: float) -> torch.Tensor:
    return x * (max_val - min_val) + min_val


def _safe_arcsin(value: torch.Tensor) -> torch.Tensor:
    # This ensures that the input stays within
    # [-1,1] to avoid invalid values for arcsin
    return torch.arcsin(torch.clamp(value, -1.0, 1.0))


def _aloha_gripper_to_angular(value: torch.Tensor) -> torch.Tensor:
    # Aloha transforms the gripper positions into a linear space. The following code
    # reverses this transformation to be consistent with smolvla which is pretrained in
    # angular space.
    #
    # These values are coming from the Aloha code:
    # PUPPET_GRIPPER_POSITION_OPEN, PUPPET_GRIPPER_POSITION_CLOSED
    value = _unnormalize(value, min_val=0.01844, max_val=0.05800)

    # This is the inverse of the angular to linear transformation inside the Interbotix code.
    def linear_to_radian(linear_position: torch.Tensor, arm_length: float, horn_radius: float) -> torch.Tensor:
        value = (horn_radius**2 + linear_position**2 - arm_length**2) / (2 * horn_radius * linear_position)
        return _safe_arcsin(value)

    # The constants are taken from the Interbotix code.
    value = linear_to_radian(value, arm_length=0.036, horn_radius=0.022)

    # Normalize to [0, 1].
    # The values 0.4 and 1.5 were measured on an actual Trossen robot.
    return _normalize(value, min_val=0.4, max_val=1.5)


def _aloha_gripper_from_angular(value: torch.Tensor) -> torch.Tensor:
    # Convert from the gripper position used by smolvla to the gripper position that is used by Aloha.
    # Note that the units are still angular but the range is different.

    # The values 0.4 and 1.5 were measured on an actual Trossen robot.
    value = _unnormalize(value, min_val=0.4, max_val=1.5)

    # These values are coming from the Aloha code:
    # PUPPET_GRIPPER_JOINT_OPEN, PUPPET_GRIPPER_JOINT_CLOSE
    return _normalize(value, min_val=-0.6213, max_val=1.4910)


def _aloha_gripper_from_angular_inv(value: torch.Tensor) -> torch.Tensor:
    # Directly inverts the gripper_from_angular function.
    value = _unnormalize(value, min_val=-0.6213, max_val=1.4910)
    return _normalize(value, min_val=0.4, max_val=1.5)


@torch.compiler.assume_constant_result
def _supports_float64(device_type: str) -> bool:
    """Whether ``device_type`` can run float64; evaluated once per trace so Dynamo sees a constant.

    Returns:
        ``False`` on MPS and on Intel XPU devices without FP64, ``True`` otherwise.
    """
    if device_type == "mps":
        return False
    if device_type == "xpu":
        # Some Intel XPU devices lack FP64; `has_fp64` comes from `torch.xpu.get_device_capability()`.
        if not hasattr(torch.xpu, "get_device_capability"):
            logger.warning("Device %s capability check failed. Assuming no support for float64.", device_type)
            return False
        if not torch.xpu.get_device_capability().get("has_fp64", False):
            logger.warning("Device %s does not support float64, using float32 instead.", device_type)
            return False
    return True


def _get_safe_dtype(dtype: torch.dtype, device: str | torch.device) -> torch.dtype:
    """Return ``dtype``, or float32 when float64 is unsupported on ``device`` (MPS, FP64-less Intel XPU).

    Args:
        dtype: The requested torch dtype.
        device: The device (as string or torch.device) where the tensor will be used.

    Returns:
        The original dtype if compatible with the device, otherwise ``torch.float32``.
    """
    if isinstance(device, torch.device):
        device = device.type
    if dtype == torch.float64 and not _supports_float64(device):
        return torch.float32
    return dtype


def _create_sinusoidal_pos_embedding(
    time: torch.Tensor,
    dimension: int,
    min_period: float,
    max_period: float,
    device: torch.device,
) -> torch.Tensor:
    """Computes sine-cosine positional embedding vectors for scalar positions.

    This function generates sinusoidal positional embeddings using a combination
    of sine and cosine functions with varying frequencies, commonly used in
    transformer-based models for encoding temporal information.

    Args:
        time: A 1D tensor of shape `(batch_size,)` containing time values.
        dimension: The dimension of the output embeddings. Must be divisible by 2.
        min_period: The minimum period for the sinusoidal functions.
        max_period: The maximum period for the sinusoidal functions.
        device: The device on which to create the embedding tensor. Defaults to CPU.

    Returns:
        A tensor of shape `(batch_size, dimension)` containing the sinusoidal
        positional embeddings, where the first half contains sine values and
        the second half contains cosine values.

    Raises:
        ValueError: If `dimension` is not divisible by 2.
        ValueError: If `time` tensor is not 1-dimensional.
    """
    if dimension % 2 != 0:
        msg = f"Dimension ({dimension}) must be divisible by 2"
        raise ValueError(msg)

    if time.ndim != 1:
        msg = "The time tensor is expected to be of shape `(batch_size, )`."
        raise ValueError(msg)

    dtype = _get_safe_dtype(torch.float64, device.type)
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction

    # Compute the outer product
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


def _embed_patches_all_valid(embeddings: nn.Module, pixel_values: torch.Tensor) -> torch.Tensor:
    """Idefics3 patch embeddings for images whose patches are all valid.

    Equivalent to ``embeddings(pixel_values, patch_attention_mask=ones)`` but without the boolean-mask
    indexed assignment, whose data-dependent shape breaks ``torch.compile(fullgraph=True)`` and graph capture.

    Returns:
        Patch embeddings plus position embeddings, shape ``(batch, num_patches, hidden)``.
    """
    # The argument is a lazily imported HF ``Idefics3VisionEmbeddings``; its non-tensor
    # attributes (``patch_size``, ``num_patches_per_side``) would otherwise infer as ``Tensor``.
    emb = cast("Any", embeddings)
    batch_size, _, height, width = pixel_values.shape
    side = emb.num_patches_per_side
    device = pixel_values.device
    boundaries = torch.arange(1 / side, 1.0, 1 / side, device=device)

    def bucket(num_patches: int) -> torch.Tensor:
        step = torch.ones((), device=device, dtype=torch.float32) / num_patches
        coords = torch.clamp(torch.arange(num_patches, device=device, dtype=torch.float32) * step, max=1.0 - 1e-6)
        return torch.bucketize(coords, boundaries, right=True)

    bucket_h = bucket(height // emb.patch_size)
    bucket_w = bucket(width // emb.patch_size)
    pos_ids = (bucket_h[:, None] * side + bucket_w[None, :]).reshape(1, -1).expand(batch_size, -1)
    patch_embeds = emb.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
    return patch_embeds + emb.position_embedding(pos_ids)


def _make_att_2d_masks(pad_masks: torch.Tensor, att_masks: torch.Tensor) -> torch.Tensor:
    """Copied from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` int[B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behavior.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      pad_masks: bool[B, N] true if its part of the input, false if padding.
      att_masks: int32[B, N] mask that's 1 where previous tokens cannot depend on
        it and 0 where it shares the same attention mask as the previous token.

    Returns:
        bool[B, N, N] attention masks.

    Raises:
        ValueError: If input masks do not have the expected number of dimensions.
    """
    required_mask_dim = 2
    if att_masks.ndim != required_mask_dim:
        raise ValueError(att_masks.ndim)
    if pad_masks.ndim != required_mask_dim:
        raise ValueError(pad_masks.ndim)

    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks


def _pad_tensor(tensor: torch.Tensor, max_len: int, pad_value: float = 0) -> torch.Tensor:
    """Efficiently pads a tensor along sequence dimension to match max_len.

    Args:
        tensor (torch.Tensor): Shape (B, L, ...) or (B, L).
        max_len (int): Fixed sequence length.
        pad_value (int/float): Value for padding.

    Returns:
        torch.Tensor: Shape (B, max_len, ...) or (B, max_len).
    """
    b, d = tensor.shape[:2]

    # Create a padded tensor of max_len and copy the existing values
    padded_tensor = torch.full(
        (b, max_len, *tensor.shape[2:]),
        pad_value,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    padded_tensor[:, :d] = tensor  # Efficient in-place copy

    return padded_tensor


class VLAFlowMatching(SnapFlowModelMixin, nn.Module):
    """SmolVLA internal model.

    [Paper](https://arxiv.org/abs/2506.01844)

    Designed by Hugging Face.
    ┌──────────────────────────────┐
    │                 actions      │
    │                    ▲         │
    │ ┌─────────┐      ┌─|────┐    │
    │ |         │────► │      │    │
    │ |         │ kv   │      │    │
    │ |         │────► │Action│    │
    │ |   VLM   │cache │Expert│    |
    │ │         │────► |      │    │
    │ │         │      │      │    │
    │ └▲──▲───▲─┘      └───▲──┘    |
    │  │  |   |            │       |
    │  |  |   |          noise     │
    │  │  │ state                  │
    │  │ language tokens           │
    │  image(s)                    │
    └──────────────────────────────┘
    """

    def __init__(  # noqa: PLR0913
        self,
        *,
        dtype: Literal["bfloat16", "float32"] = "bfloat16",
        chunk_size: int = 50,
        max_state_dim: int = 32,
        max_action_dim: int = 32,
        num_steps: int = 10,
        use_cache: bool = True,
        freeze_vision_encoder: bool = True,
        train_expert_only: bool = True,
        train_state_proj: bool = True,
        vlm_model_name: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        load_vlm_weights: bool = False,
        add_image_special_tokens: bool = False,
        attention_mode: str = "cross_attn",
        prefix_length: int = -1,
        num_expert_layers: int = -1,
        num_vlm_layers: int = 16,
        self_attn_every_n_layers: int = 2,
        expert_width_multiplier: float = 0.75,
        min_period: float = 4e-3,
        max_period: float = 4.0,
        use_random_input_noise: bool = True,
        snapflow_enabled: bool = False,
        snapflow_alpha: float = 0.5,
        snapflow_lambda: float = 1.0,
        snapflow_num_inference_steps: int = 1,
    ) -> None:
        """Initialize the SmolVLA model.

        Args:
            dtype: Precision used for model weights.
            chunk_size: Size of action chunks for prediction.
            max_state_dim: Maximum dimension for state vectors; shorter vectors will be padded.
            max_action_dim: Maximum dimension for action vectors; shorter vectors will be padded.
            num_steps: Number of decoding steps for flow matching.
            use_cache: Whether to use attention caching for efficiency.
            freeze_vision_encoder: Whether to freeze the vision encoder during fine-tuning.
            train_expert_only: Whether to train only the action expert during fine-tuning.
            train_state_proj: Whether to train the state projection layer.
            vlm_model_name: Name or path of the VLM backbone model to use.
            load_vlm_weights: Whether to load pretrained VLM weights.
            add_image_special_tokens: Whether to add special tokens around image features.
            attention_mode: Type of attention mechanism to use.
            prefix_length: Length of prefix for attention. Negative values indicate default behavior.
            num_expert_layers: Number of layers in the action expert. Values <= 0 use same number as VLM.
            num_vlm_layers: Number of VLM layers to use (first N layers).
            self_attn_every_n_layers: Frequency of self-attention layer interleaving.
            expert_width_multiplier: Multiplier for action expert hidden size relative to VLM.
            min_period: Minimum period for sine-cosine positional encoding of timesteps.
            max_period: Maximum period for sine-cosine positional encoding of timesteps.
            use_random_input_noise: Whether to use random noise as the initial input for the
                denoising process during inference. If False, zeros are used instead.
            snapflow_enabled: Whether to enable SnapFlow self-distillation during training.
            snapflow_alpha: Probability of replacing flow-matching loss with SnapFlow
                consistency loss on each training step.
            snapflow_lambda: Weight multiplier for the SnapFlow consistency loss term.
            snapflow_num_inference_steps: Number of Euler steps used during SnapFlow
                inference at test time.
        """
        super().__init__()
        self._chunk_size = chunk_size
        self._max_action_dim = max_action_dim
        self._num_steps = num_steps
        self._use_cache = use_cache
        self._train_state_proj = train_state_proj
        self._min_period = min_period
        self._max_period = max_period
        self._use_random_input_noise = use_random_input_noise
        self.init_snapflow_state(
            enabled=snapflow_enabled,
            alpha=snapflow_alpha,
            lambda_=snapflow_lambda,
            num_inference_steps=snapflow_num_inference_steps,
        )

        self.vlm_with_expert = _SmolVLMWithExpertModel(
            model_id=vlm_model_name,
            dtype=dtype,
            freeze_vision_encoder=freeze_vision_encoder,
            train_expert_only=train_expert_only,
            load_vlm_weights=load_vlm_weights,
            attention_mode=attention_mode,
            num_expert_layers=num_expert_layers,
            num_vlm_layers=num_vlm_layers,
            self_attn_every_n_layers=self_attn_every_n_layers,
            expert_width_multiplier=expert_width_multiplier,
        )
        self.state_proj = nn.Linear(
            max_state_dim,
            self.vlm_with_expert.config.text_config.hidden_size,
        )
        self.action_in_proj = nn.Linear(max_action_dim, self.vlm_with_expert.expert_hidden_size)
        self.action_out_proj = nn.Linear(self.vlm_with_expert.expert_hidden_size, max_action_dim)

        self.action_time_mlp_in = nn.Linear(
            self.vlm_with_expert.expert_hidden_size * 2,
            self.vlm_with_expert.expert_hidden_size,
        )
        self.action_time_mlp_out = nn.Linear(
            self.vlm_with_expert.expert_hidden_size,
            self.vlm_with_expert.expert_hidden_size,
        )
        self.target_time_mlp_in = nn.Linear(
            self.vlm_with_expert.expert_hidden_size,
            self.vlm_with_expert.expert_hidden_size,
        )
        self.target_time_mlp_out = nn.Linear(
            self.vlm_with_expert.expert_hidden_size,
            self.vlm_with_expert.expert_hidden_size,
        )
        nn.init.zeros_(self.target_time_mlp_out.weight)
        nn.init.zeros_(self.target_time_mlp_out.bias)

        self.set_requires_grad()
        self.fake_image_token = self.vlm_with_expert.processor.tokenizer.fake_image_token_id
        self.global_image_token = self.vlm_with_expert.processor.tokenizer.global_image_token_id
        self.global_image_start_token = torch.tensor(
            [self.fake_image_token, self.global_image_token],
            dtype=torch.long,
        )

        self.add_image_special_tokens = add_image_special_tokens
        self.image_end_token = torch.tensor([self.fake_image_token], dtype=torch.long)
        self.prefix_length = prefix_length

    def set_requires_grad(self) -> None:
        """Set the requires_grad attribute for state projection parameters.

        Configures the gradient computation for the state projection module's
        parameters based on the train_state_proj setting in the model configuration.
        """
        for params in self.state_proj.parameters():
            params.requires_grad = self._train_state_proj

    def to_bfloat16_for_selected_params(
        self,
        precision: Literal["bfloat16", "float32"] = "bfloat16",
    ) -> None:
        """Convert model weights to the requested precision.

        Keeps numerically sensitive vision and normalization layers in float32 when
        running the rest of the model in bfloat16.
        """
        if precision == "float32":
            self.to(dtype=torch.float32)
            return

        target_dtype = _resolve_precision_dtype(precision)
        self.to(dtype=target_dtype)

        params_to_keep_float32 = [
            "vision_model",
            "connector",
            "input_layernorm",
            "post_attention_layernorm",
            "text_model.norm",
            "lm_expert.norm",
        ]

        for name, param in self.named_parameters():
            if any(selector in name for selector in params_to_keep_float32):
                param.data = param.data.to(dtype=torch.float32)

    def _sample_noise(self, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        if not self._use_random_input_noise:
            return torch.zeros(shape, dtype=torch.float32, device=device)
        if getattr(torch.jit, "is_tracing", lambda: False)() or torch.onnx.is_in_onnx_export():
            return torch.zeros(shape, dtype=torch.float32, device=device)

        return torch.normal(
            mean=0.0,
            std=1.0,
            size=shape,
            device=device,
        ).to(dtype=torch.float32)

    @staticmethod
    def _sample_time(bsize: int, device: torch.device) -> torch.Tensor:
        # Concentrations are forced to float32: the Dirichlet sampler backing Beta has no bf16/fp16 kernel,
        # and low-precision training sets the global default dtype.
        beta_dist = torch.distributions.Beta(
            concentration1=torch.tensor(1.5, dtype=torch.float32),
            concentration0=torch.tensor(1.0, dtype=torch.float32),
        )
        time_beta = beta_dist.sample((bsize,)).to(device=device, dtype=torch.float32)
        return time_beta * 0.999 + 0.001

    def embed_prefix(  # noqa: PLR0914, PLR0915
        self,
        images: torch.Tensor,
        img_masks: torch.Tensor,
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images with SigLIP and language tokens to prepare for SmolVLM transformer processing.

        Args:
            images: List of image tensors to be embedded.
            img_masks: List of boolean masks for each image indicating valid regions.
            lang_tokens: Token IDs for language input to be embedded.
            lang_masks: Boolean mask for language tokens indicating valid tokens.
            state: State tensor to be projected and included in the prefix.

        Returns:
            A tuple containing:
                - embs: Concatenated embeddings tensor of shape (batch_size, seq_len, embed_dim)
                    containing image, language, and state embeddings.
                - pad_masks: Boolean tensor of shape (batch_size, seq_len) indicating
                    valid (non-padded) positions.
                - att_masks: Boolean tensor of shape (batch_size, seq_len) for attention
                    masking, where True indicates positions that should be masked
                    (state tokens are masked from image/language attention).

        Raises:
            ValueError: If ``state`` is None.

        Note:
            If the total sequence length is less than `self.prefix_length`, the outputs
            are padded to match the required prefix length.
        """
        embs = []
        pad_masks = []
        att_masks = []

        batched_embs = torch.empty(0)
        if not self.add_image_special_tokens:
            num_cameras = images.shape[0]
            bsize = images.shape[1]
            imgs_flat = images.reshape(num_cameras * bsize, *images.shape[2:])
            batched_embs = self.vlm_with_expert.embed_image(imgs_flat)
            num_img_embs = batched_embs.shape[1]
            batched_embs = batched_embs.reshape(num_cameras, bsize, num_img_embs, -1)

        for img_idx, (
            img,
            img_mask,
        ) in enumerate(zip(images, img_masks, strict=False)):
            if self.add_image_special_tokens:
                image_start_token = (
                    self.vlm_with_expert
                    .embed_language_tokens(
                        self.global_image_start_token.to(device=self.vlm_with_expert.vlm.device),
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )
                image_start_mask = torch.ones_like(
                    image_start_token[:, :, 0],
                    dtype=torch.bool,
                    device=image_start_token.device,
                )
                att_masks += [0] * (image_start_mask.shape[-1])
                embs.append(image_start_token)
                pad_masks.append(image_start_mask)
                img_emb = self.vlm_with_expert.embed_image(img)
            else:
                img_emb = batched_embs[img_idx]

            # Normalize image embeddings
            img_emb_dim = img_emb.shape[-1]
            img_emb *= torch.tensor(img_emb_dim**0.5, dtype=img_emb.dtype, device=img_emb.device)

            bsize, num_img_embs = img_emb.shape[:2]
            img_mask_ = img_mask[:, None].expand(bsize, num_img_embs)

            embs.append(img_emb)
            pad_masks.append(img_mask_)

            att_masks += [0] * (num_img_embs)
            if self.add_image_special_tokens:
                image_end_token = (
                    self.vlm_with_expert
                    .embed_language_tokens(
                        self.image_end_token.to(device=self.vlm_with_expert.vlm.device),
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )
                image_end_mask = torch.ones_like(
                    image_end_token[:, :, 0],
                    dtype=torch.bool,
                    device=image_end_token.device,
                )
                embs.append(image_end_token)
                pad_masks.append(image_end_mask)
                att_masks += [0] * (image_end_mask.shape[1])
        lang_emb = self.vlm_with_expert.embed_language_tokens(lang_tokens)
        # Normalize language embeddings
        lang_emb_dim = lang_emb.shape[-1]
        lang_emb *= math.sqrt(lang_emb_dim)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        if state is None:
            msg = "state must be provided to embed_prefix."
            raise ValueError(msg)
        state_emb = self.state_proj(state.to(dtype=self.state_proj.weight.dtype))
        emb_dim = 2
        state_emb = state_emb[:, None, :] if state_emb.ndim == emb_dim else state_emb
        embs.append(state_emb)
        bsize = state_emb.shape[0]
        device = state_emb.device

        states_seq_len = state_emb.shape[1]
        state_mask = torch.ones(bsize, states_seq_len, dtype=torch.bool, device=device)
        pad_masks.append(state_mask)

        # Set attention masks so that image and language inputs do not attend to state or actions
        att_masks += [1] * (states_seq_len)
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)
        att_masks = att_masks[None, :]

        seq_len = pad_masks.shape[1]
        if seq_len < self.prefix_length:
            embs = _pad_tensor(embs, self.prefix_length, pad_value=0)
            pad_masks = _pad_tensor(pad_masks, self.prefix_length, pad_value=0)
            att_masks = _pad_tensor(att_masks, self.prefix_length, pad_value=0)

        att_masks = att_masks.expand(bsize, -1)

        return embs, pad_masks, att_masks

    def embed_suffix(
        self,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
        target_time: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed noisy actions and timestep to prepare for Expert Gemma processing.

        This method creates embeddings for the action prediction head by:
        1. Projecting noisy actions through an input projection layer
        2. Creating sinusoidal positional embeddings for the timestep
        3. Concatenating action and time embeddings and processing through an MLP
        4. Generating appropriate padding and attention masks
        Args:
            noisy_actions: Tensor of shape (batch_size, chunk_size, action_dim) containing
                noisy action samples from the diffusion process.
            timestep: Tensor of shape (batch_size,) containing the diffusion timestep
                values for each sample in the batch.

        Returns:
            A tuple containing:
                - embs: Tensor of shape (batch_size, chunk_size, hidden_size) containing
                    the fused action-time embeddings.
                - pad_masks: Boolean tensor of shape (batch_size, chunk_size) indicating
                    valid positions (all True for action tokens).
                - att_masks: Tensor of shape (batch_size, chunk_size) containing attention
                    mask values (all 1s) indicating that action tokens should not be
                    attended to by image, language, and state inputs.
        """
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []

        # Fuse timestep + action information using an MLP
        action_emb = self.action_in_proj(noisy_actions.to(dtype=self.action_in_proj.weight.dtype))
        device = action_emb.device
        bsize = action_emb.shape[0]
        dtype = action_emb.dtype
        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = _create_sinusoidal_pos_embedding(
            timestep,
            self.vlm_with_expert.expert_hidden_size,
            self._min_period,
            self._max_period,
            device=device,
        )
        time_emb = time_emb.type(dtype=dtype)

        if target_time is not None and self._snapflow_enabled:
            target_time_emb = _create_sinusoidal_pos_embedding(
                target_time,
                self.vlm_with_expert.expert_hidden_size,
                self._min_period,
                self._max_period,
                device=device,
            )
            target_time_emb = target_time_emb.type(dtype=dtype)
            target_time_emb = self.target_time_mlp_in(target_time_emb)
            target_time_emb = F.silu(target_time_emb)
            target_time_emb = self.target_time_mlp_out(target_time_emb)
            time_emb += target_time_emb

        time_emb = time_emb[:, None, :].expand_as(action_emb)
        action_time_emb = torch.cat([action_emb, time_emb], dim=2)

        action_time_emb = self.action_time_mlp_in(action_time_emb)
        action_time_emb = F.silu(action_time_emb)  # swish == silu
        action_time_emb = self.action_time_mlp_out(action_time_emb)

        # Add to input tokens
        embs.append(action_time_emb)

        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=device)
        pad_masks.append(action_time_mask)

        # Set attention masks so that image, language and state inputs do not attend to action tokens
        att_masks += [1] * self._chunk_size
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, att_masks.shape[0])
        return embs, pad_masks, att_masks

    def _predict_velocity(
        self,
        x_t: torch.Tensor,
        timestep: torch.Tensor,
        target_time: torch.Tensor,
        prefix_embs: torch.Tensor,
        prefix_pad_masks: torch.Tensor,
        prefix_att_masks: torch.Tensor,
    ) -> torch.Tensor:
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, timestep, target_time=target_time)
        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        att_2d_masks = _make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        (_, suffix_out), _ = self.vlm_with_expert.forward(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            fill_kv_cache=False,
        )
        suffix_out = suffix_out[:, -self._chunk_size :]
        if suffix_out.dtype != self.action_out_proj.weight.dtype:
            suffix_out = suffix_out.to(dtype=self.action_out_proj.weight.dtype)
        return self.action_out_proj(suffix_out).to(dtype=torch.float32)

    def _forward_fm(
        self,
        images: torch.Tensor,
        img_masks: torch.Tensor,
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
        prefix_embs: torch.Tensor | None = None,
        prefix_pad_masks: torch.Tensor | None = None,
        prefix_att_masks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Do a full training forward pass and compute the loss (batch_size x num_steps x num_motors).

        This method implements the flow matching training objective for the diffusion model.
        It generates noisy action trajectories and trains the model to predict the noise
        direction (velocity field) that would denoise them.

        Args:
            images: List of image tensors from different camera views.
            img_masks: List of attention masks for each image tensor.
            lang_tokens: Tokenized language instruction tensor of shape (batch_size, seq_len).
            lang_masks: Attention masks for language tokens of shape (batch_size, seq_len).
            state: Robot state tensor containing proprioceptive information.
            actions: Ground truth action sequence tensor of shape (batch_size, chunk_size, action_dim).
            noise: Optional pre-sampled noise tensor. If None, noise is sampled internally.
            time: Optional time step tensor for the diffusion process. If None, time is sampled uniformly.
            prefix_embs: Optional pre-computed prefix embeddings. If None, computed internally.
            prefix_pad_masks: Optional pre-computed prefix padding masks.
            prefix_att_masks: Optional pre-computed prefix attention masks.

        Returns:
            torch.Tensor: Per-element MSE loss between predicted and target velocity fields,
                with shape (batch_size, chunk_size, action_dim)
        """
        if noise is None:
            noise = self._sample_noise(actions.shape, actions.device)

        if time is None:
            time = self._sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions
        if prefix_embs is None or prefix_pad_masks is None or prefix_att_masks is None:
            prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
                images,
                img_masks,
                lang_tokens,
                lang_masks,
                state=state,
            )

        v_t = self._predict_velocity(x_t, time, time, prefix_embs, prefix_pad_masks, prefix_att_masks)
        return F.mse_loss(u_t, v_t, reduction="none")

    def forward(
        self,
        images: torch.Tensor,
        img_masks: torch.Tensor,
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state: torch.Tensor,
        actions: torch.Tensor,
        noise: torch.Tensor | None = None,
        time: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute flow matching training loss, optionally with SnapFlow self-distillation.

        When ``snapflow_enabled`` is *False* this delegates to :meth:`_forward_fm`.
        When enabled, the standard flow-matching loss is augmented with a
        consistency distillation term controlled by ``snapflow_alpha`` and
        ``snapflow_lambda``.

        Args:
            images: Image tensors from camera views.
            img_masks: Attention masks for each image tensor.
            lang_tokens: Tokenized language instruction tensor.
            lang_masks: Attention masks for language tokens.
            state: Robot state tensor containing proprioceptive information.
            actions: Ground truth action sequence tensor.
            noise: Optional pre-sampled noise tensor.
            time: Optional diffusion time step tensor.

        Returns:
            Tuple of (per-element MSE loss tensor of shape
            ``(batch_size, chunk_size, action_dim)``, indices of samples
            routed through the consistency-distillation branch, or ``None``
            when SnapFlow is disabled). CD samples do not regress onto the
            dataset action, so callers should treat ``cd_idx`` as exempt from
            action-padding masking (see
            :func:`physicalai.policies.base.in_episode_bound`).
        """
        if not self._snapflow_enabled:
            losses = self._forward_fm(images, img_masks, lang_tokens, lang_masks, state, actions, noise, time)
            return losses, None

        if noise is None:
            noise = self._sample_noise(actions.shape, actions.device)

        if time is None:
            time = self._sample_time(actions.shape[0], actions.device)

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state=state,
        )

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        losses, cd_idx = self.snapflow_mixed_loss(
            u_t=u_t,
            x_t=x_t,
            time=time,
            actions=actions,
            prefix_embs=prefix_embs,
            prefix_pad_masks=prefix_pad_masks,
            prefix_att_masks=prefix_att_masks,
            sample_noise=self._sample_noise,
            predict_velocity=self._predict_velocity,
        )
        return losses, cd_idx

    def sample_actions(  # noqa: PLR0914
        self,
        images: torch.Tensor,
        img_masks: torch.Tensor,
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state: torch.Tensor,
        noise: torch.Tensor | None = None,
        rtc_max_guidance: float = 0.0,
        rtc_prefix_weights: torch.Tensor | None = None,
        rtc_prev_action_chunk: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Perform full inference forward pass to compute actions using a diffusion-based sampling process.

        This method generates actions by iteratively denoising a noise sample using the learned
        velocity field. It first computes embeddings for the prefix (images, language tokens, and state),
        then uses a cached key-value mechanism for efficient inference, and finally performs
        multi-step denoising to produce the final action sequence.

        Args:
            images: Input images tensor for visual conditioning.
            img_masks: Mask tensor indicating valid image regions.
            lang_tokens: Tokenized language instructions.
            lang_masks: Mask tensor indicating valid language tokens.
            state: Current state tensor of shape (batch_size, state_dim).
            noise: Optional pre-sampled noise tensor. If None, noise will be sampled
                with shape (batch_size, chunk_size, max_action_dim).
            rtc_max_guidance: Real-Time Chunking maximum guidance weight.
            rtc_prefix_weights: Precomputed ``(1, chunk_size, 1)`` prefix attention weights.
            rtc_prev_action_chunk: Unconsumed tail of the previous chunk. RTC guidance is
                applied only when this is provided.

        Returns:
            Tensor: Predicted actions of shape (batch_size, chunk_size, max_action_dim),
                representing the denoised action sequence.
        """
        bsize = state.shape[0]
        device = state.device

        if noise is None:
            actions_shape = (bsize, self._chunk_size, self._max_action_dim)
            noise = self._sample_noise(actions_shape, device)

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state=state,
        )
        prefix_att_2d_masks = _make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        # Compute image and language key value cache
        _, past_key_values = self.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=self._use_cache,
            fill_kv_cache=True,
        )
        num_steps = self.snapflow_num_inference_steps(self._num_steps)
        dt = -1.0 / num_steps

        x_t = noise.clone()
        for step in range(num_steps):
            time = 1.0 + step * dt
            time_tensor = torch.tensor(time, dtype=torch.float32, device=device).expand(bsize)
            target_time = self.snapflow_target_time(bsize, time_tensor, device)

            v_t = self.denoise_step(
                x_t=x_t,
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                timestep=time_tensor,
                target_time=target_time,
            )

            if rtc_prev_action_chunk is not None and rtc_prefix_weights is not None:
                v_t = RTCModelMixin._rtc_correct(  # noqa: SLF001
                    x_t,
                    v_t,
                    prev_chunk_left_over=rtc_prev_action_chunk,
                    prefix_weights=rtc_prefix_weights,
                    time=time,
                    max_guidance_weight=torch.as_tensor(rtc_max_guidance, device=device),
                )

            x_t += dt * v_t

        return x_t

    def denoise_step(
        self,
        prefix_pad_masks: torch.Tensor,
        past_key_values: dict,
        x_t: torch.Tensor,
        timestep: torch.Tensor,
        target_time: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply one de-noising step of the noise `x_t` at a given timestep.

        This method performs a single de-noising iteration in the diffusion process,
        transforming noisy action representations towards cleaner predictions.

        Args:
            prefix_pad_masks: Boolean tensor of shape (batch_size, prefix_len) indicating
                valid positions in the prefix sequence (e.g., vision/language tokens).
            past_key_values: Cached key-value pairs from the prefix forward pass,
                used to avoid recomputing prefix representations.
            x_t: Noisy action tensor at the current timestep to be denoised.
            timestep: Current diffusion timestep indicating the noise level.
            target_time: Optional target time for SnapFlow inference. When provided,
                the target time embedding is added to the source time embedding.

        Returns:
            Tensor of shape (batch_size, chunk_size, action_dim) containing the
            predicted denoised action output after projection.
        """
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(
            x_t,
            timestep,
            target_time=target_time,
        )

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)

        suffix_att_2d_masks = _make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        outputs_embeds, _ = self.vlm_with_expert.forward(
            attention_mask=full_att_2d_masks,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=self._use_cache,
            fill_kv_cache=False,
        )
        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self._chunk_size :]
        if suffix_out.dtype != self.action_out_proj.weight.dtype:
            suffix_out = suffix_out.to(dtype=self.action_out_proj.weight.dtype)
        return self.action_out_proj(suffix_out).to(dtype=torch.float32)


def _apply_rope(x: torch.Tensor, positions: torch.Tensor, max_wavelength: int = 10_000) -> torch.Tensor:
    """Applies Rotary Position Embedding (RoPE) to the input tensor.

    RoPE encodes positional information by rotating the input features based on
    their position, allowing the model to learn relative positional relationships.

    Args:
        x: Input tensor of shape [B, L, H, D] where B is batch size, L is sequence
            length, H is number of heads, and D is the head dimension.
        positions: Position indices tensor of shape [B, L] containing the position
            of each token in the sequence.
        max_wavelength: Maximum wavelength for the sinusoidal position encoding.
            Controls the range of frequencies used. Defaults to 10,000.

    Returns:
        torch.Tensor: The input tensor with rotary position embeddings applied,
            same shape as input [B, L, H, D] and same dtype as input.
    """
    d_half = x.shape[-1] // 2
    device = x.device
    dtype = x.dtype
    x = x.to(torch.float32)

    freq_exponents = (2.0 / x.shape[-1]) * torch.arange(d_half, dtype=torch.float32, device=device)
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None].to(torch.float32) / timescale[None, None, :].to(torch.float32)

    radians = radians[..., None, :]

    sin = torch.sin(radians)  # .to(dtype=dtype)
    cos = torch.cos(radians)  # .to(dtype=dtype)

    x1, x2 = x.split(d_half, dim=-1)
    res = torch.empty_like(x)
    res[..., :d_half] = x1 * cos - x2 * sin
    res[..., d_half:] = x2 * cos + x1 * sin

    return res.to(dtype)


def _get_intermediate_size(hidden_dim: int, ffn_dim_multiplier: int = 4, multiple_of: int = 256) -> int:
    hidden_dim = int(2 * hidden_dim / 3)
    hidden_dim = int(ffn_dim_multiplier * hidden_dim)
    return multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)


class _SmolVLMWithExpertModel(nn.Module):
    def __init__(
        self,
        model_id: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        *,
        dtype: Literal["bfloat16", "float32"] = "bfloat16",
        load_vlm_weights: bool = True,
        train_expert_only: bool = True,
        freeze_vision_encoder: bool = False,
        attention_mode: str = "self_attn",
        num_expert_layers: int = -1,
        num_vlm_layers: int = -1,
        self_attn_every_n_layers: int = -1,
        expert_width_multiplier: float = 0.5,
        device: str | None = None,
    ) -> None:
        super().__init__()

        (
            auto_config_cls,
            auto_model_cls,
            auto_model_for_image_text_to_text_cls,
            auto_processor_cls,
            smol_vlm_for_conditional_generation_cls,
        ) = _lazy_import_transformers()

        if load_vlm_weights:
            logger.info("Loading  %s weights ...", model_id)
            self.vlm = auto_model_for_image_text_to_text_cls.from_pretrained(
                model_id,
                device_map=device,
                dtype=dtype,
                low_cpu_mem_usage=True,
            )
            config = self.vlm.config
        else:
            config = auto_config_cls.from_pretrained(model_id)
            self.vlm = smol_vlm_for_conditional_generation_cls(config=config)
        self.processor = auto_processor_cls.from_pretrained(model_id)
        if num_vlm_layers > 0:
            logger.info("Reducing the number of VLM layers to %s ...", num_vlm_layers)
            self.get_vlm_model().text_model.layers = self.get_vlm_model().text_model.layers[:num_vlm_layers]
        self.num_vlm_layers = len(self.get_vlm_model().text_model.layers)
        self.config = config
        # Smaller lm expert
        lm_expert_config = copy.deepcopy(config.text_config)
        hidden_size = lm_expert_config.hidden_size
        lm_expert_config.hidden_size = int(hidden_size * expert_width_multiplier)  # hidden_size // 2
        lm_expert_config.intermediate_size = _get_intermediate_size(int(hidden_size * expert_width_multiplier))
        lm_expert_config.num_hidden_layers = self.num_vlm_layers
        if num_expert_layers > 0:
            if len(self.get_vlm_model().text_model.layers) % num_expert_layers != 0:
                msg = (
                    f"Number of layers in the VLM {len(self.get_vlm_model().text_model.layers)} are "
                    f"not multiple of num_expert_layers {num_expert_layers}"
                )
                raise RuntimeError(msg)
            lm_expert_config.num_hidden_layers = num_expert_layers

        self.lm_expert = auto_model_cls.from_config(lm_expert_config)
        self.num_expert_layers = len(self.lm_expert.layers)
        self.self_attn_every_n_layers = self_attn_every_n_layers
        if "cross" in attention_mode:
            # Reshape qkv projections to have the same input dimension as the vlm
            for layer_idx in range(len(self.lm_expert.layers)):
                if self.self_attn_every_n_layers > 0 and layer_idx % self.self_attn_every_n_layers == 0:
                    continue
                self.lm_expert.layers[layer_idx].self_attn.k_proj = nn.Linear(
                    config.text_config.num_key_value_heads * config.text_config.head_dim,
                    lm_expert_config.num_key_value_heads * lm_expert_config.head_dim,
                    bias=lm_expert_config.attention_bias,
                )
                self.lm_expert.layers[layer_idx].self_attn.v_proj = nn.Linear(
                    config.text_config.num_key_value_heads * config.text_config.head_dim,
                    lm_expert_config.num_key_value_heads * lm_expert_config.head_dim,
                    bias=lm_expert_config.attention_bias,
                )
        # Remove unused embed_tokens
        self.lm_expert.embed_tokens = None

        self.num_attention_heads = self.config.text_config.num_attention_heads
        self.num_key_value_heads = self.config.text_config.num_key_value_heads

        self.freeze_vision_encoder = freeze_vision_encoder
        self.train_expert_only = train_expert_only
        self.attention_mode = attention_mode
        self.expert_hidden_size = lm_expert_config.hidden_size
        self.set_requires_grad()

    def get_vlm_model(self) -> Any:  # noqa: ANN401
        return self.vlm.model

    def set_requires_grad(self) -> None:
        if self.freeze_vision_encoder:
            self.get_vlm_model().vision_model.eval()
            for params in self.get_vlm_model().vision_model.parameters():
                params.requires_grad = False
        if self.train_expert_only:
            self.vlm.eval()
            for params in self.vlm.parameters():
                params.requires_grad = False
        else:
            # To avoid unused params issue with distributed training
            last_layers = [self.num_vlm_layers - 1]
            if self.num_vlm_layers != self.num_expert_layers and self.num_vlm_layers % self.num_expert_layers == 0:
                last_layers.append(self.num_vlm_layers - 2)
            frozen_layers = [
                "lm_head",
                "text_model.model.norm.weight",
            ]
            for layer in last_layers:
                frozen_layers.append(f"text_model.model.layers.{layer}.")  # noqa: PERF401

            for name, params in self.vlm.named_parameters():
                if any(k in name for k in frozen_layers):
                    params.requires_grad = False
        # To avoid unused params issue with distributed training
        for name, params in self.lm_expert.named_parameters():
            if "lm_head" in name:
                params.requires_grad = False

    def train(self, mode: bool = True) -> _SmolVLMWithExpertModel:  # noqa: FBT002, FBT001 : torch is not compatible with the fix
        super().train(mode)

        if self.freeze_vision_encoder:
            self.get_vlm_model().vision_model.eval()

        if self.train_expert_only:
            self.vlm.eval()

        return self

    def embed_image(self, image: torch.Tensor) -> torch.Tensor:
        vision_model = self.get_vlm_model().vision_model
        pixel_values = image.to(dtype=vision_model.dtype)
        # The vision transformer forward is inlined because every patch is valid here, so its
        # bidirectional mask is a no-op, while building it from traced shapes breaks torch.jit.trace.
        hidden_states = _embed_patches_all_valid(vision_model.embeddings, pixel_values)
        hidden_states = vision_model.encoder(inputs_embeds=hidden_states, attention_mask=None).last_hidden_state
        image_hidden_states = vision_model.post_layernorm(hidden_states)
        # Modality projection & resampling
        return self.get_vlm_model().connector(image_hidden_states)

    def embed_language_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.get_vlm_model().text_model.get_input_embeddings()(tokens)

    def forward_attn_layer(  # noqa: PLR0914
        self,
        model_layers: list[list[Any]],
        inputs_embeds: list[torch.Tensor | None],
        layer_idx: int,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        batch_size: int,
        head_dim: int,
        *,
        use_cache: bool = True,
        fill_kv_cache: bool = True,
        past_key_values: dict | None = None,
    ) -> tuple[list[torch.Tensor], dict | None]:
        """Process attention layer forward pass with multi-head self-attention.

        Full attention is computed on all input embeddings from different modalities/components.

        Args:
            model_layers: List of model layer groups, where each group contains layers
                for different modalities/components.
            inputs_embeds: List of hidden state tensors for each modality/component.
                Can contain None values which are skipped.
            layer_idx: Index of the current layer being processed.
            position_ids: Position indices tensor of shape (batch_size, seq_len).
            attention_mask: Attention mask tensor of shape (batch_size, seq_len, seq_len).
            batch_size: Number of samples in the batch.
            head_dim: Dimension of each attention head.
            use_cache: Whether to use key-value caching for efficient inference.
                Defaults to True.
            fill_kv_cache: If True, populate the cache with current key/value states.
                If False, append current states to existing cache (autoregressive mode).
                Defaults to True.
            past_key_values: Dictionary containing cached key/value states from previous
                forward passes, keyed by layer index. Defaults to None.

        Returns:
            A tuple containing:
                - List with a single tensor: the attention output of shape
                  (batch_size, seq_len, hidden_dim).
                - Dictionary of updated past_key_values cache, or None if caching
                  is disabled.
        """
        query_states = []
        key_states = []
        value_states = []
        for i, hidden_states in enumerate(inputs_embeds):
            layer = cast("Any", model_layers[i][layer_idx])
            if hidden_states is None or layer is None:
                continue
            hidden_states_ = layer.input_layernorm(hidden_states)

            input_shape = hidden_states_.shape[:-1]
            hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)

            hidden_states_ = hidden_states_.to(dtype=layer.self_attn.q_proj.weight.dtype)
            query_state = layer.self_attn.q_proj(hidden_states_).view(hidden_shape)
            key_state = layer.self_attn.k_proj(hidden_states_).view(hidden_shape)
            value_state = layer.self_attn.v_proj(hidden_states_).view(hidden_shape)

            query_states.append(query_state)
            key_states.append(key_state)
            value_states.append(value_state)

        # B,L,H,D with L sequence length, H number of heads, D head dim
        # concatenate on the number of embeddings/tokens
        query_states = torch.cat(query_states, dim=1)
        key_states = torch.cat(key_states, dim=1)
        value_states = torch.cat(value_states, dim=1)
        seq_len = query_states.shape[1]
        if seq_len < position_ids.shape[1]:
            indexed_position_ids = position_ids[:, :seq_len]
            indexed_attention_mask = attention_mask[:, :seq_len, :seq_len]
        else:
            indexed_position_ids = position_ids
            indexed_attention_mask = attention_mask

        attention_mask_ = indexed_attention_mask
        position_ids_ = indexed_position_ids

        query_states = _apply_rope(query_states, position_ids_)
        key_states = _apply_rope(key_states, position_ids_)

        if use_cache:
            if past_key_values is None:
                past_key_values = {}

            if fill_kv_cache:
                past_key_values[layer_idx] = {
                    "key_states": key_states,
                    "value_states": value_states,
                }
            else:
                # to-do here, some optimization can be done - similar to a `StaticCache` we can declare the `max_len`
                # before. so we create an empty cache, with just one cuda malloc, and if (in autoregressive case)
                # we reach  the max len, then we (for instance) double the cache size. This implementation
                #  already exists in `transformers`. (molbap)
                key_states = torch.cat([past_key_values[layer_idx]["key_states"], key_states], dim=1)
                value_states = torch.cat([past_key_values[layer_idx]["value_states"], value_states], dim=1)

        attention_interface = self.get_attention_interface()

        att_output = attention_interface(
            attention_mask_,
            batch_size,
            head_dim,
            query_states,
            key_states,
            value_states,
        )
        return [att_output], past_key_values

    def forward_cross_attn_layer(  # noqa: PLR0912, PLR0914, PLR0915
        self,
        model_layers: list[list[Any]],
        inputs_embeds: list[torch.Tensor | None],
        layer_idx: int,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        batch_size: int,
        head_dim: int,
        *,
        use_cache: bool = True,
        fill_kv_cache: bool = True,
        past_key_values: dict | None = None,
    ) -> tuple[list[torch.Tensor], dict | None]:
        """Perform forward pass through a cross-attention layer with optional caching.

        This method processes inputs through cross-attention layers, handling both prefix
        attention and expert attention computations. It supports key-value caching for
        efficient autoregressive generation.

        Args:
            model_layers: A list containing two lists of model layer modules - the first
                for prefix/base layers and the second for expert layers.
            inputs_embeds: List of input embeddings tensors. Should contain 2 tensors
                when not using cached values.
            layer_idx: Index of the current layer being processed.
            position_ids: Position IDs tensor for rotary position embeddings.
            attention_mask: Attention mask tensor to control which positions attend
                to which other positions.
            batch_size: The batch size for the current forward pass.
            head_dim: The dimension of each attention head.
            use_cache: Whether to use key-value caching. Defaults to True.
            fill_kv_cache: Whether to fill the cache with new key-value states.
                Defaults to True.
            past_key_values: Optional dictionary containing cached key and value states
                from previous forward passes.

        Returns:
            A tuple containing:
                - att_outputs: List of attention output tensors. Contains up to 2 elements
                    (prefix attention output and expert attention output). Expert output
                    may be None if expert_layer is None.
                - past_key_values: Updated dictionary with cached key-value states, or None
                    if caching is disabled.

        Raises:
            ValueError: If inputs_embeds doesn't contain exactly 2 tensors and caching
                conditions are not met.
            RuntimeError: If prefix inputs or key/value states are missing.
        """
        attention_interface = self.get_attention_interface()
        key_states: torch.Tensor | None = None
        value_states: torch.Tensor | None = None
        att_outputs = []
        required_embeds_num = 2

        if not (
            len(inputs_embeds) == required_embeds_num
            or (use_cache and past_key_values is not None and not fill_kv_cache)
        ):
            msg = f"Both len(inputs_embeds) == {len(inputs_embeds)} and past_key_values is {past_key_values}"
            raise ValueError(msg)

        if len(inputs_embeds) == required_embeds_num and not past_key_values:
            # Prefix attention
            prefix_inputs = inputs_embeds[0]
            if prefix_inputs is None:
                msg = "Missing prefix inputs for cross attention."
                raise RuntimeError(msg)
            seq_len = prefix_inputs.shape[1]
            position_id, expert_position_id = position_ids[:, :seq_len], position_ids[:, seq_len:]
            prefix_attention_mask = attention_mask[:, :seq_len, :seq_len]

            layer = cast("Any", model_layers[0][layer_idx])

            hidden_states = layer.input_layernorm(prefix_inputs)

            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)

            hidden_states = hidden_states.to(dtype=layer.self_attn.q_proj.weight.dtype)
            query_state = layer.self_attn.q_proj(hidden_states).view(hidden_shape)
            key_state = layer.self_attn.k_proj(hidden_states).view(hidden_shape)
            value_states = layer.self_attn.v_proj(hidden_states).view(hidden_shape)

            # B,L,H,D with L sequence length, H number of heads, D head dim
            query_states = _apply_rope(query_state, position_id)
            key_states = _apply_rope(key_state, position_id)

            att_output = attention_interface(
                prefix_attention_mask,
                batch_size,
                head_dim,
                query_states,
                key_states,
                value_states,
            )
            att_outputs.append(att_output)
        else:
            expert_position_id = position_ids.clone()

        if use_cache:
            if past_key_values is None:
                past_key_values = {}
            if fill_kv_cache:
                if key_states is None or value_states is None:
                    msg = "Missing key/value states while filling cache."
                    raise RuntimeError(msg)
                past_key_values[layer_idx] = {
                    "key_states": key_states,
                    "value_states": value_states,
                }
            else:
                # to-do here, some optimization can be done - similar to a `StaticCache` we can declare the `max_len`
                # before. so we create an empty cache, with just one cuda malloc, and if (in autoregressive case)
                # we reach the max len, then we (for instance) double the cache size. This implementation
                # already exists in `transformers`. (molbap)
                key_states = past_key_values[layer_idx]["key_states"]
                value_states = past_key_values[layer_idx]["value_states"]

        if key_states is None or value_states is None:
            msg = "Missing key/value states for cross attention."
            raise RuntimeError(msg)

        # Expert
        expert_layer = cast("Any", model_layers[1][layer_idx])
        if expert_layer is not None:
            expert_inputs = inputs_embeds[1]
            if expert_inputs is None:
                msg = "Missing expert inputs for cross attention."
                raise RuntimeError(msg)
            expert_hidden_states = expert_layer.input_layernorm(expert_inputs)

            expert_input_shape = expert_hidden_states.shape[:-1]
            expert_hidden_shape = (*expert_input_shape, -1, expert_layer.self_attn.head_dim)

            expert_hidden_states = expert_hidden_states.to(dtype=expert_layer.self_attn.q_proj.weight.dtype)
            expert_query_state = expert_layer.self_attn.q_proj(expert_hidden_states).view(expert_hidden_shape)

            casted_key_states = key_states.to(dtype=expert_layer.self_attn.k_proj.weight.dtype).view(
                *key_states.shape[:2],
                -1,
            )
            expert_key_states = expert_layer.self_attn.k_proj(casted_key_states).view(
                *casted_key_states.shape[:-1],
                -1,
                expert_layer.self_attn.head_dim,
            )  # k_proj should have same dim as kv

            casted_value_states = value_states.to(dtype=expert_layer.self_attn.v_proj.weight.dtype).view(
                *value_states.shape[:2],
                -1,
            )
            expert_value_states = expert_layer.self_attn.v_proj(casted_value_states).view(
                *casted_value_states.shape[:-1],
                -1,
                expert_layer.self_attn.head_dim,
            )

            expert_position_id -= torch.min(expert_position_id, dim=1, keepdim=True).values  # start from 0
            expert_attention_mask = attention_mask[
                :,
                -expert_inputs.shape[1] :,
                : expert_key_states.shape[1] :,
            ]  # take into account kv

            expert_query_states = _apply_rope(expert_query_state, expert_position_id)

            att_output = attention_interface(
                expert_attention_mask,
                batch_size,
                head_dim,
                expert_query_states,
                expert_key_states,
                expert_value_states,
            )
            att_outputs.append(att_output)
        else:
            att_outputs.append(None)

        return att_outputs, past_key_values

    def get_model_layers(self, models: list[Any]) -> list[list[Any]]:
        vlm_layers: list[Any] = []
        expert_layers: list[Any] = []
        multiple_of = self.num_vlm_layers // self.num_expert_layers
        for i in range(self.num_vlm_layers):
            if multiple_of > 0 and i > 0 and i % multiple_of != 0:
                expert_layer = None
            else:
                expert_layer_index = i // multiple_of if multiple_of > 0 else i
                expert_layer = models[1].layers[expert_layer_index]
            vlm_layers.append(models[0].layers[i])
            expert_layers.append(expert_layer)
        return [vlm_layers, expert_layers]

    def forward(  # noqa: PLR0914, PLR0912
        self,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: dict | None,
        inputs_embeds: list[torch.Tensor | None],
        *,
        use_cache: bool = False,
        fill_kv_cache: bool = False,
    ) -> tuple:
        models = [self.get_vlm_model().text_model, self.lm_expert]
        model_layers = self.get_model_layers(models)

        batch_size = attention_mask.shape[0]
        for hidden_states in inputs_embeds:
            # to-do this is very inefficient
            # dtype is always the same, batch size too (if > 1 len)
            # device could be trickier in multi gpu edge cases but that's it
            if hidden_states is None:
                continue
            batch_size = hidden_states.shape[0]

        # RMSNorm
        num_layers = self.num_vlm_layers
        head_dim = self.vlm.config.text_config.head_dim
        for layer_idx in range(num_layers):
            if (
                fill_kv_cache
                or "cross" not in self.attention_mode
                or (self.self_attn_every_n_layers > 0 and layer_idx % self.self_attn_every_n_layers == 0)
            ):
                att_outputs, past_key_values = self.forward_attn_layer(
                    model_layers,
                    inputs_embeds,
                    layer_idx,
                    position_ids,
                    attention_mask,
                    batch_size,
                    head_dim,
                    use_cache=use_cache,
                    fill_kv_cache=fill_kv_cache,
                    past_key_values=past_key_values,
                )
            else:
                att_outputs, past_key_values = self.forward_cross_attn_layer(
                    model_layers,
                    inputs_embeds,
                    layer_idx,
                    position_ids,
                    attention_mask,
                    batch_size,
                    head_dim,
                    use_cache=use_cache,
                    fill_kv_cache=fill_kv_cache,
                    past_key_values=past_key_values,
                )
            outputs_embeds = []
            start = 0
            for i, hidden_states in enumerate(inputs_embeds):
                layer = cast("Any", model_layers[i][layer_idx])
                att_output = att_outputs[i] if i < len(att_outputs) else att_outputs[0]  # in case of self_attn
                if hidden_states is not None:
                    if layer is None:
                        outputs_embeds.append(hidden_states)
                        continue
                    end = start + hidden_states.shape[1]

                    if att_output.dtype != layer.self_attn.o_proj.weight.dtype:
                        att_output = att_output.to(layer.self_attn.o_proj.weight.dtype)
                    att_out = att_output[:, start:end]
                    out_emb = layer.self_attn.o_proj(att_out)

                    residual = hidden_states
                    if residual.dtype != out_emb.dtype:
                        residual = residual.to(dtype=out_emb.dtype)
                    out_emb += residual
                    after_first_residual = out_emb.clone()

                    out_emb = layer.post_attention_layernorm(out_emb)
                    if out_emb.dtype != layer.mlp.gate_proj.weight.dtype:
                        out_emb = out_emb.to(dtype=layer.mlp.gate_proj.weight.dtype)
                    out_emb = layer.mlp(out_emb)

                    if after_first_residual.dtype != out_emb.dtype:
                        after_first_residual = after_first_residual.to(dtype=out_emb.dtype)
                    out_emb += after_first_residual

                    outputs_embeds.append(out_emb)

                    start = end if len(att_outputs) == 1 else 0
                else:
                    outputs_embeds.append(None)

            inputs_embeds = outputs_embeds

        # final norm
        outputs_embeds = []
        for i, hidden_states in enumerate(inputs_embeds):
            if hidden_states is not None:
                out_emb = models[i].norm(hidden_states)
                outputs_embeds.append(out_emb)
            else:
                outputs_embeds.append(None)
        return outputs_embeds, past_key_values

    def get_attention_interface(self) -> Callable:
        return self.eager_attention_forward

    def eager_attention_forward(
        self,
        attention_mask: torch.Tensor,
        batch_size: int,
        head_dim: int,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
    ) -> torch.Tensor:
        num_att_heads = self.num_attention_heads
        num_key_value_heads = self.num_key_value_heads
        num_key_value_groups = num_att_heads // num_key_value_heads

        sequence_length = key_states.shape[1]

        key_states = key_states[:, :, :, None, :].expand(
            batch_size,
            sequence_length,
            num_key_value_heads,
            num_key_value_groups,
            head_dim,
        )
        key_states = key_states.reshape(
            batch_size,
            sequence_length,
            num_key_value_heads * num_key_value_groups,
            head_dim,
        )

        value_states = value_states[:, :, :, None, :].expand(
            batch_size,
            sequence_length,
            num_key_value_heads,
            num_key_value_groups,
            head_dim,
        )
        value_states = value_states.reshape(
            batch_size,
            sequence_length,
            num_key_value_heads * num_key_value_groups,
            head_dim,
        )

        # Attention here is upcasted to float32 to match the original eager implementation.
        query_states = query_states.to(dtype=torch.float32)
        key_states = key_states.to(dtype=torch.float32)

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)

        att_weights = torch.matmul(query_states, key_states.transpose(2, 3))
        att_weights *= head_dim**-0.5

        att_weights = att_weights.to(dtype=torch.float32)
        big_neg = torch.finfo(att_weights.dtype).min  # -2.3819763e38  # See gemma/modules.py
        # Unmask fully masked (padding) rows: big_neg overflows to -inf in bf16/f16 backends and softmax returns NaN.
        att_mask = attention_mask | ~attention_mask.any(dim=-1, keepdim=True)
        masked_att_weights = torch.where(att_mask[:, None, :, :], att_weights, big_neg)
        probs = nn.functional.softmax(masked_att_weights, dim=-1)
        probs = probs.to(dtype=value_states.dtype)

        att_output = torch.matmul(probs, value_states.permute(0, 2, 1, 3))

        att_output = att_output.permute(0, 2, 1, 3)
        # we use -1 because sequence length can change
        return att_output.reshape(batch_size, -1, num_key_value_heads * num_key_value_groups * head_dim)
