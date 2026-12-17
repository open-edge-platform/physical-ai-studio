# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team.

# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Preprocessor for Pi05 model.

Handles:
- State normalization and discretization into language tokens
- Image resizing and normalization
- Action normalization and padding
- Language tokenization with PaliGemma tokenizer
- Output denormalization
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from physicalai.data import Feature, FeatureType, NormalizationParameters
from physicalai.data.constants import IMAGE_MASKS, TOKENIZED_PROMPT, TOKENIZED_PROMPT_MASK
from physicalai.data.observation import ACTION, IMAGES, STATE, TASK, Observation
from physicalai.policies.utils.features import NORMALIZATION_STATS
from physicalai.policies.utils.normalization import (
    FeatureNormalizeTransform,
    NormalizationType,
    normalize_rtc_prev_action_chunk,
)

logger = logging.getLogger(__name__)


class Pi05Preprocessor(torch.nn.Module):
    """Preprocessor for Pi05 model inputs.

    Transforms observations and actions into the format expected by Pi05Model:
    1. Normalizes state/action using mean-std normalization
    2. Discretizes state into 256 bins and embeds in text prompt
    3. Tokenizes text prompt with PaliGemma tokenizer
    4. Resizes images and normalizes to [-1, 1]
    5. Pads actions to max dimensions

    Args:
        max_action_dim: Maximum action dimension for padding.
        image_resolution: Target image resolution (height, width).
        features: Dictionary mapping feature names to Feature objects for normalization.
        max_token_len: Maximum tokenized prompt length.
        tokenizer_name: HuggingFace tokenizer name for PaliGemma.
        empty_cameras: Number of empty camera slots to add as -1-filled images.
        normalization_mode: Normalization method for state and action.
        camera_names: Camera order expected by the model. Batch cameras must match these
            names and are stacked in this order. ``None`` keeps the batch order.
    """

    def __init__(
        self,
        max_action_dim: int = 32,
        image_resolution: tuple[int, int] = (224, 224),
        features: dict[str, Feature] | None = None,
        max_token_len: int = 200,
        tokenizer_name: str = "google/paligemma-3b-pt-224",
        empty_cameras: int = 0,
        normalization_mode: str = "QUANTILES",
        camera_names: list[str] | None = None,
    ) -> None:
        """Initialize Pi05Preprocessor."""
        super().__init__()

        self.max_action_dim = max_action_dim
        self.image_resolution = image_resolution
        self.max_token_len = max_token_len
        self.tokenizer_name = tokenizer_name
        self._tokenizer = None
        self.empty_cameras = empty_cameras
        self.normalization_mode = normalization_mode
        self.camera_names = None if camera_names is None else list(camera_names)

        norm_map = _norm_map_for_mode(normalization_mode)
        if features is not None:
            self._state_action_normalizer = FeatureNormalizeTransform(features, norm_map)
        else:
            self._state_action_normalizer = torch.nn.Identity()

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Process a batch for Pi05 model input.

        Args:
            batch: Dictionary containing STATE, TASK (text), image keys, and optionally ACTION.

        Returns:
            Dictionary with tokenized_prompt, tokenized_prompt_mask, image tensor lists,
            image_masks, and optionally padded/normalized ACTION.
        """
        # Normalize state/action
        batch = self._state_action_normalizer(batch)
        batch = normalize_rtc_prev_action_chunk(batch, self._state_action_normalizer)

        # Extract state after normalization for discretization
        state = batch[STATE]
        state_dim = 2
        if state.ndim > state_dim:
            state = state[:, -1, :]

        # Discretize normalized state into 256 bins
        # NOTE: Do NOT pad state before discretization. Lerobot uses the raw
        # state dimensions (e.g. 8 for LIBERO) in the prompt, not max_state_dim.
        state_np = state.cpu().numpy()
        discretized_states = np.digitize(state_np, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1

        # Build full prompts with task + discretized state
        task = batch.get(TASK)
        if task is None:
            task = [""] * state.shape[0]
        elif isinstance(task, str):
            task = [task]

        full_prompts = []
        for i, t in enumerate(task):
            cleaned_text = t.strip().replace("_", " ").replace("\n", " ")
            state_str = " ".join(map(str, discretized_states[i]))
            full_prompt = f"Task: {cleaned_text}, State: {state_str};\nAction: "
            full_prompts.append(full_prompt)

        # Tokenize
        tokens, masks = self._tokenize(full_prompts)
        batch[TOKENIZED_PROMPT] = tokens.to(state.device)
        batch[TOKENIZED_PROMPT_MASK] = masks.to(state.device)

        # Preprocess images
        images, img_masks = self._preprocess_images(batch)

        # Append empty cameras as -1-filled images with zero masks
        if self.empty_cameras > 0 and len(images) > 0:
            for _ in range(self.empty_cameras):
                images.append(torch.ones_like(images[-1]) * -1)
                img_masks.append(torch.zeros_like(img_masks[-1]))

        if images:
            images = torch.stack(images, dim=0)
            img_masks = torch.stack(img_masks, dim=0)
        else:
            images = torch.empty(0, device=batch[STATE].device)
            img_masks = torch.empty(0, device=batch[STATE].device)

        batch[IMAGES] = images
        batch[IMAGE_MASKS] = img_masks

        # Pad actions if present
        if ACTION in batch and batch[ACTION] is not None:
            batch[ACTION] = _pad_vector(batch[ACTION], self.max_action_dim)

        # The model only sees state through the tokenized prompt.
        batch.pop(STATE, None)

        return batch

    def _preprocess_images(self, batch: dict[str, Any]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Process images for Pi05 model.

        Pi05 uses PaliGemma which expects images in [B, C, H, W] format
        normalized to [-1, 1].

        Returns:
            Tuple of (list of image tensors, list of mask tensors).
        """
        images = []
        img_masks = []

        batch_img_keys = Observation.get_flattened_keys(batch, IMAGES)
        batch_img_keys = self._ordered_camera_keys([key for key in batch_img_keys if "is_pad" not in key])

        device = batch[STATE].device if STATE in batch else torch.device("cpu")

        max_image_dim = 5
        for key in batch_img_keys:
            img = batch[key][:, -1, :, :, :] if batch[key].ndim == max_image_dim else batch[key]
            batch.pop(key)

            if img.dtype != torch.float32:
                img = img.to(torch.float32)

            # Check format: [B, C, H, W] vs [B, H, W, C]
            is_channels_first = img.shape[1] == 3  # noqa: PLR2004

            if is_channels_first:
                img = img.permute(0, 2, 3, 1)  # -> [B, H, W, C]

            # Resize with padding
            if img.shape[1:3] != tuple(self.image_resolution):
                img = _resize_with_pad_torch(img, *self.image_resolution)

            # Normalize [0,1] -> [-1,1]
            img = img * 2.0 - 1.0

            if is_channels_first:
                img = img.permute(0, 3, 1, 2)  # -> [B, C, H, W]

            bsize = img.shape[0]
            mask = torch.ones(bsize, dtype=torch.bool, device=device)
            images.append(img)
            img_masks.append(mask)

        return images, img_masks

    def _ordered_camera_keys(self, keys: list[str]) -> list[str]:
        """Order batch image keys by the configured camera names.

        Returns:
            Image keys in model camera order.

        Raises:
            ValueError: If the batch cameras differ from the configured ones.
        """
        if self.camera_names is None or (keys == [IMAGES] and len(self.camera_names) == 1):
            return keys
        by_name = {key.removeprefix(f"{IMAGES}."): key for key in keys}
        if set(by_name) != set(self.camera_names):
            msg = f"Pi05 expects cameras {self.camera_names}, got {sorted(by_name)}."
            raise ValueError(msg)
        return [by_name[name] for name in self.camera_names]

    def _tokenize(self, text: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokenize text prompts with PaliGemma tokenizer.

        Args:
            text: List of text strings.

        Returns:
            Tuple of (token_ids, attention_mask).
        """
        encoded = self.tokenizer(
            text,
            max_length=self.max_token_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        return encoded["input_ids"], encoded["attention_mask"].bool()

    @property
    def tokenizer(self) -> Any:  # noqa: ANN401
        """Lazy-load PaliGemma tokenizer.

        Raises:
            ImportError: If transformers is not installed.
        """
        if self._tokenizer is None:
            try:
                from transformers import AutoTokenizer  # noqa: PLC0415

                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.tokenizer_name,
                    revision="35e4f46485b4d07967e7e9935bc3786aad50687c",
                    use_fast=True,
                    padding_side="right",
                )
            except ImportError as e:
                msg = "Tokenizer requires transformers. Install with: uv pip install transformers"
                raise ImportError(msg) from e
        return self._tokenizer


class Pi05Postprocessor(torch.nn.Module):
    """Postprocessor for Pi05 model outputs.

    Denormalizes predicted actions back to the original action space.

    Args:
        features: Dictionary mapping feature names to Feature objects.
        normalization_mode: Normalization method matching the preprocessor.
    """

    def __init__(
        self,
        features: dict[str, Feature] | None = None,
        normalization_mode: str = "QUANTILES",
    ) -> None:
        """Initialize Pi05Postprocessor."""
        super().__init__()

        norm_map = _norm_map_for_mode(normalization_mode)
        if features is not None:
            action_features = {k: v for k, v in features.items() if v.ftype == FeatureType.ACTION}
            self._action_denormalizer = FeatureNormalizeTransform(action_features, norm_map, inverse=True)
        else:
            self._action_denormalizer = torch.nn.Identity()

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Denormalize actions.

        Returns:
            Batch dict with denormalized actions.
        """
        batch = dict(batch)
        if ACTION in batch:
            batch[ACTION] = self._action_denormalizer({ACTION: batch[ACTION]})[ACTION]
        return batch


def make_pi05_preprocessors(
    max_action_dim: int = 32,
    features: list[Feature] | None = None,
    *,
    image_resolution: tuple[int, int] = (224, 224),
    max_token_len: int = 200,
    empty_cameras: int = 0,
    normalization_mode: str = "QUANTILES",
    camera_names: list[str] | None = None,
) -> tuple[Pi05Preprocessor, Pi05Postprocessor]:
    """Create preprocessor and postprocessor pair for Pi05.

    Args:
        max_action_dim: Maximum action dimension.
        features: Ordered policy features. The state and action features drive normalization.
        image_resolution: Target image resolution.
        max_token_len: Maximum token length.
        empty_cameras: Number of empty camera slots to add.
        normalization_mode: ``"MEAN_STD"`` or ``"QUANTILES"``.
        camera_names: Camera order expected by the model, or ``None`` to keep the batch order.

    Returns:
        Tuple of (preprocessor, postprocessor).
    """
    mode = NormalizationType(normalization_mode)
    # Keyed by batch field, not feature name, so any state/action column name is normalized.
    batch_keys = {FeatureType.STATE: STATE, FeatureType.ACTION: ACTION}
    # Shape-only features get identity statistics until setup() binds the dataset's.
    normalized = {
        batch_keys[feature.ftype]: replace(_with_identity_defaults(feature, mode), name=batch_keys[feature.ftype])
        for feature in features or []
        if feature.ftype in batch_keys
    }

    preprocessor = Pi05Preprocessor(
        max_action_dim=max_action_dim,
        image_resolution=image_resolution,
        features=normalized,
        max_token_len=max_token_len,
        empty_cameras=empty_cameras,
        normalization_mode=normalization_mode,
        camera_names=camera_names,
    )

    postprocessor = Pi05Postprocessor(
        features=normalized,
        normalization_mode=normalization_mode,
    )

    return preprocessor, postprocessor


# Statistic values under which each normalization mode leaves inputs unchanged.
_IDENTITY_STATS = {"mean": 0.0, "std": 1.0, "q01": -1.0, "q99": 1.0}


def _with_identity_defaults(feature: Feature, mode: NormalizationType) -> Feature:
    """Keep only ``mode``'s statistics, filling missing ones with identity values.

    Returns:
        A copy of ``feature`` whose normalization data holds every statistic ``mode`` reads.
    """
    norm = feature.normalization_data
    stats = {}
    for key in NORMALIZATION_STATS[mode]:
        value = getattr(norm, key, None)
        stats[key] = torch.full(feature.shape or (), _IDENTITY_STATS[key]).tolist() if value is None else value
    return replace(feature, normalization_data=NormalizationParameters(**stats, mask=getattr(norm, "mask", None)))


def _norm_map_for_mode(mode: str) -> dict[FeatureType, NormalizationType]:
    """Return the normalization type mapping for the given mode string.

    Args:
        mode: ``"MEAN_STD"`` or ``"QUANTILES"``.

    Returns:
        Mapping from ``FeatureType`` to ``NormalizationType``.
    """
    norm_type = NormalizationType(mode)
    return {
        FeatureType.STATE: norm_type,
        FeatureType.ACTION: norm_type,
    }


def _pad_vector(vector: torch.Tensor, new_dim: int) -> torch.Tensor:
    """Pad the last dimension of a vector to new_dim with zeros.

    Returns:
        Padded vector tensor.
    """
    if vector.shape[-1] >= new_dim:
        return vector
    return F.pad(vector, (0, new_dim - vector.shape[-1]))


def _resize_with_pad_torch(  # noqa: PLR0914
    images: torch.Tensor,
    height: int,
    width: int,
    mode: str = "bilinear",
) -> torch.Tensor:
    """Resize images with padding to target dimensions without distortion.

    Args:
        images: Tensor of shape [*b, h, w, c] or [*b, c, h, w].
        height: Target height.
        width: Target width.
        mode: Interpolation mode.

    Returns:
        Resized and padded tensor.

    Raises:
        ValueError: If image dtype is unsupported.
    """
    channels_last = images.shape[-1] <= 4  # noqa: PLR2004
    if channels_last:
        if images.dim() == 3:  # noqa: PLR2004
            images = images.unsqueeze(0)
        images = images.permute(0, 3, 1, 2)
    elif images.dim() == 3:  # noqa: PLR2004
        images = images.unsqueeze(0)

    _, _, cur_height, cur_width = images.shape

    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)

    resized_images = F.interpolate(
        images,
        size=(resized_height, resized_width),
        mode=mode,
        align_corners=False if mode == "bilinear" else None,
    )

    if images.dtype == torch.uint8:
        resized_images = torch.round(resized_images).clamp(0, 255).to(torch.uint8)
    elif images.dtype == torch.float32:
        resized_images = resized_images.clamp(0.0, 1.0)
    else:
        msg = f"Unsupported image dtype: {images.dtype}"
        raise ValueError(msg)

    pad_h0, remainder_h = divmod(height - resized_height, 2)
    pad_h1 = pad_h0 + remainder_h
    pad_w0, remainder_w = divmod(width - resized_width, 2)
    pad_w1 = pad_w0 + remainder_w

    constant_value = 0 if images.dtype == torch.uint8 else 0.0
    padded_images = F.pad(
        resized_images,
        (pad_w0, pad_w1, pad_h0, pad_h1),
        mode="constant",
        value=constant_value,
    )

    if channels_last:
        padded_images = padded_images.permute(0, 2, 3, 1)

    return padded_images
