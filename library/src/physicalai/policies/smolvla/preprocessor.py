# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Copyright 2025 HuggingFace Inc. team.
# SPDX-License-Identifier: Apache-2.0

"""Preprocessor for SmolVLA model.

This module provides preprocessing functionality for transforming observations
and actions into the format expected by SmolVLA model.

Handles:
- Image resizing and normalization
- State/action normalization
- State/action padding to max dimensions
- Language tokenization
- Output denormalization
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812

from physicalai.data import Feature, FeatureType, NormalizationParameters
from physicalai.data.constants import IMAGE_MASKS, TOKENIZED_PROMPT, TOKENIZED_PROMPT_MASK
from physicalai.data.observation import ACTION, EXTRA, IMAGES, STATE, TASK, Observation
from physicalai.policies.utils.normalization import (
    FeatureNormalizeTransform,
    NormalizationType,
    normalize_rtc_prev_action_chunk,
)

logger = logging.getLogger(__name__)


NORM_MAP = {
    FeatureType.STATE: NormalizationType.MEAN_STD,
    FeatureType.ACTION: NormalizationType.MEAN_STD,
}


class SmolVLAPreprocessor(torch.nn.Module):
    """Preprocessor for SmolVLA model inputs.

    Transforms observations and actions into the format expected by SmolVLAModel:
    1. Resizes images to target resolution with padding
    2. Normalizes images to [-1, 1]
    3. Normalizes state/action using quantile or z-score normalization
    4. Pads state/action to max dimensions
    5. Tokenizes language prompts

    Args:
        max_state_dim: Maximum state dimension for padding.
        max_action_dim: Maximum action dimension for padding.
        action_horizon: Number of action steps to predict.
        image_resolution: Target image resolution (height, width).
        use_quantile_norm: Whether to use quantile normalization (Pi0.5 default).
        stats: Normalization statistics dict.
        tokenizer_name: HuggingFace tokenizer name.
        max_token_len: Maximum tokenized prompt length.

    Example:
        >>> preprocessor = Pi0Preprocessor(
        ...     max_state_dim=32,
        ...     max_action_dim=32,
        ...     stats=dataset_stats,
        ... )
        >>> batch = preprocessor(raw_batch)
    """

    def __init__(
        self,
        max_state_dim: int = 32,
        max_action_dim: int = 32,
        image_resolution: tuple[int, int] = (512, 512),
        image_key_reorder_map: dict[str, int] | None = None,
        num_cameras: int = 0,
        features: dict[str, Feature] | None = None,
        max_token_len: int = 48,
        tokenizer_name: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        padding: str = "max_length",
    ) -> None:
        """Initialize the SmolVLA preprocessor.

        Args:
            max_state_dim: Maximum dimension for state vectors. Defaults to 32.
            max_action_dim: Maximum dimension for action vectors. Defaults to 32.
            image_resolution: Target resolution for input images as (height, width).
                Defaults to (512, 512).
            image_key_reorder_map: Optional mapping from source image keys to target
                camera indices used for deterministic ordering. When the batch holds a
                single unnamed image under ``images``, a single-entry map applies to it.
            num_cameras: Total number of camera slots expected by the model. Slots left
                unfilled by the batch image keys are filled with masked dummy images.
                Values <= 0 keep only the batch cameras, without any dummy images.
            features: Dictionary mapping feature names to Feature objects for
                normalization. If None, no normalization is applied. Defaults to None.
            max_token_len: Maximum length of tokenized text sequences. Defaults to 48.
            tokenizer_name: HuggingFace tokenizer identifier to use for text
                processing. Defaults to "HuggingFaceTB/SmolVLM2-500M-Video-Instruct".
            padding: Padding strategy for tokenization. Defaults to "longest".
        """
        super().__init__()

        self.max_state_dim = max_state_dim
        self.max_action_dim = max_action_dim
        self.image_resolution = image_resolution
        self.image_key_reorder_map = {
            key if key.startswith(f"{IMAGES}.") else f"{IMAGES}.{key}": order
            for key, order in (image_key_reorder_map or {}).items()
        }
        self.num_cameras = num_cameras
        self.max_token_len = max_token_len
        self.tokenizer_name = tokenizer_name
        self.padding = padding
        self._tokenizer = None

        if features is not None:
            self._state_action_normalizer = FeatureNormalizeTransform(features, NORM_MAP)
        else:
            self._state_action_normalizer = torch.nn.Identity()

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Process a batch by applying newline processing, tokenization, and normalization.

        Args:
            batch: A dictionary containing input data with keys including TASK and STATE.
                TASK is used for tokenization and STATE determines the target device.

        Returns:
            A dictionary containing the processed batch with added 'tokenized_prompt'
            and 'tokenized_prompt_mask' tensors, after applying state-action normalization.
        """
        batch = self._newline_processor(batch)

        tokens, masks = self._tokenize(batch[TASK])
        batch[TOKENIZED_PROMPT] = tokens.to(batch[STATE].device)
        batch[TOKENIZED_PROMPT_MASK] = masks.to(batch[STATE].device)

        batch = self._preprocess_images(batch)

        batch = self._state_action_normalizer(batch)
        return normalize_rtc_prev_action_chunk(batch, self._state_action_normalizer)

    def _camera_slot_layout(self, batch_img_keys: list[str]) -> list[str | None]:
        """Resolve the camera slot layout for a batch.

        Args:
            batch_img_keys: Flattened image keys present in the batch.

        Returns:
            List of camera slots, where each entry is either a batch image key or
            ``None`` for a slot that must be filled with an empty camera.

        Raises:
            ValueError: If ``image_key_reorder_map`` is set and its keys do not match
                the batch image keys exactly, or if the resolved slots do not fit into
                ``num_cameras``. A single-entry map is exempt from the name check when
                the batch holds one unnamed image.
        """
        if self.image_key_reorder_map:
            # An unnamed single image cannot be matched by name, so a single-entry map applies to it.
            if batch_img_keys == [IMAGES] and len(self.image_key_reorder_map) == 1:
                slot_by_key = {IMAGES: next(iter(self.image_key_reorder_map.values()))}
            elif set(self.image_key_reorder_map.keys()) != set(batch_img_keys):
                msg = (
                    "image_key_reorder_map keys must match the batch image keys exactly. "
                    f"Expected {sorted(self.image_key_reorder_map.keys())}, got {sorted(batch_img_keys)}."
                )
                raise ValueError(msg)
            else:
                slot_by_key = {key: self.image_key_reorder_map[key] for key in batch_img_keys}
        else:
            slot_by_key = {key: index for index, key in enumerate(batch_img_keys)}

        if self.num_cameras <= 0:
            ordered_keys = sorted(batch_img_keys, key=lambda key: slot_by_key[key])
            return list(ordered_keys)

        if any(slot >= self.num_cameras for slot in slot_by_key.values()):
            msg = (
                f"num_cameras={self.num_cameras} is too small for the resolved camera slots "
                f"{sorted(slot_by_key.values())} of image keys {sorted(batch_img_keys)}."
            )
            raise ValueError(msg)

        layout: list[str | None] = [None] * self.num_cameras
        for key, slot in slot_by_key.items():
            layout[slot] = key
        return layout

    def _preprocess_images(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Apply SmolVLA preprocessing to the images.

        This method processes image tensors from a batch by:
        1. Extracting the last frame if the input is a 5D tensor (video sequence)
        2. Optionally resizing images with padding to maintain aspect ratio
        3. Converting pixel values from [0.0, 1.0] range to [-1.0, 1.0] range as required by SigLIP
        4. Extracting or creating padding masks for each image
        5. Filling camera slots left unused by the batch with masked dummy images

        Args:
            batch: A dictionary containing image tensors and optional padding masks.
                Image tensors should be 4D (B, C, H, W) or 5D (B, T, C, H, W).
                Optional padding masks are stored with keys prefixed by EXTRA.

        Returns:
            A dictionary containing the processed batch with added 'images'
            and 'image_masks' tensors, after applying image preprocessing.
        """
        images: list[torch.Tensor | None] = []
        img_masks: list[torch.Tensor | None] = []

        batch_img_keys = Observation.get_flattened_keys(batch, IMAGES)
        batch_img_keys = [key for key in batch_img_keys if "is_pad" not in key]

        max_image_dim = 5
        for key in self._camera_slot_layout(batch_img_keys):
            if key is None:
                images.append(None)
                img_masks.append(None)
                continue

            img = batch[key][:, -1, :, :, :] if batch[key].ndim == max_image_dim else batch[key]
            batch.pop(key)
            if self.image_resolution is not None:
                img = self._resize_with_pad(img, *self.image_resolution, pad_value=0)

            img = img * 2.0 - 1.0

            bsize = img.shape[0]
            device = img.device
            if EXTRA + f".{key}_padding_mask" in batch:
                mask = batch[EXTRA + f".{key}_padding_mask"].bool()
                batch.pop(EXTRA + f".{key}_padding_mask")
            else:
                mask = torch.ones(bsize, dtype=torch.bool, device=device)

            images.append(img)
            img_masks.append(mask)

        reference_img = next((img for img in images if img is not None), None)
        if reference_img is None:
            batch[IMAGES] = torch.empty(0, device=batch[STATE].device)
            batch[IMAGE_MASKS] = torch.empty(0, device=batch[STATE].device)
            return batch

        reference_mask = next(mask for mask in img_masks if mask is not None)
        batch[IMAGES] = torch.stack(
            [torch.full_like(reference_img, -1.0) if img is None else img for img in images],
            dim=0,
        )
        batch[IMAGE_MASKS] = torch.stack(
            [torch.zeros_like(reference_mask) if mask is None else mask for mask in img_masks],
            dim=0,
        )

        return batch

    @staticmethod
    def _normalize_camera_name(name: str) -> str:
        """Normalize full image keys to camera suffix names.

        Args:
            name: Image key or camera name.

        Returns:
            Camera name with any leading image-key prefix removed.
        """
        if name.startswith(f"{IMAGES}."):
            return name[len(f"{IMAGES}.") :]
        return name

    @staticmethod
    def _newline_processor(batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Ensure task descriptions end with newline character.

        Args:
            batch: Input batch dict containing 'extra' with 'task'.

        Returns:
            Updated batch with newline-terminated 'task'.
        """
        if TASK not in batch:
            return batch

        task = batch[TASK]
        if task is None:
            batch[TASK] = "\n"
            return batch

        new_batch = dict(batch)
        # Handle both string and list of strings
        if isinstance(task, str):
            # Single string: add newline if not present
            if not task.endswith("\n"):
                new_batch[TASK] = f"{task}\n"
        elif isinstance(task, list) and all(isinstance(t, str) for t in task):
            # List of strings: add newline to each if not present
            new_batch[TASK] = [t if t.endswith("\n") else f"{t}\n" for t in task]
        # If task is neither string nor list of strings, leave unchanged

        return new_batch

    def _tokenize(self, text: str | list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokenize text prompts.

        Args:
            text: Text string or list of strings.

        Returns:
            Tuple of (token_ids, attention_mask).
        """
        if isinstance(text, str):
            text = [text]

        encoded = self.tokenizer(
            text,
            max_length=self.max_token_len,
            truncation=True,
            padding=self.padding,
            return_tensors="pt",
        )

        return encoded["input_ids"], encoded["attention_mask"].bool()

    @property
    def tokenizer(self) -> Any:  # noqa: ANN401
        """Lazy-load tokenizer.

        Raises:
            ImportError: If transformers library is not installed.
        """
        if self._tokenizer is None:
            try:
                from transformers import AutoTokenizer  # noqa: PLC0415

                # Revision pinned for reproducibility and security
                self._tokenizer = AutoTokenizer.from_pretrained(
                    self.tokenizer_name,
                    revision="7b375e1b73b11138ff12fe22c8f2822d8fe03467",
                    use_fast=True,
                    padding_side="right",
                )
            except ImportError as e:
                msg = "Tokenizer requires transformers. Install with: pip install transformers"
                raise ImportError(msg) from e
        return self._tokenizer

    @staticmethod
    def _resize_with_pad(img: torch.Tensor, width: int, height: int, pad_value: int = -1) -> torch.Tensor:
        # assume no-op when width height fits already
        img_dim = 4
        if img.ndim != img_dim:
            msg = f"(b,c,h,w) expected, but {img.shape}"
            raise ValueError(msg)

        cur_height, cur_width = img.shape[2:]

        ratio = max(cur_width / width, cur_height / height)
        resized_height = int(cur_height / ratio)
        resized_width = int(cur_width / ratio)
        resized_img = F.interpolate(
            img,
            size=(resized_height, resized_width),
            mode="bilinear",
            align_corners=False,
        )

        pad_height = max(0, int(height - resized_height))
        pad_width = max(0, int(width - resized_width))

        # pad on left and top of image
        return F.pad(resized_img, (pad_width, 0, pad_height, 0), value=pad_value)


class SmolVLAPostprocessor(torch.nn.Module):
    """Postprocessor for SmolVLA model outputs.

    Transforms model outputs back to the original action space:
    1. Truncates to actual action dimension
    2. Denormalizes using dataset statistics

    Args:
        action_dim: Actual action dimension (before padding).
        max_action_dim: Padded action dimension.
        use_quantile_norm: Whether quantile normalization was used.
        stats: Normalization statistics dict.
    """

    def __init__(
        self,
        features: dict[str, Feature] | None = None,
    ) -> None:
        """Initialize the preprocessor.

        Args:
            features: A dictionary mapping feature names to Feature objects.
                If provided, action features will be extracted and used to create
                a denormalizer transform. If None, an identity transform is used
                for action denormalization.
        """
        super().__init__()

        if features is not None:
            action_features = {k: v for k, v in features.items() if v.ftype == FeatureType.ACTION}
            self._action_denormalizer = FeatureNormalizeTransform(action_features, NORM_MAP, inverse=True)
        else:
            self._action_denormalizer = torch.nn.Identity()

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Process a batch by denormalizing actions if present.

        Args:
            batch: A dictionary containing batch data. May optionally contain
                an ACTION key with action values to be denormalized.

        Returns:
            A dictionary with the same structure as the input batch, but with
            action values denormalized if they were present.
        """
        batch = dict(batch)
        if ACTION in batch:
            batch[ACTION] = self._action_denormalizer({ACTION: batch[ACTION]})[ACTION]
        return batch


def mean_std_for_feature(feature: Feature) -> dict[str, Any]:
    """Return feature statistics with identity defaults for missing values."""
    norm = feature.normalization_data
    return {
        "mean": norm.mean if norm is not None and norm.mean is not None else torch.zeros(feature.shape or ()).tolist(),
        "std": norm.std if norm is not None and norm.std is not None else torch.ones(feature.shape or ()).tolist(),
    }


def make_smolvla_preprocessors(
    max_state_dim: int = 32,
    max_action_dim: int = 32,
    features: list[Feature] | None = None,
    *,
    image_resolution: tuple[int, int] = (512, 512),
    image_key_reorder_map: dict[str, int] | None = None,
    num_cameras: int = 0,
    max_token_len: int = 48,
    token_pad_type: str = "longest",  # noqa: S107
    tokenizer_name: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
) -> tuple[SmolVLAPreprocessor, SmolVLAPostprocessor]:
    """Create preprocessor and postprocessor pair.

    Args:
        max_state_dim: Maximum state dimension.
        max_action_dim: Maximum action dimension.
        features: Ordered policy features; state and action features drive mean/std normalization.
        image_resolution: Target image resolution.
        image_key_reorder_map: Optional mapping from source image keys to policy camera indices.
        num_cameras: Total number of camera slots; unused slots are filled with masked dummy images.
        max_token_len: Maximum token length.
        token_pad_type: Padding strategy for tokenization ("longest" or "max_length").\
        tokenizer_name: HuggingFace tokenizer name.

    Returns:
        Tuple of (preprocessor, postprocessor).
    """
    normalized: dict[str, Feature] = {}
    for feature in features or []:
        if feature.ftype not in {FeatureType.STATE, FeatureType.ACTION}:
            continue
        name = STATE if feature.ftype is FeatureType.STATE else ACTION
        # Only mean/std buffers, so the processors' state_dict layout stays stable.
        normalized[name] = replace(
            feature,
            name=name,
            normalization_data=NormalizationParameters(**mean_std_for_feature(feature)),
        )

    preprocessor = SmolVLAPreprocessor(
        max_state_dim=max_state_dim,
        max_action_dim=max_action_dim,
        image_resolution=image_resolution,
        image_key_reorder_map=image_key_reorder_map,
        num_cameras=num_cameras,
        features=normalized,
        max_token_len=max_token_len,
        padding=token_pad_type,
        tokenizer_name=tokenizer_name,
    )

    postprocessor = SmolVLAPostprocessor(
        features=normalized,
    )

    return preprocessor, postprocessor
