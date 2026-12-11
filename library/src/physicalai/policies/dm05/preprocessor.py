# Copyright 2026 Dexmal and The HuggingFace Inc. team.

# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pre- and postprocessing for the DM0.5 policy.

Handles:
- Gemma3 chat prompt construction with one image block per camera
- Optional state normalization and discretization into prompt text
- Image letterboxing, resizing and scaling to ``[-1, 1]``
- Tokenization with the checkpoint's Gemma3 tokenizer
- Action denormalization
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from physicalai.data import Feature, FeatureType, NormalizationParameters
from physicalai.data.constants import NOISE, TOKENIZED_PROMPT, TOKENIZED_PROMPT_MASK
from physicalai.data.observation import ACTION, IMAGES, STATE, TASK
from physicalai.policies.utils.normalization import FeatureNormalizeTransform, NormalizationType

if TYPE_CHECKING:
    from collections.abc import Sequence

    from transformers import PreTrainedTokenizerBase

IMAGE_TOKEN = "<image_soft_token>"  # noqa: S105  # Gemma3 placeholder token, not a secret
NUM_STATE_BINS = 256
# Each camera adds its placeholders plus <start_of_image>, <end_of_image> and two "\n\n" tokens.
_IMAGE_BLOCK_EXTRA_TOKENS = 4
# Room for the chat template, task, labels and state; 2 cameras then need 640 tokens.
_PROMPT_TEXT_TOKENS = 120
_PROMPT_LENGTH_MULTIPLE = 64
_CAMERA_LABELS = {
    "images_1": "Head image: ",
    "images_2": "Left wrist image: ",
    "images_3": "Right wrist image: ",
    "front": "Head image: ",
    "cam_high": "Head image: ",
    "wrist": "Left wrist image: ",
    "left_wrist": "Left wrist image: ",
    "cam_left_wrist": "Left wrist image: ",
    "right_wrist": "Right wrist image: ",
    "cam_right_wrist": "Right wrist image: ",
}
_NORM_MAP = {FeatureType.STATE: NormalizationType.QUANTILES, FeatureType.ACTION: NormalizationType.QUANTILES}


def camera_label(camera_name: str) -> str:
    """Return the prompt label DM0.5 uses for a camera.

    Args:
        camera_name: Camera key, with or without the ``observation.images.`` prefix.

    Returns:
        A label such as ``"Head image: "``.
    """
    short_name = camera_name.rsplit(".", 1)[-1]
    if label := _CAMERA_LABELS.get(short_name):
        return label
    return " ".join(short_name.replace("_", " ").split()).capitalize() + " image: "


def default_prompt_length(num_cameras: int, image_seq_length: int = 256) -> int:
    """Return a fixed prompt length that fits ``num_cameras`` images and a short task.

    Upstream LeRobot pads each batch dynamically. The exported graph needs a
    static length, so this budgets the image blocks plus a text allowance and
    rounds up to a multiple of 64.

    Returns:
        The prompt length in tokens.
    """
    budget = num_cameras * (image_seq_length + _IMAGE_BLOCK_EXTRA_TOKENS) + _PROMPT_TEXT_TOKENS
    return -(-budget // _PROMPT_LENGTH_MULTIPLE) * _PROMPT_LENGTH_MULTIPLE


def build_dm05_prompt(
    task: str,
    labels: Sequence[str],
    *,
    image_seq_length: int = 256,
    state_bins: Sequence[int] | None = None,
) -> str:
    """Render the Gemma3 chat prompt that DM0.5 was trained on.

    The text matches the checkpoint's chat template output, without the leading
    ``<bos>`` that the tokenizer adds.

    Args:
        task: Language instruction.
        labels: Prompt label for each camera, in camera order.
        image_seq_length: Image placeholder tokens per camera.
        state_bins: Discretized state, or ``None`` to leave the state out.

    Returns:
        The prompt text.
    """
    task = task.strip()
    image_block = f"\n\n<start_of_image>{IMAGE_TOKEN * image_seq_length}<end_of_image>\n\n"
    text = f"Overall speed: 0.5\nTask: {task}{'' if task.endswith('.') else '.'}\n"
    parts = [(text + labels[0]).strip() + image_block]
    parts.extend(label.strip() + image_block for label in labels[1:])
    if state_bins is not None:
        parts.append(("States: " + " ".join(str(int(v)) for v in state_bins)).strip())
    return "<start_of_turn>user\n" + "".join(parts) + "<end_of_turn>\n<start_of_turn>model\n"


def discretize_state(state: np.ndarray) -> np.ndarray:
    """Map normalized state in ``[-1, 1]`` to integer bins in ``[0, 255]``.

    Returns:
        Integer bins with the shape of ``state``.
    """
    clipped = np.clip(state, -1.0, 1.0)
    return np.floor((clipped + 1.0) / 2.0 * (NUM_STATE_BINS - 1)).astype(np.int64)


def task_list(task: str | Sequence[str] | None, batch_size: int, default_task: str) -> list[str]:
    """Broadcast a task prompt to the batch.

    Blank tasks fall back to ``default_task``, as upstream does.

    Returns:
        One prompt per sample.

    Raises:
        ValueError: If a task sequence cannot be broadcast to ``batch_size``.
    """
    if task is None:
        return [default_task] * batch_size
    if isinstance(task, str):
        return [task.strip() or default_task] * batch_size
    tasks = [str(t).strip() or default_task for t in task]
    if len(tasks) == 1:
        return tasks * batch_size
    if len(tasks) != batch_size:
        msg = f"Cannot broadcast {len(tasks)} tasks to batch size {batch_size}."
        raise ValueError(msg)
    return tasks


def _letterbox_resize(images: torch.Tensor, resolution: tuple[int, int]) -> torch.Tensor:
    """Pad images to a centred square with zeros, then resize them bilinearly.

    Args:
        images: ``(B, C, H, W)`` float images in ``[0, 1]``.
        resolution: Target ``(height, width)``.

    Returns:
        ``(B, C, *resolution)`` images.
    """
    height, width = images.shape[-2:]
    side = max(height, width)
    pad_h, pad_w = side - height, side - width
    if pad_h or pad_w:
        images = F.pad(images, (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2))
    if (side, side) != tuple(resolution):
        images = F.interpolate(images, size=resolution, mode="bilinear", align_corners=False, antialias=True)
    return images


class DM05Preprocessor(torch.nn.Module):
    """Turn an observation batch into DM0.5 model inputs.

    Args:
        tokenizer: Gemma3 tokenizer from the checkpoint's ``dm05_processor`` folder.
        camera_names: Camera names in prompt order, e.g. ``("front", "wrist")``.
        camera_labels: Prompt labels per camera. Derived from ``camera_names`` when empty.
        features: State features with quantile stats. Required when ``add_state``.
        image_resolution: Vision input ``(height, width)``.
        image_seq_length: Image placeholder tokens per camera.
        max_token_len: Fixed padded prompt length.
        add_state: Whether the prompt includes the discretized state.
        default_task: Prompt used when the batch has no task.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        camera_names: Sequence[str],
        *,
        camera_labels: Sequence[str] = (),
        features: dict[str, Feature] | None = None,
        image_resolution: tuple[int, int] = (448, 448),
        image_seq_length: int = 256,
        max_token_len: int = 640,
        add_state: bool = False,
        default_task: str = "Execute the robot action.",
    ) -> None:
        """Initialize the DM0.5 preprocessor.

        Raises:
            ValueError: If ``add_state`` is set without state stats.
        """
        super().__init__()
        self.tokenizer = tokenizer
        self.camera_names = list(camera_names)
        self.camera_labels = list(camera_labels) or [camera_label(name) for name in self.camera_names]
        self.image_resolution = tuple(image_resolution)
        self.image_seq_length = image_seq_length
        self.max_token_len = max_token_len
        self.add_state = add_state
        self.default_task = default_task
        state_features = {k: v for k, v in (features or {}).items() if v.ftype == FeatureType.STATE}
        if add_state and not state_features:
            msg = "add_state=True requires state quantile stats."
            raise ValueError(msg)
        self._state_normalizer = FeatureNormalizeTransform(state_features, _NORM_MAP) if add_state else None

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Build ``tokenized_prompt``, ``tokenized_prompt_mask`` and ``images``.

        Args:
            batch: Flattened observation dict with ``images.<camera>`` (or
                ``images`` for one camera) as ``(B, C, H, W)`` tensors in
                ``[0, 1]``, an optional ``task``, and ``state`` when ``add_state``.

        Returns:
            Dict with ``tokenized_prompt`` ``(B, L)`` int64,
            ``tokenized_prompt_mask`` ``(B, L)`` bool and ``images``
            ``(n_cams, B, 3, H, W)`` in ``[-1, 1]``, plus ``noise`` when the batch has it.
        """
        images = torch.stack([self._prepare_image(self._camera_tensor(batch, name)) for name in self.camera_names])
        batch_size, device = images.shape[1], images.device

        state_bins = None
        if self._state_normalizer is not None:
            state = batch[STATE]
            state = state[:, -1] if state.ndim > 2 else state  # noqa: PLR2004
            normalized = self._state_normalizer({STATE: state.float()})[STATE]
            state_bins = discretize_state(normalized.cpu().numpy())

        prompts = [
            build_dm05_prompt(
                task,
                self.camera_labels,
                image_seq_length=self.image_seq_length,
                state_bins=None if state_bins is None else state_bins[i],
            )
            for i, task in enumerate(task_list(batch.get(TASK), batch_size, self.default_task))
        ]
        tokens, mask = self.tokenize(prompts)
        outputs = {TOKENIZED_PROMPT: tokens.to(device), TOKENIZED_PROMPT_MASK: mask.to(device), IMAGES: images}
        if batch.get(NOISE) is not None:
            outputs[NOISE] = batch[NOISE]
        return outputs

    def tokenize(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokenize prompts to the fixed padded length.

        Returns:
            Token ids ``(B, max_token_len)`` int64 and the boolean attention mask.

        Raises:
            ValueError: If a prompt is longer than ``max_token_len``.
        """
        encoded = self.tokenizer(prompts, add_special_tokens=True, padding=False)
        lengths = [len(ids) for ids in encoded["input_ids"]]
        if max(lengths) > self.max_token_len:
            msg = (
                f"DM0.5 prompt has {max(lengths)} tokens; tokenizer_max_length={self.max_token_len}. "
                "Shorten the task or raise tokenizer_max_length."
            )
            raise ValueError(msg)
        tokens = torch.zeros(len(prompts), self.max_token_len, dtype=torch.long)
        for i, ids in enumerate(encoded["input_ids"]):
            tokens[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        mask = torch.arange(self.max_token_len)[None] < torch.tensor(lengths)[:, None]
        return tokens, mask

    @staticmethod
    def _camera_tensor(batch: dict[str, Any], name: str) -> torch.Tensor:
        key = f"{IMAGES}.{name}"
        if key in batch:
            return batch[key]
        if IMAGES in batch and isinstance(batch[IMAGES], torch.Tensor):
            return batch[IMAGES]
        msg = f"Observation has no image for camera {name!r} (expected key {key!r})."
        raise KeyError(msg)

    def _prepare_image(self, image: torch.Tensor) -> torch.Tensor:
        image = image[:, -1] if image.ndim == 5 else image  # noqa: PLR2004
        if image.shape[-1] == 3 and image.shape[1] != 3:  # noqa: PLR2004
            image = image.permute(0, 3, 1, 2)
        image = image.float() / 255.0 if image.dtype == torch.uint8 else image.float()
        return _letterbox_resize(image, cast("tuple[int, int]", self.image_resolution)) * 2.0 - 1.0


class DM05Postprocessor(torch.nn.Module):
    """Denormalize predicted actions with the checkpoint's quantile stats.

    Args:
        features: Action feature with quantile stats.
    """

    def __init__(self, features: dict[str, Feature]) -> None:
        """Initialize the DM0.5 postprocessor."""
        super().__init__()
        action_features = {k: v for k, v in features.items() if v.ftype == FeatureType.ACTION}
        self._action_denormalizer = FeatureNormalizeTransform(action_features, _NORM_MAP, inverse=True)

    def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Denormalize ``batch["action"]``.

        Returns:
            Batch with denormalized actions.
        """
        batch = dict(batch)
        if ACTION in batch:
            batch[ACTION] = self._action_denormalizer({ACTION: batch[ACTION]})[ACTION]
        return batch


def stats_to_features(stats: dict[str, dict[str, Any]]) -> dict[str, Feature]:
    """Convert ``dataset_stats`` into normalization features keyed by batch name.

    Returns:
        ``{"state": Feature, "action": Feature}`` for the entries that exist.
    """
    features: dict[str, Feature] = {}
    for key, ftype, name in (("observation.state", FeatureType.STATE, STATE), (ACTION, FeatureType.ACTION, ACTION)):
        stat = stats.get(key)
        if stat is None or "q01" not in stat:
            continue
        features[name] = Feature(
            name=name,
            ftype=ftype,
            shape=tuple(stat["shape"]),
            normalization_data=NormalizationParameters(q01=stat["q01"], q99=stat["q99"]),
        )
    return features
