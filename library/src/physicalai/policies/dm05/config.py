# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Configuration for the DM0.5 policy.

DM0.5 (Dexmal) pairs a Gemma3-4B vision-language model with a Gemma3 action
expert that predicts action chunks by flow matching. Physical AI Studio ships
it for inference and export only.

Example (API):
    >>> from physicalai.policies.dm05 import DM05Config
    >>> config = DM05Config(chunk_size=10, n_action_steps=10)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from physicalai.config import Config

_VALID_DTYPES = {"bfloat16", "float32"}
_VALID_VARIANTS = {"dm05_4b"}


@dataclass(frozen=True)
class DM05Config(Config):
    """Configuration for the DM0.5 flow-matching VLA.

    Attributes:
        variant: Backbone variant. Only ``"dm05_4b"`` (a Gemma3-4B VLM plus a
            1024-wide, 34-layer Gemma3 action expert) is available. Defaults to
            ``"dm05_4b"``.
        dtype: Precision for model weights. Options: ``"bfloat16"``, ``"float32"``.
            Defaults to ``"bfloat16"``.
        chunk_size: Number of action steps predicted per inference. Defaults to 10.
        n_action_steps: Number of predicted steps executed before re-planning.
            Defaults to 10.
        max_action_dim: Action dimension of the core model. Dataset actions are
            zero-padded to this size. Defaults to 32.
        num_inference_steps: Euler steps used to integrate the flow. Defaults to 10.
        image_resolution: Gemma3 vision input resolution ``(height, width)``.
            Defaults to ``(448, 448)``.
        tokenizer_max_length: Fixed prompt length in tokens, including the image
            placeholder tokens (256 per camera). Prompts are right-padded to this
            length. A longer prompt raises an error instead of being truncated.
            Defaults to 640, which fits two cameras and a short task.
        camera_names: Cameras in prompt order, without the
            ``observation.images.`` prefix. When empty, the dataset's cameras
            are used in sorted order. Defaults to ``()``.
        add_state: Whether the prompt includes the discretized robot state.
            Defaults to ``False``.
        default_task: Task prompt used when an observation has none.
            Defaults to ``"Execute the robot action."``.
        camera_labels: Prompt label for each camera, in camera order. When empty,
            labels are derived from the camera names, as upstream does.
            Defaults to ``()``.
        use_random_input_noise: Whether inference starts from Gaussian noise.
            When ``False``, it starts from zeros, which makes runs deterministic.
            Defaults to ``True``.
    """

    variant: Literal["dm05_4b"] = "dm05_4b"
    dtype: Literal["bfloat16", "float32"] = "bfloat16"
    chunk_size: int = 10
    n_action_steps: int = 10
    max_action_dim: int = 32
    num_inference_steps: int = 10
    image_resolution: tuple[int, int] = (448, 448)
    tokenizer_max_length: int = 640
    add_state: bool = False
    default_task: str = "Execute the robot action."
    camera_names: tuple[str, ...] = ()
    camera_labels: tuple[str, ...] = ()
    use_random_input_noise: bool = True

    def __post_init__(self) -> None:
        """Validate configuration parameters after initialization.

        Raises:
            ValueError: If configuration parameters are invalid.
        """
        if self.variant not in _VALID_VARIANTS:
            msg = f"Invalid variant: {self.variant!r}. Expected one of {sorted(_VALID_VARIANTS)}."
            raise ValueError(msg)
        if self.dtype not in _VALID_DTYPES:
            msg = f"Invalid dtype: {self.dtype!r}. Expected one of {sorted(_VALID_DTYPES)}."
            raise ValueError(msg)
        if min(self.chunk_size, self.num_inference_steps, self.max_action_dim, self.tokenizer_max_length) <= 0:
            msg = "chunk_size, num_inference_steps, max_action_dim and tokenizer_max_length must be positive."
            raise ValueError(msg)
        if not 0 < self.n_action_steps <= self.chunk_size:
            msg = f"n_action_steps ({self.n_action_steps}) must be in [1, chunk_size={self.chunk_size}]."
            raise ValueError(msg)
