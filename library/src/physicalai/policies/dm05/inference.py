# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Runtime preprocessor for exported DM0.5 models.

An exported DM0.5 manifest references :class:`DM05InferencePreprocessor` by
``class_path``. It mirrors :class:`~physicalai.policies.dm05.preprocessor.DM05Preprocessor`
with NumPy and OpenCV, and leaves tokenization to the ``ov_tokenizer`` step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from physicalai.inference.constants import IMAGES, NOISE, STATE, TASK
from physicalai.inference.preprocessors.base import Preprocessor

from .preprocessor import build_dm05_prompt, camera_label, discretize_state, task_list

if TYPE_CHECKING:
    from collections.abc import Sequence


class DM05InferencePreprocessor(Preprocessor):
    """Build DM0.5 prompts, images and start noise for Runtime inference.

    Args:
        camera_names: Camera names in prompt order, e.g. ``["front", "wrist"]``.
        camera_labels: Prompt labels per camera. Derived from ``camera_names`` when empty.
        image_resolution: Vision input ``[height, width]``.
        image_seq_length: Image placeholder tokens per camera.
        add_state: Whether the prompt includes the discretized state. The state
            must already be normalized to ``[-1, 1]`` by a ``normalize`` step.
        default_task: Prompt used when the observation has no task.
        noise_shape: Per-sample ``[chunk_size, max_action_dim]`` start noise, or
            ``None`` when the export starts from zeros.
        seed: Seed for the noise generator. ``None`` draws a fresh seed.
    """

    def __init__(
        self,
        camera_names: Sequence[str],
        camera_labels: Sequence[str] = (),
        image_resolution: Sequence[int] = (448, 448),
        image_seq_length: int = 256,
        *,
        add_state: bool = False,
        default_task: str = "Execute the robot action.",
        noise_shape: Sequence[int] | None = None,
        seed: int | None = None,
    ) -> None:
        """Initialize the DM0.5 Runtime preprocessor."""
        super().__init__()
        self._camera_names = list(camera_names)
        self._camera_labels = list(camera_labels) or [camera_label(name) for name in self._camera_names]
        self._image_resolution = (int(image_resolution[0]), int(image_resolution[1]))
        self._image_seq_length = image_seq_length
        self._add_state = add_state
        self._default_task = default_task
        self._noise_shape = tuple(noise_shape) if noise_shape is not None else None
        self._rng = np.random.default_rng(seed)

    def __call__(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Replace camera images and the task with DM0.5 model inputs.

        Args:
            inputs: Observation dict with ``images.<camera>`` (or ``images``)
                arrays of shape ``(B, C, H, W)``, an optional ``task``, and
                ``state`` when ``add_state`` is set.

        Returns:
            The dict with ``images`` ``(n_cams, B, 3, H, W)`` float32 in
            ``[-1, 1]``, ``task`` as a list of prompts, and ``noise`` when
            ``noise_shape`` is set and the inputs carry none.
        """
        images = np.stack([self._prepare_image(self._camera_array(inputs, name)) for name in self._camera_names])
        for name in self._camera_names:
            inputs.pop(f"{IMAGES}.{name}", None)
        inputs[IMAGES] = images
        batch_size = images.shape[1]

        state_bins = None
        if self._add_state:
            state = np.asarray(inputs[STATE])
            state_bins = discretize_state(state[:, -1] if state.ndim > 2 else state)  # noqa: PLR2004

        inputs[TASK] = [
            build_dm05_prompt(
                task,
                self._camera_labels,
                image_seq_length=self._image_seq_length,
                state_bins=None if state_bins is None else state_bins[i],
            )
            for i, task in enumerate(task_list(inputs.get(TASK), batch_size, self._default_task))
        ]

        if self._noise_shape is not None and NOISE not in inputs:
            inputs[NOISE] = self._rng.standard_normal((batch_size, *self._noise_shape), dtype=np.float32)
        return inputs

    @staticmethod
    def _camera_array(inputs: dict[str, Any], name: str) -> np.ndarray:
        value = inputs.get(IMAGES)
        if isinstance(value, dict) and name in value:
            return np.asarray(value[name])
        if f"{IMAGES}.{name}" in inputs:
            return np.asarray(inputs[f"{IMAGES}.{name}"])
        if isinstance(value, np.ndarray):
            return value
        msg = f"Observation has no image for camera {name!r}."
        raise KeyError(msg)

    def _prepare_image(self, image: np.ndarray) -> np.ndarray:
        image = image[:, -1] if image.ndim == 5 else image  # noqa: PLR2004
        if image.shape[1] == 3:  # noqa: PLR2004
            image = np.transpose(image, (0, 2, 3, 1))
        image = image.astype(np.float32) / 255.0 if image.dtype == np.uint8 else image.astype(np.float32)

        height, width = image.shape[1:3]
        side = max(height, width)
        top, left = (side - height) // 2, (side - width) // 2
        square = np.zeros((image.shape[0], side, side, image.shape[3]), dtype=np.float32)
        square[:, top : top + height, left : left + width] = image

        target_h, target_w = self._image_resolution
        if (side, side) != (target_h, target_w):
            # INTER_AREA approximates the antialiased downscale of the torch path.
            interpolation = cv2.INTER_AREA if side > max(target_h, target_w) else cv2.INTER_LINEAR
            square = np.stack([cv2.resize(img, (target_w, target_h), interpolation=interpolation) for img in square])
        return np.transpose(square * 2.0 - 1.0, (0, 3, 1, 2))
