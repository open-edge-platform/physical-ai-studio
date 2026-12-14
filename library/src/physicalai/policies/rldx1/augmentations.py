# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Vendored from RLWRLD/RLDX-1 (Apache-2.0)

"""Image geometry and train-time augmentation for the RLDX-1 policy (torchvision-only).

:class:`AspectAreaResizeAndCrop` resizes an image so its area matches a target
budget (preserving aspect ratio), then center-crops both dimensions down to a
multiple of ``m_alignment``. The same deterministic transform is used at train
and eval time.

:class:`SharedColorJitter` is upstream's only train-time augmentation in every
released RLDX-1 / 1.1 config (no random crop, no rotation): a color jitter whose
random draw is shared by every view and frame of a sample.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F  # noqa: N812


class AspectAreaResizeAndCrop(nn.Module):
    """Aspect-preserving area-budget resize + ``m``-aligned center crop.

    Resizes the input so its area matches ``target_area`` (or ``min_area``
    when the input is smaller than that floor), preserving aspect ratio, then
    center-crops both dimensions down to the nearest multiple of
    ``m_alignment``. Works on PIL images or ``(..., H, W)`` tensors.
    """

    def __init__(
        self,
        target_area: float,
        m_alignment: int = 32,
        interpolation: v2.InterpolationMode = v2.InterpolationMode.BILINEAR,
        min_area: float | None = None,
    ) -> None:
        """Store the area budget, alignment multiple, interpolation and optional upscale floor."""
        super().__init__()
        self.target_area = target_area
        self.m_alignment = m_alignment
        self.interpolation = interpolation
        self.min_area = min_area

    def forward(self, inpt: torch.Tensor) -> torch.Tensor:
        """Resize ``inpt`` to the area budget then center-crop to an aligned size.

        Returns:
            The resized and cropped image (same type as ``inpt``).
        """
        orig_h, orig_w = F.get_size(inpt)

        # 1. Compute target scale: downscale only if over target_area, upscale only up to
        # min_area (never all the way to target_area); otherwise leave the size untouched.
        current_area = orig_h * orig_w
        min_area = self.min_area
        if min_area is not None and current_area < min_area:
            scale = math.sqrt(min_area / current_area)
        elif current_area > self.target_area:
            scale = math.sqrt(self.target_area / current_area)
        else:
            scale = 1.0

        resized_h = round(orig_h * scale)
        resized_w = round(orig_w * scale)

        # 2. Resize maintaining aspect ratio.
        inpt = F.resize(inpt, size=[resized_h, resized_w], interpolation=self.interpolation, antialias=True)

        # 3. Compute m-aligned center crop dimensions.
        crop_h = (resized_h // self.m_alignment) * self.m_alignment
        crop_w = (resized_w // self.m_alignment) * self.m_alignment

        # 4. Perform the center crop.
        return F.center_crop(inpt, output_size=[crop_h, crop_w])


def _factor_range(strength: float, name: str) -> tuple[float, float] | None:
    if strength < 0:
        msg = f"color jitter {name} must be >= 0, got {strength}."
        raise ValueError(msg)
    return (max(0.0, 1.0 - strength), 1.0 + strength) if strength > 0 else None


class SharedColorJitter(nn.Module):
    """Color jitter with one random draw shared by every image it is given.

    Mirrors upstream RLDX training: albumentations ``ColorJitter`` inside a
    ``ReplayCompose`` replayed over all views and frames of a sample, applied
    after the resize. Brightness, contrast and saturation factors are drawn from
    ``[max(0, 1 - s), 1 + s]``, the hue shift from ``[-hue, hue]``, and the four
    adjustments run in a random order.

    Args:
        brightness: Brightness jitter strength (upstream 0.3).
        contrast: Contrast jitter strength (upstream 0.4).
        saturation: Saturation jitter strength (upstream 0.5).
        hue: Hue jitter strength in ``[0, 0.5]`` (upstream 0.08).
    """

    def __init__(self, brightness: float, contrast: float, saturation: float, hue: float) -> None:
        """Store the factor ranges.

        Raises:
            ValueError: If a strength is negative or ``hue`` exceeds 0.5.
        """
        super().__init__()
        if not 0.0 <= hue <= 0.5:  # noqa: PLR2004
            msg = f"color jitter hue must be in [0, 0.5], got {hue}."
            raise ValueError(msg)
        self._ranges = (
            _factor_range(brightness, "brightness"),
            _factor_range(contrast, "contrast"),
            _factor_range(saturation, "saturation"),
            (-hue, hue) if hue > 0 else None,
        )
        self._ops = (F.adjust_brightness, F.adjust_contrast, F.adjust_saturation, F.adjust_hue)

    def forward(self, images: list[torch.Tensor]) -> list[torch.Tensor]:
        """Jitter every ``(3, H, W)`` uint8 image with the same freshly drawn parameters.

        Returns:
            The jittered images, in input order.
        """
        factors = [None if r is None else float(torch.empty(1).uniform_(r[0], r[1])) for r in self._ranges]
        order = torch.randperm(len(self._ops)).tolist()
        steps = [(self._ops[i], factor) for i in order if (factor := factors[i]) is not None]
        out = []
        for image in images:
            for op, factor in steps:
                image = op(image, factor)  # noqa: PLW2901
            out.append(image)
        return out
