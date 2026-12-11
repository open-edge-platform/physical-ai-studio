# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Data models for PyTorch policy introspection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol

from pydantic import BaseModel, Field, NonNegativeInt, model_validator

if TYPE_CHECKING:
    import numpy as np

VisionMapSource = Literal["attention", "activation"]
PadMode = Literal["center", "top_left", "none"]
SliceKind = Literal["camera", "state", "text", "self", "other"]


class ImageDimensions(Protocol):
    """Any object exposing integer ``height`` and ``width`` attributes."""

    @property
    def height(self) -> int:
        """Image height in pixels."""
        ...

    @property
    def width(self) -> int:
        """Image width in pixels."""
        ...


CameraSize = ImageDimensions | tuple[int, int]


def camera_aspect(size: CameraSize) -> float:
    """Return ``height / width`` for a ``(height, width)`` tuple or ``ImageDimensions`` object."""
    height, width = size if isinstance(size, tuple) else (size.height, size.width)
    return height / width


class VisionMapOptions(BaseModel):
    """Options controlling how vision/attention maps are aggregated and rendered."""

    source: VisionMapSource = "attention"
    layers: list[NonNegativeInt] | None = Field(default=None, min_length=2, max_length=2)
    head: Literal["mean", "auto"] | NonNegativeInt = "auto"
    include_self: bool = False
    """Include action self-attention in modality shares rather than normalizing over prefix tokens only."""
    include_head_gallery: bool = False
    """Also emit coarse per-(layer, head) thumbnails for manual head discovery."""

    @model_validator(mode="after")
    def validate_layer_order(self) -> VisionMapOptions:
        """Validate that the first requested layer index does not exceed the last.

        Returns:
            The validated options instance.

        Raises:
            ValueError: If ``layers[0] > layers[1]``.
        """
        if self.layers is not None and self.layers[0] > self.layers[1]:
            msg = "The first attention layer comes after the last"
            raise ValueError(msg)
        return self


class IntrospectionCapabilities(BaseModel):
    """What attention and vision introspection features a loaded Torch policy supports."""

    sources: list[VisionMapSource] = Field(default_factory=list)
    num_layers: int = 0
    num_heads: int = 0
    default_layers: list[NonNegativeInt] | None = Field(default=None, min_length=2, max_length=2)
    supports_modality: bool = False
    supports_tokens: bool = False


class TokenAttention(BaseModel):
    """Attention weight for one word in the prompt."""

    text: str
    weight: float
    share: float


class SelectedHead(BaseModel):
    """The attention layer and head chosen by auto-selection."""

    layer: int
    head: int
    score: float


class HeadThumbnail(BaseModel):
    """Coarse per-(layer, head) attention map for manual head exploration."""

    layer: int
    head: int
    score: float
    grid: list[list[float]]


class AttentionSnapshot(BaseModel):
    """Structured per-chunk model introspection payload."""

    vision_maps: dict[str, list[list[float]]] = Field(default_factory=dict)
    modality_shares: dict[str, float] = Field(default_factory=dict)
    token_attention: list[TokenAttention] = Field(default_factory=list)
    selected_heads: dict[str, SelectedHead] = Field(default_factory=dict)
    head_gallery: dict[str, list[HeadThumbnail]] = Field(default_factory=dict)


@dataclass(frozen=True)
class AttentionSlice:
    """One contiguous range of attention keys belonging to a modality or camera."""

    kind: SliceKind
    name: str
    start: int
    end: int
    grid_shape: tuple[int, int] | None = None
    pad_mode: PadMode = "center"


@dataclass
class CapturedText:
    """Prompt tokens captured from the policy preprocessor on the latest forward pass."""

    raw_text: str = ""
    token_ids: list[int] = field(default_factory=list)
    mask: list[bool] = field(default_factory=list)
    tokenizer: Any = None


@dataclass
class CapturedFrame:
    """Self-contained per-frame capture for offline storage and re-rendering."""

    layers: list[int]
    """Sorted attention layer indices matching axis 0 of ``attention``."""
    attention: np.ndarray | None
    """Stacked ``(L, H, K)`` float32 attention weights, or ``None`` if unavailable."""
    slices: list[AttentionSlice]
    """Attention key slices (cameras, state, prompt text, self) for ``attention``."""
    activations: dict[str, np.ndarray]
    """Per-camera normalized activation grids ``(h, w)`` float32, if vision taps were captured."""
    text_pieces: list[str]
    """Decoded token strings for the text slice (aligned with the text slice indices)."""
    text_slice_offset: int
    """Start index inside ``attention`` corresponding to ``text_pieces[0]``."""
    strip_prefix: str = ""
    """Optional prompt prefix to strip when aggregating ``text_pieces`` into words."""
