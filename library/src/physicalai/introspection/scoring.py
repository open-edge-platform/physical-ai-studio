# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared capture buffers, geometry helpers, and scoring for Torch policy introspection."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from physicalai.introspection.types import AttentionSlice, CapturedText, PadMode, TokenAttention

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

GENERIC_VISION_TAPS = frozenset({"backbone", "post_layernorm"})

# Minimum camera mass before a head's spatial focus counts in auto-selection.
MIN_CAMERA_MASS = 1e-4
EMA_ALPHA = 0.25
TOP_K_GALLERY = 16


@dataclass
class CapturedData:
    """Raw tensors collected by forward hooks during one inference call."""

    vision_outputs: list[Any] = field(default_factory=list)
    attention: dict[int, Any] = field(default_factory=dict)
    text: CapturedText = field(default_factory=CapturedText)
    extra: dict[str, Any] = field(default_factory=dict)
    persistent: dict[str, Any] = field(default_factory=dict)
    """Static model metadata discovered once at attach time (e.g. ACT config, empty_cameras); survives ``clear()``."""
    on_drain: list[Callable[[], None]] = field(default_factory=list)
    """Hook-owned per-chunk state reset callbacks run on every ``clear()``."""

    def clear(self) -> None:
        """Reset per-call captured tensors while keeping static model metadata."""
        self.vision_outputs.clear()
        self.attention.clear()
        self.text = CapturedText()
        self.extra.clear()
        for reset in self.on_drain:
            reset()


def head_focus_score(grid: np.ndarray) -> float:
    """Score one head's 2D camera map: high camera mass, low entropy, coherent multi-patch focus.

    Returns:
        Non-negative focus score favoring coherent multi-patch blobs over single-patch sinks.
    """
    grid_f = np.maximum(grid.astype(np.float32, copy=False), 0.0)
    mass = float(grid_f.sum())
    if mass < MIN_CAMERA_MASS:
        return 0.0
    p = (grid_f / mass).ravel()
    nonzero = p[p > 0]
    max_entropy = math.log(max(len(p), 2))
    entropy = float(-(nonzero * np.log(nonzero)).sum())
    concentration = max(0.0, 1.0 - entropy / max_entropy)
    peak = float(grid_f.max())
    # Zero-padded 3x3 box filter avoids replicating corner attention sinks across 4 of 9 cells.
    tensor = torch.from_numpy(grid_f).unsqueeze(0).unsqueeze(0)
    blurred_peak = float(F.avg_pool2d(tensor, kernel_size=3, stride=1, padding=1, count_include_pad=True).max())
    # A 1-patch sink has blurred_peak / peak = 1/9 (~0.11); a 3x3 coherent object blob has ~1.0.
    coherence = (blurred_peak / peak) ** 2 if peak > 0 else 0.0
    return mass * concentration * coherence


def aggregate_key_weights(stacked: np.ndarray, head: Literal["mean", "auto"] | int) -> np.ndarray:
    """Collapse ``(L, H, K)`` attention to ``(K,)`` according to the head option.

    Returns:
        One-dimensional key weights of shape ``(K,)``.
    """
    if isinstance(head, int) and 0 <= head < stacked.shape[1]:
        return stacked[:, head, :].mean(axis=0)
    return stacked.mean(axis=(0, 1))


def modality_shares(
    weights_1d: np.ndarray,
    slices: Sequence[AttentionSlice],
    *,
    include_self: bool,
) -> dict[str, float]:
    """Return normalized attention share per modality/camera (sums to 1.0)."""
    totals: dict[str, float] = {}
    for sl in slices:
        if sl.kind == "self" and not include_self:
            continue
        key = f"camera:{sl.name}" if sl.kind == "camera" else sl.name
        totals[key] = totals.get(key, 0.0) + float(np.maximum(weights_1d[sl.start : sl.end], 0.0).sum())
    grand = sum(totals.values())
    if grand <= 0:
        return {}
    return {k: round(v / grand, 4) for k, v in totals.items()}


def tokens_to_words(
    token_ids: list[int],
    weights: np.ndarray,
    tokenizer: Any,  # noqa: ANN401
    *,
    strip_prefix: str = "",
) -> list[TokenAttention]:
    """Merge subword tokens into readable words, summing each word's attention mass.

    Returns:
        Per-word attention entries with normalized weights and shares.
    """
    if not token_ids or len(weights) == 0:
        return []
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    convert = getattr(tokenizer, "convert_ids_to_tokens", None)
    raw_tokens = convert(token_ids) if callable(convert) else [tokenizer.decode([tid]) for tid in token_ids]

    words: list[tuple[str, float]] = []
    cur_text = ""
    cur_weight = 0.0
    for tid, tok, val in zip(token_ids, raw_tokens, weights, strict=False):
        if tid in special_ids or not isinstance(tok, str):
            continue
        # GPT-2/SmolVLM byte-level BPE encodes newline as "Ċ" (U+010A) and space as "Ġ" (U+0120).
        is_new_word = tok.startswith(("▁", "Ġ", " ")) or not cur_text
        piece = tok.replace("▁", "").replace("Ġ", "").replace("Ċ", "").strip()
        if not piece:
            continue
        if is_new_word and cur_text:
            words.append((cur_text, cur_weight))
            cur_text = piece
            cur_weight = float(max(val, 0.0))
        else:
            cur_text += piece
            cur_weight += float(max(val, 0.0))
    if cur_text:
        words.append((cur_text, cur_weight))

    if strip_prefix:
        prefix_clean = strip_prefix.strip()
        cleaned: list[tuple[str, float]] = []
        for t, w in words:
            stripped = t.strip(",;:")
            if not stripped or stripped == prefix_clean.rstrip(":"):
                continue
            cleaned.append((stripped, w))
        words = cleaned

    if not words:
        return []
    total = sum(w for _, w in words)
    peak = max(w for _, w in words)
    return [
        TokenAttention(
            text=text,
            weight=round(w / peak, 3) if peak > 0 else 0.0,
            share=round(w / total, 4) if total > 0 else 0.0,
        )
        for text, w in words
    ]


def default_layer_range(num_layers: int) -> list[int]:
    """Select late-middle layers that carry the cleanest object grounding in action experts.

    Returns:
        Two-element ``[first, last]`` inclusive layer range.
    """
    if num_layers <= 2:  # noqa: PLR2004
        return [0, max(0, num_layers - 1)]
    first = max(0, round(num_layers * 0.75))
    last = max(first, num_layers - 2)
    return [first, last]


def to_hk(arr: np.ndarray) -> np.ndarray:
    """Normalize ``(B, H, K)`` or ``(H, K)`` attention tensor to ``(H, K)``.

    Returns:
        Two-dimensional ``(H, K)`` attention array.
    """
    return arr[0] if arr.ndim == 3 else arr  # noqa: PLR2004


def as_numpy(value: Any) -> np.ndarray:  # noqa: ANN401
    """Convert a torch tensor or array-like value to a NumPy array.

    Returns:
        NumPy array copy or view of ``value``.
    """
    return value.float().cpu().numpy() if hasattr(value, "cpu") else np.asarray(value)


def feature_grids(output: np.ndarray) -> list[np.ndarray]:
    """Extract 2D spatial grids by channel norm from conv feature maps or square patch tokens.

    Returns:
        List of 2D ``(h, w)`` feature magnitude maps.
    """
    if output.ndim == 4:  # noqa: PLR2004
        return list(np.linalg.norm(output, axis=1))
    side = math.isqrt(output.shape[1]) if output.ndim == 3 else 0  # noqa: PLR2004
    if side and side * side == output.shape[1]:
        return list(np.linalg.norm(output, axis=2).reshape(-1, side, side))
    return []


def uncropped(grid: np.ndarray, aspect: float, pad_mode: PadMode = "center") -> np.ndarray:
    """Return the part of ``grid`` the frame covers, ``aspect`` being its height over width.

    ``pad_mode="top_left"`` means padding was added to the top and left edges (SmolVLA), so the real
    image sits at the bottom-right of ``grid``.
    """
    if pad_mode == "none":
        return grid
    rows, cols = grid.shape
    if aspect < rows / cols:
        keep = max(1, round(cols * aspect))
        top = (rows - keep) if pad_mode == "top_left" else (rows - keep) // 2
        return grid[top : top + keep]
    keep = max(1, round(rows / aspect))
    left = (cols - keep) if pad_mode == "top_left" else (cols - keep) // 2
    return grid[:, left : left + keep]


def normalized(grid: np.ndarray) -> np.ndarray:
    """Normalize a 2D map to ``[0, 1]``, capping outlier sinks at the 99th percentile.

    Returns:
        Normalized ``float32`` grid with values in ``[0, 1]``.
    """
    low, high = float(grid.min()), float(np.percentile(grid, 99))
    return ((np.minimum(grid, high) - low) / (high - low if high > low else 1.0)).astype(np.float32)


def downsample_grid(grid: np.ndarray, *, max_side: int) -> np.ndarray:
    """Area-downsample a 2D grid so its longer side does not exceed ``max_side``.

    Returns:
        Downsampled 2D ``float32`` grid.
    """
    h, w = grid.shape
    if max(h, w) <= max_side:
        return grid
    scale = max_side / max(h, w)
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    tensor = torch.from_numpy(grid.astype(np.float32, copy=False)).unsqueeze(0).unsqueeze(0)
    resized = F.interpolate(tensor, size=(new_h, new_w), mode="area")
    return resized.squeeze(0).squeeze(0).numpy()
