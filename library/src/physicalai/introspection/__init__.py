# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PyTorch policy introspection: vision heatmaps, modality shares, and prompt word focus.

Each supported policy family registers a :class:`ModelProbe` in ``probes.py`` declaring how to:

- Report its :class:`IntrospectionCapabilities` dynamically from a PyTorch ``Policy`` (or ``nn.Module``).
- Hook its vision encoder (activation maps) and attention modules (attention maps + modality/token shares).
- Partition attention keys into :class:`AttentionSlice` entries (cameras, state, prompt text, action self).

Example:
    >>> with attach(policy) as maps:
    ...     actions = policy.predict_action_chunk(obs)
    ...     snapshot = maps.drain({"top": (480, 640)}, VisionMapOptions())
"""

from __future__ import annotations

import logging
from contextlib import ExitStack
from typing import TYPE_CHECKING, Any, ClassVar, Self

import numpy as np

from physicalai.introspection.probes import (
    DEFAULT_PROBE,
    ActProbe,
    ModelProbe,
    Pi05Probe,
    SdpaPolicyProbe,
    SmolVlaProbe,
    detect_probe_from_module,
    probe_for,
)
from physicalai.introspection.scoring import (
    EMA_ALPHA,
    TOP_K_GALLERY,
    CapturedData,
    aggregate_key_weights,
    as_numpy,
    downsample_grid,
    feature_grids,
    head_focus_score,
    modality_shares,
    normalized,
    to_hk,
    tokens_to_words,
    uncropped,
)
from physicalai.introspection.types import (
    AttentionSlice,
    AttentionSnapshot,
    CameraSize,
    CapturedFrame,
    CapturedText,
    HeadThumbnail,
    ImageDimensions,
    IntrospectionCapabilities,
    PadMode,
    SelectedHead,
    SliceKind,
    TokenAttention,
    VisionMapOptions,
    VisionMapSource,
    camera_aspect,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

logger = logging.getLogger(__name__)

__all__ = [
    "ActProbe",
    "AttentionSlice",
    "AttentionSnapshot",
    "CameraSize",
    "CapturedFrame",
    "CapturedText",
    "HeadThumbnail",
    "ImageDimensions",
    "IntrospectionCapabilities",
    "ModelProbe",
    "PadMode",
    "Pi05Probe",
    "SdpaPolicyProbe",
    "SelectedHead",
    "SliceKind",
    "SmolVlaProbe",
    "TokenAttention",
    "VisionMapOptions",
    "VisionMapSource",
    "VisionMaps",
    "attach",
    "capabilities_of",
    "hook_torch",
    "probe_for",
    "render_captured_frame",
]


class _PieceTokenizer:
    """Minimal tokenizer adapter over pre-decoded token pieces for offline word aggregation."""

    all_special_ids: ClassVar[list[int]] = []

    def __init__(self, pieces: list[str]) -> None:
        self._pieces = pieces

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self._pieces[i] if 0 <= i < len(self._pieces) else "" for i in ids]


def render_captured_frame(  # noqa: PLR0914
    frame: CapturedFrame,
    cameras: Mapping[str, CameraSize],
    options: VisionMapOptions,
    *,
    ema_scores: dict[str, tuple[tuple[int, ...], np.ndarray]] | None = None,
) -> AttentionSnapshot:
    """Render an :class:`AttentionSnapshot` from an offline :class:`CapturedFrame`.

    Returns:
        Rendered :class:`AttentionSnapshot` for the requested options.
    """
    if options.source == "activation" or frame.attention is None or not frame.slices:
        if not frame.activations:
            return AttentionSnapshot()
        return AttentionSnapshot(
            vision_maps={cam: frame.activations[cam].round(3).tolist() for cam in cameras if cam in frame.activations},
        )

    available = frame.layers
    if options.layers is not None:
        first, last = options.layers
        selected_pos = [idx for idx, layer in enumerate(available) if first <= layer <= last]
        if not selected_pos:
            selected_pos = list(range(len(available)))
    else:
        selected_pos = list(range(len(available)))

    chosen_layers = [available[idx] for idx in selected_pos]
    stacked = frame.attention[selected_pos]

    vision_maps: dict[str, list[list[float]]] = {}
    selected_heads: dict[str, SelectedHead] = {}
    head_gallery: dict[str, list[HeadThumbnail]] = {}
    ema = ema_scores if ema_scores is not None else {}

    for sl in frame.slices:
        if sl.kind != "camera" or sl.grid_shape is None or sl.name not in cameras:
            continue
        aspect = camera_aspect(cameras[sl.name])
        h, w = sl.grid_shape
        cam_maps = stacked[:, :, sl.start : sl.end].reshape(len(chosen_layers), stacked.shape[1], h, w)
        chosen_grid, selected, gallery = _select_camera_grid_from_maps(
            sl.name,
            cam_maps,
            chosen_layers,
            options,
            aspect,
            sl.pad_mode,
            ema,
        )
        cropped = normalized(uncropped(chosen_grid, aspect, sl.pad_mode))
        vision_maps[sl.name] = cropped.round(3).tolist()
        if selected is not None:
            selected_heads[sl.name] = selected
        if gallery:
            head_gallery[sl.name] = gallery

    summary_weights = aggregate_key_weights(stacked, options.head)
    shares = modality_shares(summary_weights, frame.slices, include_self=options.include_self)

    token_attention = []
    if frame.text_pieces:
        text_slice = next((s for s in frame.slices if s.kind == "text"), None)
        if text_slice is not None:
            start = max(frame.text_slice_offset, text_slice.start)
            end = min(frame.text_slice_offset + len(frame.text_pieces), text_slice.end)
            if end > start:
                rel_start = start - frame.text_slice_offset
                rel_end = end - frame.text_slice_offset
                pieces = frame.text_pieces[rel_start:rel_end]
                token_attention = tokens_to_words(
                    list(range(len(pieces))),
                    summary_weights[start:end],
                    _PieceTokenizer(pieces),
                    strip_prefix=frame.strip_prefix,
                )

    return AttentionSnapshot(
        vision_maps=vision_maps,
        modality_shares=shares,
        token_attention=token_attention,
        selected_heads=selected_heads,
        head_gallery=head_gallery,
    )


def _select_camera_grid_from_maps(  # noqa: PLR0914
    camera: str,
    cam_maps: np.ndarray,
    chosen_layers: list[int],
    options: VisionMapOptions,
    aspect: float,
    pad_mode: PadMode,
    ema_scores: dict[str, tuple[tuple[int, ...], np.ndarray]],
) -> tuple[np.ndarray, SelectedHead | None, list[HeadThumbnail]]:
    """Pick or blend the 2D attention grid for one camera, plus optional gallery thumbnails.

    Returns:
        Tuple of ``(grid, selected_head, gallery_thumbnails)``.
    """
    _num_layers, num_heads, h, w = cam_maps.shape
    candidates = cam_maps.reshape(-1, h, w)
    scores = np.array([head_focus_score(grid) for grid in candidates], dtype=np.float32)

    gallery: list[HeadThumbnail] = []
    if options.include_head_gallery:
        order = np.argsort(scores)[::-1][:TOP_K_GALLERY]
        for flat_idx in order:
            l_idx, h_idx = divmod(int(flat_idx), num_heads)
            thumb = downsample_grid(normalized(uncropped(candidates[flat_idx], aspect, pad_mode)), max_side=8)
            gallery.append(
                HeadThumbnail(
                    layer=chosen_layers[l_idx],
                    head=h_idx,
                    score=round(float(scores[flat_idx]), 4),
                    grid=thumb.round(3).tolist(),
                ),
            )

    if options.head == "auto":
        layer_key = tuple(chosen_layers)
        prev = ema_scores.get(camera)
        if prev is not None and prev[0] == layer_key and prev[1].shape == scores.shape:
            smoothed = (1.0 - EMA_ALPHA) * prev[1] + EMA_ALPHA * scores
        else:
            smoothed = scores
        ema_scores[camera] = (layer_key, smoothed)
        best_idx = int(np.argmax(smoothed))
        l_idx, h_idx = divmod(best_idx, num_heads)
        top_k = min(3, len(smoothed))
        top_indices = np.argsort(smoothed)[-top_k:]
        top_scores = smoothed[top_indices]
        if float(top_scores.max()) > 0:
            scaled = (top_scores - top_scores.max()) / max(float(top_scores.max()) * 0.25, 1e-6)
            blend_w = np.exp(np.clip(scaled, -20.0, 0.0))
            blend_w /= blend_w.sum()
            grid = np.tensordot(blend_w, candidates[top_indices], axes=([0], [0]))
        else:
            grid = candidates[best_idx]
        return (
            grid,
            SelectedHead(layer=chosen_layers[l_idx], head=h_idx, score=round(float(smoothed[best_idx]), 4)),
            gallery,
        )

    ema_scores.pop(camera, None)
    if options.head == "mean" or options.head >= num_heads:
        return cam_maps.mean(axis=(0, 1)), None, gallery
    selected = SelectedHead(layer=chosen_layers[-1], head=options.head, score=1.0)
    return cam_maps[:, options.head].mean(axis=0), selected, gallery


def _resolve_probe(policy: torch.nn.Module, policy_name: str | None) -> ModelProbe:
    return probe_for(policy_name) if policy_name else detect_probe_from_module(policy)


def capabilities_of(
    policy: torch.nn.Module | None,
    *,
    policy_name: str | None = None,
    has_images: bool = True,
) -> IntrospectionCapabilities:
    """Return dynamic introspection capabilities for a PyTorch policy module."""
    if policy is None:
        return IntrospectionCapabilities()
    return _resolve_probe(policy, policy_name).capabilities(policy, has_images=has_images)


class VisionMaps:
    """Captured taps for one PyTorch policy, plus temporal smoothing state for auto head selection.

    Supports use as a context manager to remove installed hooks automatically.
    """

    def __init__(self, probe: ModelProbe | None = None) -> None:
        """Initialize capture buffers with an optional :class:`ModelProbe`."""
        self.probe = probe or DEFAULT_PROBE
        self.cleanup = ExitStack()
        self.data = CapturedData()
        self._ema_scores: dict[str, tuple[tuple[int, ...], np.ndarray]] = {}

    def close(self) -> None:
        """Remove all forward hooks attached to the policy."""
        self.cleanup.close()

    def __enter__(self) -> Self:
        """Enter context manager.

        Returns:
            ``self``.
        """
        return self

    def __exit__(self, *_exc: object) -> None:
        """Remove installed hooks on context exit."""
        self.close()

    @property
    def outputs(self) -> list[Any]:
        """Captured vision feature tensors from the latest forward pass."""
        return self.data.vision_outputs

    @property
    def attention(self) -> dict[int, Any]:
        """Captured per-layer attention tensors from the latest forward pass."""
        return self.data.attention

    @attention.setter
    def attention(self, value: dict[int, Any]) -> None:
        self.data.attention = value

    def drain(self, cameras: Mapping[str, CameraSize], options: VisionMapOptions | None) -> AttentionSnapshot:
        """Compute normalized heatmaps, modality shares, and word attention; clears captured tensors.

        Returns:
            Rendered :class:`AttentionSnapshot`, or an empty snapshot when disabled or empty.
        """
        outputs = list(self.data.vision_outputs)
        attention = dict(self.data.attention)
        text = self.data.text
        extra = dict(self.data.extra)
        persistent = dict(self.data.persistent)
        self.data.clear()
        if options is None or (not outputs and not attention):
            self._ema_scores.clear()
            return AttentionSnapshot()

        snapshot_data = CapturedData(
            vision_outputs=outputs,
            attention=attention,
            text=text,
            extra=extra,
            persistent=persistent,
        )
        if options.source == "attention" and attention:
            weights = {layer: to_hk(as_numpy(value)) for layer, value in attention.items()}
            return self._drain_attention(weights, cameras, options, snapshot_data)

        grids = [grid for output in outputs for grid in feature_grids(as_numpy(output))]
        vision_maps = self._activation_maps(grids, cameras, snapshot_data)
        return AttentionSnapshot(vision_maps=vision_maps)

    def _activation_maps(
        self,
        grids: list[np.ndarray],
        cameras: Mapping[str, CameraSize],
        data: CapturedData,
    ) -> dict[str, list[list[float]]]:
        """Map extracted vision feature grids onto camera names, respecting slot layouts when captured.

        Returns:
            Mapping from camera name to normalized 2D activation grid.
        """
        slot_layout = data.extra.get("camera_slots")
        if isinstance(slot_layout, list) and len(grids) >= len(slot_layout):
            mapped: dict[str, list[list[float]]] = {}
            for slot_idx, camera in enumerate(slot_layout):
                if camera is None or camera not in cameras:
                    continue
                aspect = camera_aspect(cameras[camera])
                mapped[camera] = normalized(uncropped(grids[slot_idx], aspect, self.probe.pad_mode)).round(3).tolist()
            if mapped:
                return mapped
        if len(grids) < len(cameras):
            return {}
        return {
            camera: normalized(uncropped(grid, camera_aspect(size), self.probe.pad_mode)).round(3).tolist()
            for (camera, size), grid in zip(cameras.items(), grids, strict=False)
        }

    def _drain_attention(  # noqa: PLR0914
        self,
        weights: dict[int, np.ndarray],
        cameras: Mapping[str, CameraSize],
        options: VisionMapOptions,
        data: CapturedData,
    ) -> AttentionSnapshot:
        available_layers = sorted(weights)
        if options.layers is not None:
            first, last = options.layers
            chosen_layers = [layer for layer in available_layers if first <= layer <= last] or available_layers
        else:
            chosen_layers = available_layers
        # Interleaved self/cross layers (e.g. SmolVLA: K=227 vs K=177) can have different key lengths;
        # zero-pad shorter layers to max_keys so every layer stacks cleanly while keeping prefix indices aligned.
        max_keys = max(weights[layer].shape[-1] for layer in chosen_layers)
        padded_layers: list[np.ndarray] = []
        for layer in chosen_layers:
            arr = weights[layer]
            if arr.shape[-1] < max_keys:
                pad = max_keys - arr.shape[-1]
                arr = np.pad(arr, ((0, 0), (0, pad)), mode="constant")
            padded_layers.append(arr)
        stacked = np.stack(padded_layers)  # (L, H, K)
        total_keys = stacked.shape[2]
        slices = self.probe.key_slices(total_keys, cameras, data)
        if not slices:
            grids = [grid for output in data.vision_outputs for grid in feature_grids(as_numpy(output))]
            return AttentionSnapshot(vision_maps=self._activation_maps(grids, cameras, data))

        vision_maps: dict[str, list[list[float]]] = {}
        selected_heads: dict[str, SelectedHead] = {}
        head_gallery: dict[str, list[HeadThumbnail]] = {}

        for sl in slices:
            if sl.kind != "camera" or sl.grid_shape is None or sl.name not in cameras:
                continue
            aspect = camera_aspect(cameras[sl.name])
            h, w = sl.grid_shape
            cam_maps = stacked[:, :, sl.start : sl.end].reshape(len(chosen_layers), stacked.shape[1], h, w)
            chosen_grid, selected, gallery = self._select_camera_grid(
                sl.name,
                cam_maps,
                chosen_layers,
                options,
                aspect,
                sl.pad_mode,
            )
            cropped = normalized(uncropped(chosen_grid, aspect, sl.pad_mode))
            vision_maps[sl.name] = cropped.round(3).tolist()
            if selected is not None:
                selected_heads[sl.name] = selected
            if gallery:
                head_gallery[sl.name] = gallery

        summary_weights = aggregate_key_weights(stacked, options.head)
        shares = modality_shares(summary_weights, slices, include_self=options.include_self)
        token_attention = self.probe.token_words(summary_weights, slices, data)

        return AttentionSnapshot(
            vision_maps=vision_maps,
            modality_shares=shares,
            token_attention=token_attention,
            selected_heads=selected_heads,
            head_gallery=head_gallery,
        )

    def capture(self, cameras: Mapping[str, CameraSize]) -> CapturedFrame:  # noqa: PLR0914
        """Drain raw tensors and metadata for offline storage; clears captured tensors.

        Returns:
            Self-contained :class:`CapturedFrame` ready for quantization or re-rendering.
        """
        outputs = list(self.data.vision_outputs)
        attention = dict(self.data.attention)
        text = self.data.text
        extra = dict(self.data.extra)
        persistent = dict(self.data.persistent)
        self.data.clear()

        snapshot_data = CapturedData(
            vision_outputs=outputs,
            attention=attention,
            text=text,
            extra=extra,
            persistent=persistent,
        )

        activations: dict[str, np.ndarray] = {}
        grids = [grid for output in outputs for grid in feature_grids(as_numpy(output))]
        slot_layout = extra.get("camera_slots")
        if isinstance(slot_layout, list) and len(grids) >= len(slot_layout):
            for slot_idx, camera in enumerate(slot_layout):
                if camera is None or camera not in cameras:
                    continue
                activations[camera] = normalized(
                    uncropped(grids[slot_idx], camera_aspect(cameras[camera]), self.probe.pad_mode),
                )
        elif len(grids) >= len(cameras):
            for (camera, size), grid in zip(cameras.items(), grids, strict=False):
                activations[camera] = normalized(uncropped(grid, camera_aspect(size), self.probe.pad_mode))

        if not attention:
            return CapturedFrame(
                layers=[],
                attention=None,
                slices=[],
                activations=activations,
                text_pieces=[],
                text_slice_offset=0,
            )

        weights = {layer: to_hk(as_numpy(value)) for layer, value in attention.items()}
        layers = sorted(weights)
        max_keys = max(weights[layer].shape[-1] for layer in layers)
        padded: list[np.ndarray] = []
        for layer in layers:
            arr = weights[layer].astype(np.float32, copy=False)
            if arr.shape[-1] < max_keys:
                arr = np.pad(arr, ((0, 0), (0, max_keys - arr.shape[-1])), mode="constant")
            padded.append(arr)
        stacked = np.stack(padded)  # (L, H, K)
        slices = self.probe.key_slices(stacked.shape[2], cameras, snapshot_data)

        ids, text_slice_offset, strip_prefix = self.probe.text_token_span(slices, snapshot_data)
        text_pieces: list[str] = []
        if ids and text.tokenizer is not None:
            special = set(getattr(text.tokenizer, "all_special_ids", ()) or ())
            raw_pieces = (
                list(text.tokenizer.convert_ids_to_tokens(ids))
                if hasattr(text.tokenizer, "convert_ids_to_tokens")
                else [text.tokenizer.decode([tid]) for tid in ids]
            )
            text_pieces = ["" if tid in special else piece for tid, piece in zip(ids, raw_pieces, strict=False)]

        return CapturedFrame(
            layers=layers,
            attention=stacked,
            slices=slices,
            activations=activations,
            text_pieces=text_pieces,
            text_slice_offset=text_slice_offset,
            strip_prefix=strip_prefix,
        )

    def _select_camera_grid(
        self,
        camera: str,
        cam_maps: np.ndarray,
        chosen_layers: list[int],
        options: VisionMapOptions,
        aspect: float,
        pad_mode: PadMode,
    ) -> tuple[np.ndarray, SelectedHead | None, list[HeadThumbnail]]:
        return _select_camera_grid_from_maps(
            camera,
            cam_maps,
            chosen_layers,
            options,
            aspect,
            pad_mode,
            self._ema_scores,
        )


def attach(
    policy: torch.nn.Module | None,
    *,
    attention: bool = True,
    policy_name: str | None = None,
) -> VisionMaps | None:
    """Attach introspection hooks to a PyTorch policy.

    Returns:
        A :class:`VisionMaps` handle (usable as a context manager), or ``None`` if unsupported or hooking fails.
    """
    if policy is None:
        return None
    probe = _resolve_probe(policy, policy_name)
    maps = VisionMaps(probe=probe)
    try:
        tapped = probe.attach(policy, maps.data, maps.cleanup, attention=attention)
    except Exception:
        # Only visualization is lost; the model runs as loaded.
        maps.close()
        logger.exception("Could not tap the policy's vision encoder or attention layers")
        return None
    if not tapped:
        maps.close()
        logger.info("The policy has no vision encoder or attention taps to show")
        return None
    return maps


def hook_torch(
    policy: torch.nn.Module,
    maps: VisionMaps,
    *,
    attention: bool = True,
    policy_name: str | None = None,
) -> bool:
    """Collect vision taps and attention into ``maps`` for a PyTorch policy module.

    Returns:
        ``True`` if at least one hook was attached.
    """
    probe = _resolve_probe(policy, policy_name)
    maps.probe = probe
    return probe.attach(policy, maps.data, maps.cleanup, attention=attention)
