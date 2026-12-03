"""Policy-agnostic model introspection: vision heatmaps, modality shares, and prompt word focus.

Each supported policy registers a :class:`ModelProbe` in ``probes.py`` declaring how to:

- Report its :class:`IntrospectionCapabilities` dynamically from the loaded Torch or OpenVINO model.
- Tap its vision encoder (activation maps) and attention modules/ops (attention maps + modality/token shares).
- Partition attention keys into :class:`AttentionSlice` entries (cameras, state, prompt text, action self).

Worker, WebSocket, Rerun, and UI consume the resulting :class:`AttentionSnapshot` without policy-specific logic.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from loguru import logger

from schemas.runtime_session import (
    AttentionSnapshot,
    HeadThumbnail,
    IntrospectionCapabilities,
    SelectedHead,
    VisionMapOptions,
)
from workers.vision_maps.openvino_tap import openvino_compiled, tap_openvino_model
from workers.vision_maps.probes import (
    DEFAULT_PROBE,
    ActProbe,
    ModelProbe,
    Pi05Probe,
    SdpaPolicyProbe,
    SmolVlaProbe,
    detect_probe_from_module,
    probe_for,
)
from workers.vision_maps.scoring import (
    EMA_ALPHA,
    TOP_K_GALLERY,
    AttentionSlice,
    CapturedData,
    PadMode,
    aggregate_key_weights,
    as_numpy,
    downsample_grid,
    feature_grids,
    head_focus_score,
    modality_shares,
    normalized,
    to_hk,
    uncropped,
)
from workers.vision_maps.torch_hooks import torch_policy

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from runtime_session.store import ImageSpec

__all__ = [
    "ActProbe",
    "AttentionSlice",
    "CapturedFrame",
    "ModelProbe",
    "Pi05Probe",
    "SdpaPolicyProbe",
    "SmolVlaProbe",
    "VisionMaps",
    "attach",
    "capabilities_of",
    "hook_torch",
    "probe_for",
    "render_captured_frame",
    "tap_openvino",
]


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


class _PieceTokenizer:
    """Minimal tokenizer adapter over pre-decoded token pieces for offline word aggregation."""

    all_special_ids: list[int] = []

    def __init__(self, pieces: list[str]) -> None:
        self._pieces = pieces

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self._pieces[i] if 0 <= i < len(self._pieces) else "" for i in ids]


def render_captured_frame(
    frame: CapturedFrame,
    cameras: Mapping[str, ImageSpec],
    options: VisionMapOptions,
    *,
    ema_scores: dict[str, tuple[tuple[int, ...], np.ndarray]] | None = None,
) -> AttentionSnapshot:
    """Render an :class:`AttentionSnapshot` from an offline :class:`CapturedFrame`."""
    from workers.vision_maps.scoring import tokens_to_words

    if options.source == "activation" or frame.attention is None or not frame.slices:
        if not frame.activations:
            return AttentionSnapshot()
        return AttentionSnapshot(
            vision_maps={cam: frame.activations[cam].round(3).tolist() for cam in cameras if cam in frame.activations}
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
        spec = cameras[sl.name]
        h, w = sl.grid_shape
        cam_maps = stacked[:, :, sl.start : sl.end].reshape(len(chosen_layers), stacked.shape[1], h, w)
        chosen_grid, selected, gallery = _select_camera_grid_from_maps(
            sl.name, cam_maps, chosen_layers, options, spec.height / spec.width, sl.pad_mode, ema
        )
        cropped = normalized(uncropped(chosen_grid, spec.height / spec.width, sl.pad_mode))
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


def _select_camera_grid_from_maps(
    camera: str,
    cam_maps: np.ndarray,
    chosen_layers: list[int],
    options: VisionMapOptions,
    aspect: float,
    pad_mode: PadMode,
    ema_scores: dict[str, tuple[tuple[int, ...], np.ndarray]],
) -> tuple[np.ndarray, SelectedHead | None, list[HeadThumbnail]]:
    """Pick or blend the 2D attention grid for one camera, plus optional gallery thumbnails."""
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
                )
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


def capabilities_of(
    model: Any, *, policy_name: str | None = None, backend: str = "torch", has_images: bool = True
) -> IntrospectionCapabilities:
    """Inspect a loaded ``InferenceModel`` and return its dynamic introspection capabilities."""
    name = policy_name or getattr(model, "policy_name", "")
    return probe_for(name).capabilities(model, backend, has_images=has_images)


class VisionMaps:
    """Captured taps for one loaded model, plus temporal smoothing state for auto head selection."""

    def __init__(self, probe: ModelProbe | None = None) -> None:
        self.probe = probe or DEFAULT_PROBE
        self.cleanup = ExitStack()
        self.data = CapturedData()
        self._ema_scores: dict[str, tuple[tuple[int, ...], np.ndarray]] = {}

    @property
    def outputs(self) -> list[Any]:
        return self.data.vision_outputs

    @property
    def attention(self) -> dict[int, Any]:
        return self.data.attention

    @attention.setter
    def attention(self, value: dict[int, Any]) -> None:
        self.data.attention = value

    def drain(self, cameras: Mapping[str, ImageSpec], options: VisionMapOptions | None) -> AttentionSnapshot:
        """Compute normalized heatmaps, modality shares, and word attention; clears captured tensors."""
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
            vision_outputs=outputs, attention=attention, text=text, extra=extra, persistent=persistent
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
        cameras: Mapping[str, ImageSpec],
        data: CapturedData,
    ) -> dict[str, list[list[float]]]:
        """Map extracted vision feature grids onto camera names, respecting slot layouts when captured."""
        slot_layout = data.extra.get("camera_slots")
        if isinstance(slot_layout, list) and len(grids) >= len(slot_layout):
            mapped: dict[str, list[list[float]]] = {}
            for slot_idx, camera in enumerate(slot_layout):
                if camera is None or camera not in cameras:
                    continue
                spec = cameras[camera]
                mapped[camera] = (
                    normalized(uncropped(grids[slot_idx], spec.height / spec.width, self.probe.pad_mode))
                    .round(3)
                    .tolist()
                )
            if mapped:
                return mapped
        if len(grids) < len(cameras):
            return {}
        return {
            camera: normalized(uncropped(grid, spec.height / spec.width, self.probe.pad_mode)).round(3).tolist()
            for (camera, spec), grid in zip(cameras.items(), grids, strict=False)
        }

    def _drain_attention(
        self,
        weights: dict[int, np.ndarray],
        cameras: Mapping[str, ImageSpec],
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
            spec = cameras[sl.name]
            h, w = sl.grid_shape
            cam_maps = stacked[:, :, sl.start : sl.end].reshape(len(chosen_layers), stacked.shape[1], h, w)
            chosen_grid, selected, gallery = self._select_camera_grid(
                sl.name, cam_maps, chosen_layers, options, spec.height / spec.width, sl.pad_mode
            )
            cropped = normalized(uncropped(chosen_grid, spec.height / spec.width, sl.pad_mode))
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

    def capture(self, cameras: Mapping[str, ImageSpec]) -> CapturedFrame:
        """Drain raw tensors and metadata for offline storage; clears captured tensors."""
        outputs = list(self.data.vision_outputs)
        attention = dict(self.data.attention)
        text = self.data.text
        extra = dict(self.data.extra)
        persistent = dict(self.data.persistent)
        self.data.clear()

        snapshot_data = CapturedData(
            vision_outputs=outputs, attention=attention, text=text, extra=extra, persistent=persistent
        )

        activations: dict[str, np.ndarray] = {}
        grids = [grid for output in outputs for grid in feature_grids(as_numpy(output))]
        if len(grids) >= len(cameras):
            for (camera, spec), grid in zip(cameras.items(), grids, strict=False):
                activations[camera] = normalized(uncropped(grid, spec.height / spec.width, self.probe.pad_mode))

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

        text_pieces: list[str] = []
        text_slice_offset = 0
        strip_prefix = "Task:" if isinstance(self.probe, Pi05Probe) else ""
        text_slice = next((s for s in slices if s.kind == "text"), None)
        if text_slice is not None and text.token_ids and text.tokenizer is not None:
            cam_slices = [s for s in slices if s.kind == "camera"]
            tokens_per_cam = (cam_slices[0].end - cam_slices[0].start) if cam_slices else 0
            total_cam_slots = len(cam_slices) + int(persistent.get("empty_cameras", 0))
            if outputs:
                first = as_numpy(outputs[0])
                if first.ndim == 3 and first.shape[0] > total_cam_slots:
                    total_cam_slots = int(first.shape[0])
            prompt_start = total_cam_slots * tokens_per_cam
            rel_start = max(0, text_slice.start - prompt_start)
            rel_end = max(rel_start, text_slice.end - prompt_start)
            ids = text.token_ids[rel_start:rel_end]
            special = set(getattr(text.tokenizer, "all_special_ids", ()) or ())
            raw_pieces = (
                list(text.tokenizer.convert_ids_to_tokens(ids))
                if hasattr(text.tokenizer, "convert_ids_to_tokens")
                else [text.tokenizer.decode([tid]) for tid in ids]
            )
            text_pieces = ["" if tid in special else piece for tid, piece in zip(ids, raw_pieces, strict=False)]
            text_slice_offset = prompt_start + rel_start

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
            camera, cam_maps, chosen_layers, options, aspect, pad_mode, self._ema_scores
        )


def attach(model: Any, *, attention: bool = True, policy_name: str | None = None) -> VisionMaps | None:
    """Tap an ``InferenceModel``'s torch or OpenVINO export; ``None`` if it has no tap or tapping fails."""
    name = policy_name or getattr(model, "policy_name", "")
    probe = probe_for(name)
    maps = VisionMaps(probe=probe)
    try:
        if (policy := torch_policy(model)) is not None:
            tapped = probe.attach_torch(model, policy, maps.data, maps.cleanup, attention=attention)
        elif openvino_compiled(model) is not None:
            tapped = probe.attach_openvino(model, maps.data, maps.cleanup, attention=attention)
        else:
            tapped = False
    except Exception:
        # Only visualization is lost; the model runs as loaded.
        maps.cleanup.close()
        logger.exception("Could not tap the model's vision encoder")
        return None
    if not tapped:
        maps.cleanup.close()
        logger.info("The model has no vision encoder output to show")
        return None
    return maps


def hook_torch(policy: Any, maps: VisionMaps, *, attention: bool = True, policy_name: str | None = None) -> bool:
    """Collect vision taps and attention into ``maps`` for a bare torch policy module."""
    probe = probe_for(policy_name) if policy_name else detect_probe_from_module(policy)
    maps.probe = probe
    return probe.attach_torch(None, policy, maps.data, maps.cleanup, attention=attention)


def tap_openvino(adapter: Any, model_path: Any, sink: Callable[[list[np.ndarray]], None]) -> bool:
    """Recompile the adapter's model with vision tap outputs added; ``sink`` gets them on each call."""
    data = CapturedData()
    if not tap_openvino_model(adapter, model_path, data, attention_finder=None):
        return False
    wrapped = adapter.compiled_model

    def infer(inputs: Any) -> Any:
        results = wrapped(inputs)
        if data.vision_outputs:
            sink(list(data.vision_outputs))
            data.vision_outputs.clear()
        return results

    adapter.compiled_model = infer
    return True
