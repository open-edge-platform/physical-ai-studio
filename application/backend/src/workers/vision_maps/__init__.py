"""Policy-agnostic model introspection: vision heatmaps, modality shares, and prompt word focus.

Each supported policy registers a :class:`ModelProbe` in ``probes.py`` declaring how to:

- Report its :class:`IntrospectionCapabilities` dynamically from the loaded Torch or OpenVINO model.
- Tap its vision encoder (activation maps) and attention modules/ops (attention maps + modality/token shares).
- Partition attention keys into :class:`AttentionSlice` entries (cameras, state, prompt text, action self).

Worker, WebSocket, Rerun, and UI consume the resulting :class:`AttentionSnapshot` without policy-specific logic.
"""

from __future__ import annotations

from contextlib import ExitStack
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
    "ModelProbe",
    "Pi05Probe",
    "SdpaPolicyProbe",
    "SmolVlaProbe",
    "VisionMaps",
    "attach",
    "capabilities_of",
    "hook_torch",
    "probe_for",
    "tap_openvino",
]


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

    def _select_camera_grid(
        self,
        camera: str,
        cam_maps: np.ndarray,
        chosen_layers: list[int],
        options: VisionMapOptions,
        aspect: float,
        pad_mode: PadMode,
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
            prev = self._ema_scores.get(camera)
            if prev is not None and prev[0] == layer_key and prev[1].shape == scores.shape:
                smoothed = (1.0 - EMA_ALPHA) * prev[1] + EMA_ALPHA * scores
            else:
                smoothed = scores
            self._ema_scores[camera] = (layer_key, smoothed)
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

        self._ema_scores.pop(camera, None)
        if options.head == "mean" or options.head >= num_heads:
            return cam_maps.mean(axis=(0, 1)), None, gallery
        selected = SelectedHead(layer=chosen_layers[-1], head=options.head, score=1.0)
        return cam_maps[:, options.head].mean(axis=0), selected, gallery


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
