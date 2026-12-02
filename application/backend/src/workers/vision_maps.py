"""Policy-agnostic model introspection: vision heatmaps, modality shares, and prompt word focus.

Each supported policy registers a small :class:`ModelProbe` declaring how to:

- Report its :class:`IntrospectionCapabilities` dynamically from the loaded Torch or OpenVINO model.
- Tap its vision encoder (activation maps) and attention modules/ops (attention maps + modality/token shares).
- Partition attention keys into :class:`AttentionSlice` entries (cameras, state, prompt text, action self).

Adding a new policy family is one probe entry in ``_PROBES`` (or a generic fallback when a policy
exposes ``post_layernorm`` / ``backbone`` / ``explain_attention_layer``). Worker, WebSocket, Rerun,
and UI consume the resulting :class:`AttentionSnapshot` without policy-specific logic.
"""

from __future__ import annotations

import math
import re
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from loguru import logger

from schemas.runtime_session import (
    AttentionSnapshot,
    HeadThumbnail,
    IntrospectionCapabilities,
    SelectedHead,
    TokenAttention,
    VisionMapOptions,
    VisionMapSource,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from runtime_session.store import ImageSpec

PadMode = Literal["center", "top_left", "none"]
SliceKind = Literal["camera", "state", "text", "self", "other"]

_GENERIC_VISION_TAPS = frozenset({"backbone", "post_layernorm"})
_PI05_EXPERT_ATTN = re.compile(r"gemma_expert\.model\.layers\.(\d+)\.self_attn$")
_SDPA_BLOCK_RE = re.compile(r"(?:layers|blocks)\.(\d+)\.(?:self_attn|cross_attn)$")
_LAYER_IDX_RE = re.compile(r"(?:layers|blocks)\.(\d+)\.")

# Minimum camera mass before a head's spatial focus counts in auto-selection.
_MIN_CAMERA_MASS = 1e-4
_EMA_ALPHA = 0.25
_TOP_K_GALLERY = 16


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
class _CapturedText:
    """Prompt tokens captured from the preprocessor or policy on the latest forward pass."""

    raw_text: str = ""
    token_ids: list[int] = field(default_factory=list)
    mask: list[bool] = field(default_factory=list)
    tokenizer: Any = None


@dataclass
class _CapturedData:
    """Raw tensors collected by forward hooks / OpenVINO taps during one inference call."""

    vision_outputs: list[Any] = field(default_factory=list)
    attention: dict[int, Any] = field(default_factory=dict)
    text: _CapturedText = field(default_factory=_CapturedText)
    extra: dict[str, Any] = field(default_factory=dict)

    def clear(self) -> None:
        self.vision_outputs.clear()
        self.attention.clear()
        self.text = _CapturedText()
        self.extra.clear()


@dataclass(frozen=True)
class _OvAttentionSpec:
    """Discovered OpenVINO attention layers (either Softmax or ScaledDotProductAttention ops)."""

    layer_ops: dict[int, Any]
    num_heads: int


class _OvVocabTokenizer:
    """Minimal decode-only tokenizer wrapper built from an OpenVINO ``BPETokenizer`` graph."""

    def __init__(self, vocab: list[str], special_ids: set[int] | None = None) -> None:
        self._vocab = vocab
        self.all_special_ids = sorted(special_ids or set())

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self._vocab[i] if 0 <= i < len(self._vocab) else "" for i in ids]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.convert_ids_to_tokens(ids))


class ModelProbe:
    """Base introspection adapter for a policy family."""

    policy_name: str = ""
    pad_mode: PadMode = "center"
    supports_text_tokens: bool = False

    def capabilities(self, model: Any, backend: str, *, has_images: bool) -> IntrospectionCapabilities:
        """Inspect a loaded ``InferenceModel`` and report supported introspection features."""
        policy = _torch_policy(model)
        if policy is not None:
            return self._torch_capabilities(policy, has_images=has_images)
        if _openvino_compiled(model) is not None and has_images and backend == "openvino":
            return self._openvino_capabilities(model)
        return IntrospectionCapabilities()

    def _torch_capabilities(self, policy: Any, *, has_images: bool) -> IntrospectionCapabilities:
        sources: list[VisionMapSource] = []
        attn_modules = self._find_attention_modules(policy)
        num_layers = len(attn_modules)
        num_heads = _infer_num_heads(next(iter(attn_modules.values()), None)) if attn_modules else 0
        if has_images and num_layers > 0:
            sources.append("attention")
        if has_images and self._find_vision_modules(policy):
            sources.append("activation")
        default_layers = _default_layer_range(num_layers) if num_layers > 0 else None
        return IntrospectionCapabilities(
            sources=sources,
            num_layers=num_layers,
            num_heads=num_heads,
            default_layers=default_layers,
            supports_modality=num_layers > 0,
            supports_tokens=num_layers > 0 and self.supports_text_tokens,
            supports_live_toggle=True,
        )

    def _openvino_capabilities(self, model: Any) -> IntrospectionCapabilities:
        model_path = _openvino_model_path(model)
        if model_path is None:
            return IntrospectionCapabilities()
        try:
            import openvino as ov

            ov_model = ov.Core().read_model(str(model_path))
        except Exception:
            logger.exception("Could not inspect OpenVINO model graph for introspection capabilities")
            return IntrospectionCapabilities()

        vision_ops = _find_ov_vision_taps(ov_model)
        attn_spec = self._find_ov_attention_ops(ov_model)
        sources: list[VisionMapSource] = []
        num_layers = len(attn_spec.layer_ops) if attn_spec is not None else 0
        num_heads = attn_spec.num_heads if attn_spec is not None else 0
        if num_layers > 0:
            sources.append("attention")
        if vision_ops:
            sources.append("activation")
        has_tokenizer = self.supports_text_tokens and _find_model_tokenizer(model) is not None
        return IntrospectionCapabilities(
            sources=sources,
            num_layers=num_layers,
            num_heads=num_heads,
            default_layers=_default_layer_range(num_layers) if num_layers > 0 else None,
            supports_modality=num_layers > 0,
            supports_tokens=num_layers > 0 and has_tokenizer,
            supports_live_toggle=False,
        )

    def _find_ov_attention_ops(self, ov_model: Any) -> _OvAttentionSpec | None:
        return _discover_ov_attention_ops(ov_model)

    def _find_vision_modules(self, policy: Any) -> list[tuple[str, Any]]:
        """Modules whose forward output is a spatial feature map or patch grid."""
        found: list[tuple[str, Any]] = []
        for name, module in policy.named_modules():
            leaf = name.rsplit(".", 1)[-1]
            # Exclude DiT/action-expert norms that happen to be called post_layernorm (e.g. XR0),
            # while allowing vision_tower / vision_model norms whose ancestor happens to be named *_with_expert.
            if (
                leaf == "post_layernorm"
                and "vision" not in name
                and any(part in name for part in ("dit", "expert", "action"))
            ):
                continue
            if leaf in _GENERIC_VISION_TAPS:
                found.append((name, module))
        return found

    def _find_attention_modules(self, policy: Any) -> dict[int, Any]:  # noqa: ARG002
        return {}

    def attach_torch(self, model: Any, policy: Any, data: _CapturedData, stack: ExitStack, *, attention: bool) -> bool:
        """Install forward hooks on a torch export; returns whether any tap was attached."""
        taps = 0
        for _name, module in self._find_vision_modules(policy):
            stack.callback(module.register_forward_hook(_vision_hook(data)).remove)
            taps += 1
        if attention:
            taps += self._hook_attention(model, policy, data, stack)
        return taps > 0

    def attach_openvino(self, model: Any, data: _CapturedData, stack: ExitStack, *, attention: bool) -> bool:
        """Recompile the OpenVINO model with vision and (optionally) attention mean outputs."""
        adapter = model.adapter
        compiled = adapter.compiled_model
        model_path = _openvino_model_path(model)
        if model_path is None:
            return False
        stack.callback(setattr, adapter, "compiled_model", compiled)
        if attention:
            _hook_preprocessors_for_text(model, data, stack)
        return _tap_openvino_model(
            adapter,
            model_path,
            data,
            attention_finder=self._find_ov_attention_ops if attention else None,
        )

    def _hook_attention(self, model: Any, policy: Any, data: _CapturedData, stack: ExitStack) -> int:  # noqa: ARG002
        modules = self._find_attention_modules(policy)
        for layer_idx, module in modules.items():
            stack.callback(module.register_forward_hook(_eager_attention_hook(data, layer_idx)).remove)
        return len(modules)

    def key_slices(
        self,
        total_keys: int,
        cameras: Mapping[str, ImageSpec],
        data: _CapturedData,
    ) -> list[AttentionSlice]:
        """Partition the attention key dimension into cameras, state, text, and self."""
        tokens = self._camera_token_count(cameras, data)
        if tokens is None:
            return []
        side = math.isqrt(tokens)
        if side * side != tokens:
            return []
        slices: list[AttentionSlice] = []
        offset = 0
        for camera in cameras:
            if offset + tokens > total_keys:
                break
            slices.append(
                AttentionSlice(
                    kind="camera",
                    name=camera,
                    start=offset,
                    end=offset + tokens,
                    grid_shape=(side, side),
                    pad_mode=self.pad_mode,
                )
            )
            offset += tokens
        return slices

    def _camera_token_count(self, cameras: Mapping[str, ImageSpec], data: _CapturedData) -> int | None:
        if not data.vision_outputs or not cameras:
            return None
        first = _numpy(data.vision_outputs[0])
        if first.ndim != 3:
            return None
        return int(first.shape[1])

    def token_words(
        self,
        weights_1d: np.ndarray,  # noqa: ARG002
        slices: Sequence[AttentionSlice],  # noqa: ARG002
        data: _CapturedData,  # noqa: ARG002
    ) -> list[TokenAttention]:
        return []


class Pi05Probe(ModelProbe):
    """Pi0.5: SigLIP vision encoder + Gemma action expert with prompt-embedded state."""

    policy_name = "pi05"
    pad_mode: PadMode = "center"
    supports_text_tokens = True

    def _find_vision_modules(self, policy: Any) -> list[tuple[str, Any]]:
        found = [
            (n, m)
            for n, m in policy.named_modules()
            if n.endswith(("vision_model.post_layernorm", "vision_tower.post_layernorm"))
        ]
        return found or super()._find_vision_modules(policy)

    def _find_attention_modules(self, policy: Any) -> dict[int, Any]:
        layers: dict[int, Any] = {}
        for name, module in policy.named_modules():
            if match := _PI05_EXPERT_ATTN.search(name):
                layers[int(match[1])] = module
        return layers

    def _hook_attention(self, model: Any, policy: Any, data: _CapturedData, stack: ExitStack) -> int:
        count = super()._hook_attention(model, policy, data, stack)
        _hook_preprocessors_for_text(model, data, stack)
        _hook_policy_preprocessor_for_text(policy, data, stack)
        return count

    def _camera_token_count(self, cameras: Mapping[str, ImageSpec], data: _CapturedData) -> int | None:
        tokens = super()._camera_token_count(cameras, data)
        if tokens is not None:
            return tokens
        # Pi0.5 ONNX->OV exports drop vision tap names; PaliGemma SigLIP 224/14 produces 16x16 = 256 tokens/camera.
        return 256 if cameras else None

    def key_slices(
        self,
        total_keys: int,
        cameras: Mapping[str, ImageSpec],
        data: _CapturedData,
    ) -> list[AttentionSlice]:
        slices = super().key_slices(total_keys, cameras, data)
        if not slices:
            return []
        prefix_end = slices[-1].end
        token_ids = data.text.token_ids
        mask = data.text.mask
        prompt_len = len(token_ids)
        if prompt_len == 0:
            remaining = total_keys - prefix_end
            if remaining > 0:
                slices.append(AttentionSlice(kind="text", name="prompt", start=prefix_end, end=total_keys))
            return slices

        prompt_start = prefix_end
        prompt_end = min(prompt_start + prompt_len, total_keys)
        valid_len = sum(1 for flag in mask[: prompt_end - prompt_start] if flag)
        task_range, state_range = _split_pi05_prompt_spans(
            data.text.raw_text, token_ids[:valid_len], data.text.tokenizer
        )

        if task_range is not None:
            t_start, t_end = task_range
            if t_end > t_start:
                slices.append(
                    AttentionSlice(kind="text", name="prompt", start=prompt_start + t_start, end=prompt_start + t_end)
                )
        if state_range is not None:
            s_start, s_end = state_range
            if s_end > s_start:
                slices.append(
                    AttentionSlice(kind="state", name="state", start=prompt_start + s_start, end=prompt_start + s_end)
                )
        if task_range is None and state_range is None and valid_len > 0:
            slices.append(AttentionSlice(kind="text", name="prompt", start=prompt_start, end=prompt_start + valid_len))

        if prompt_end < total_keys:
            slices.append(AttentionSlice(kind="self", name="actions", start=prompt_end, end=total_keys))
        return slices

    def token_words(
        self, weights_1d: np.ndarray, slices: Sequence[AttentionSlice], data: _CapturedData
    ) -> list[TokenAttention]:
        text_slice = next((s for s in slices if s.kind == "text"), None)
        if text_slice is None or not data.text.token_ids or data.text.tokenizer is None:
            return []
        cam_end = max((s.end for s in slices if s.kind == "camera"), default=0)
        rel_start = text_slice.start - cam_end
        rel_end = text_slice.end - cam_end
        ids = data.text.token_ids[rel_start:rel_end]
        w = weights_1d[text_slice.start : text_slice.end]
        return _tokens_to_words(ids, w, data.text.tokenizer, strip_prefix="Task:")


class ActProbe(ModelProbe):
    """ACT: ResNet backbone + transformer decoder cross-attention over [latent, state, (env), (task), cameras]."""

    policy_name = "act"
    pad_mode: PadMode = "center"

    def _find_vision_modules(self, policy: Any) -> list[tuple[str, Any]]:
        return [(n, m) for n, m in policy.named_modules() if n.rsplit(".", 1)[-1] == "backbone"]

    def _find_attention_modules(self, policy: Any) -> dict[int, Any]:
        layers: dict[int, Any] = {}
        for name, module in policy.named_modules():
            if match := re.search(r"decoder\.layers\.(\d+)\.multihead_attn$", name):
                layers[int(match[1])] = module
        return layers

    def _find_ov_attention_ops(self, ov_model: Any) -> _OvAttentionSpec | None:
        # ACT's decoder cross-attention lowers to 3D Softmax [H, Q, K] (or SDPA) under
        # ``decoder.layers.<i>.multihead_attn`` and ``explain_attention_layer`` (the last decoder layer alias).
        layer_ops: dict[int, Any] = {}
        explain_op: Any = None
        num_heads = 0
        for op in ov_model.get_ordered_ops():
            if op.get_type_name() not in {"Softmax", "ScaledDotProductAttention"}:
                continue
            name = op.get_friendly_name()
            port = op.output(0) if op.get_type_name() == "Softmax" else op.input(0)
            ps = port.get_partial_shape()
            if not ps.rank.is_static or ps.rank.get_length() not in {3, 4}:
                continue
            h_dim = ps[0] if ps.rank.get_length() == 3 else ps[1]
            heads = int(h_dim.get_length()) if h_dim.is_static else 0
            if match := re.search(r"decoder\.layers\.(\d+)\.multihead_attn", name):
                layer_ops[int(match[1])] = op
                if heads > 0:
                    num_heads = heads
            elif "explain_attention_layer" in name:
                explain_op = op
                if heads > 0:
                    num_heads = heads
        if explain_op is not None:
            next_idx = (max(layer_ops) + 1) if layer_ops else 0
            layer_ops[next_idx] = explain_op
        return _OvAttentionSpec(layer_ops=layer_ops, num_heads=num_heads) if layer_ops else None

    def _hook_attention(self, model: Any, policy: Any, data: _CapturedData, stack: ExitStack) -> int:  # noqa: ARG002
        import torch

        modules = self._find_attention_modules(policy)
        for layer_idx, module in modules.items():
            # Request per-head attention weights from nn.MultiheadAttention without altering output.
            def _pre(
                _mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
            ) -> tuple[tuple[Any, ...], dict[str, Any]]:
                updated = dict(kwargs)
                updated["need_weights"] = True
                updated["average_attn_weights"] = False
                return args, updated

            def _post(layer: int) -> Callable[..., None]:
                def _capture(_mod: Any, _inp: Any, output: Any) -> None:
                    if isinstance(output, tuple) and len(output) > 1 and isinstance(output[1], torch.Tensor):
                        weights = output[1].detach()
                        if weights.ndim == 4:
                            data.attention[layer] = weights.mean(dim=2)
                        elif weights.ndim == 3:
                            data.attention[layer] = weights.mean(dim=1, keepdim=True)

                return _capture

            stack.callback(module.register_forward_pre_hook(_pre, with_kwargs=True).remove)
            stack.callback(module.register_forward_hook(_post(layer_idx)).remove)
        inner = _find_act_config(policy)
        if inner is not None:
            data.extra["act_config"] = inner
        return len(modules)

    def key_slices(
        self,
        total_keys: int,
        cameras: Mapping[str, ImageSpec],
        data: _CapturedData,
    ) -> list[AttentionSlice]:
        # ACT encoder sequence: [latent, (robot_state), (env_state), (task), img_0_tokens, img_1_tokens, ...]
        grids: list[tuple[int, int]] = []
        for out in data.vision_outputs:
            arr = _numpy(out)
            if arr.ndim == 4:
                for _ in range(arr.shape[0]):
                    grids.append((int(arr.shape[2]), int(arr.shape[3])))
        img_total = sum(h * w for h, w in grids[: len(cameras)])
        prefix_tokens = max(0, total_keys - img_total)

        slices: list[AttentionSlice] = []
        idx = 0
        if prefix_tokens >= 1:
            slices.append(AttentionSlice(kind="other", name="latent", start=0, end=1))
            idx = 1
        cfg = data.extra.get("act_config")
        has_state = getattr(cfg, "robot_state_feature", True) if cfg is not None else prefix_tokens >= 2
        if has_state and idx < prefix_tokens:
            slices.append(AttentionSlice(kind="state", name="state", start=idx, end=idx + 1))
            idx += 1
        if cfg is not None and getattr(cfg, "env_state_feature", None) and idx < prefix_tokens:
            slices.append(AttentionSlice(kind="other", name="env_state", start=idx, end=idx + 1))
            idx += 1
        if idx < prefix_tokens:
            slices.append(AttentionSlice(kind="text", name="task", start=idx, end=prefix_tokens))
            idx = prefix_tokens

        for camera, (h, w) in zip(cameras, grids, strict=False):
            n = h * w
            if idx + n > total_keys:
                break
            slices.append(
                AttentionSlice(kind="camera", name=camera, start=idx, end=idx + n, grid_shape=(h, w), pad_mode="center")
            )
            idx += n
        return slices


class SmolVlaProbe(ModelProbe):
    """SmolVLA: SigLIP vision encoder + pixel-shuffle connector (top-left padded) + interleaved self/cross expert."""

    policy_name = "smolvla"
    pad_mode: PadMode = "top_left"
    supports_text_tokens = True

    def _torch_capabilities(self, policy: Any, *, has_images: bool) -> IntrospectionCapabilities:
        vlm_with_expert = _find_smolvla_vlm_with_expert(policy)
        num_layers = int(getattr(vlm_with_expert, "num_vlm_layers", 0)) if vlm_with_expert is not None else 0
        num_heads = 0
        if vlm_with_expert is not None:
            lm_expert = getattr(vlm_with_expert, "lm_expert", None)
            layers = getattr(lm_expert, "layers", None)
            if layers:
                num_heads = _infer_num_heads(getattr(layers[0], "self_attn", None))
        sources: list[VisionMapSource] = []
        if has_images and num_layers > 0:
            sources.append("attention")
        if has_images and self._find_vision_modules(policy):
            sources.append("activation")
        return IntrospectionCapabilities(
            sources=sources,
            num_layers=num_layers,
            num_heads=num_heads,
            default_layers=_default_layer_range(num_layers) if num_layers > 0 else None,
            supports_modality=num_layers > 0,
            supports_tokens=num_layers > 0,
            supports_live_toggle=True,
        )

    def _find_vision_modules(self, policy: Any) -> list[tuple[str, Any]]:
        found = [(n, m) for n, m in policy.named_modules() if n.endswith("vision_model.post_layernorm")]
        return found or super()._find_vision_modules(policy)

    def attach_torch(self, model: Any, policy: Any, data: _CapturedData, stack: ExitStack, *, attention: bool) -> bool:
        taps = super().attach_torch(model, policy, data, stack, attention=attention)
        # SmolVLA's connector pixel-shuffles 1024 (32x32) SigLIP patches down to 64 (8x8) VLM tokens per camera.
        connector = _find_module_by_suffix(policy, "vlm.model.connector")
        if connector is not None:
            stack.callback(connector.register_forward_hook(_connector_tokens_hook(data)).remove)
        return taps

    def _hook_attention(self, model: Any, policy: Any, data: _CapturedData, stack: ExitStack) -> int:
        vlm_with_expert = _find_smolvla_vlm_with_expert(policy)
        if vlm_with_expert is None:
            return 0
        _hook_preprocessors_for_text(model, data, stack)
        _hook_policy_preprocessor_for_text(policy, data, stack)
        orig_get_attn = getattr(vlm_with_expert, "get_attention_interface", None)
        if orig_get_attn is None:
            return 0

        layer_counter = {"idx": 0}
        num_vlm = int(getattr(vlm_with_expert, "num_vlm_layers", 0))

        def wrapped_get_attn() -> Callable[..., Any]:
            base_fn = orig_get_attn()

            def capturing_attn(
                attention_mask: Any,
                batch_size: int,
                head_dim: int,
                query_states: Any,
                key_states: Any,
                value_states: Any,
            ) -> Any:
                out = base_fn(attention_mask, batch_size, head_dim, query_states, key_states, value_states)
                q_len = int(query_states.shape[1])
                k_len = int(key_states.shape[1])
                # Suffix denoising calls always have fewer queries (action chunk) than keys (prefix or prefix+suffix).
                if k_len > q_len:
                    layer_idx = layer_counter["idx"] % max(num_vlm, 1)
                    layer_counter["idx"] += 1
                    weights = _compute_eager_weights_bhk(query_states, key_states, attention_mask, head_dim)
                    if weights is not None:
                        data.attention[layer_idx] = weights
                return out

            return capturing_attn

        stack.callback(setattr, vlm_with_expert, "get_attention_interface", orig_get_attn)
        vlm_with_expert.get_attention_interface = wrapped_get_attn
        return num_vlm

    def _camera_token_count(self, cameras: Mapping[str, ImageSpec], data: _CapturedData) -> int | None:
        # Prefer the post-connector token count (e.g. 64 after 4x4 pixel shuffle); fallback to 64 or vision output.
        connector_tokens = data.extra.get("connector_tokens")
        if isinstance(connector_tokens, int) and connector_tokens > 0:
            return connector_tokens
        if data.vision_outputs:
            first = _numpy(data.vision_outputs[0])
            if first.ndim == 3:
                raw = int(first.shape[1])
                # SigLIP 512/16 = 32x32 (1024) pixel-shuffled by scale_factor=4 -> 8x8 (64) in SmolVLM2.
                return raw // 16 if raw == 1024 else raw
        return 64 if cameras else None

    def key_slices(
        self,
        total_keys: int,
        cameras: Mapping[str, ImageSpec],
        data: _CapturedData,
    ) -> list[AttentionSlice]:
        # SmolVLA prefix: [cam_0..cam_k (connector tokens each), lang_tokens (padded to max_len), state_emb (1)]
        slices = super().key_slices(total_keys, cameras, data)
        if not slices:
            return []
        offset = slices[-1].end
        valid_lang = sum(1 for f in data.text.mask if f)
        lang_len = len(data.text.token_ids)
        if lang_len > 0 and offset + lang_len <= total_keys:
            if valid_lang > 0:
                slices.append(AttentionSlice(kind="text", name="prompt", start=offset, end=offset + valid_lang))
            state_start = offset + lang_len
            if state_start < total_keys:
                slices.append(AttentionSlice(kind="state", name="state", start=state_start, end=state_start + 1))
                if state_start + 1 < total_keys:
                    slices.append(AttentionSlice(kind="self", name="actions", start=state_start + 1, end=total_keys))
        elif offset < total_keys:
            slices.append(AttentionSlice(kind="state", name="state", start=offset, end=min(offset + 1, total_keys)))
        return slices

    def token_words(
        self, weights_1d: np.ndarray, slices: Sequence[AttentionSlice], data: _CapturedData
    ) -> list[TokenAttention]:
        text_slice = next((s for s in slices if s.kind == "text"), None)
        if text_slice is None or not data.text.token_ids or data.text.tokenizer is None:
            return []
        length = text_slice.end - text_slice.start
        return _tokens_to_words(
            data.text.token_ids[:length], weights_1d[text_slice.start : text_slice.end], data.text.tokenizer
        )


class SdpaPolicyProbe(ModelProbe):
    """Opt-in eager fallback for SDPA-based action experts (XR0, MolmoAct2, future policies)."""

    def __init__(self, policy_name: str, attn_pattern: re.Pattern[str] = _SDPA_BLOCK_RE) -> None:
        self.policy_name = policy_name
        self._attn_pattern = attn_pattern

    def _find_attention_modules(self, policy: Any) -> dict[int, Any]:
        layers: dict[int, Any] = {}
        for name, module in policy.named_modules():
            if match := self._attn_pattern.search(name):
                layers[int(match[1])] = module
        return layers

    def _hook_attention(self, model: Any, policy: Any, data: _CapturedData, stack: ExitStack) -> int:
        import torch
        import torch.nn.functional as nn_functional

        modules = self._find_attention_modules(policy)
        if not modules:
            return 0
        _hook_preprocessors_for_text(model, data, stack)
        _hook_policy_preprocessor_for_text(policy, data, stack)

        active_layer: list[int | None] = [None]
        orig_sdpa = nn_functional.scaled_dot_product_attention

        def wrapped_sdpa(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            *args: Any,
            **kwargs: Any,
        ) -> torch.Tensor:
            layer_idx = active_layer[0]
            if layer_idx is not None:
                attn_mask = args[0] if len(args) > 0 else kwargs.get("attn_mask")
                is_causal = args[2] if len(args) > 2 else kwargs.get("is_causal", False)
                scale = args[3] if len(args) > 3 else kwargs.get("scale")
                weights = _sdpa_weights_bhk(query, key, attn_mask=attn_mask, is_causal=is_causal, scale=scale)
                if weights is not None:
                    data.attention[layer_idx] = weights
            return orig_sdpa(query, key, value, *args, **kwargs)

        def _enter(layer: int) -> Callable[..., None]:
            def _pre(_mod: Any, _inp: Any) -> None:
                active_layer[0] = layer

            return _pre

        def _exit(_mod: Any, _inp: Any, _out: Any) -> None:
            active_layer[0] = None

        stack.callback(setattr, nn_functional, "scaled_dot_product_attention", orig_sdpa)
        nn_functional.scaled_dot_product_attention = wrapped_sdpa
        for layer_idx, module in modules.items():
            stack.callback(module.register_forward_pre_hook(_enter(layer_idx)).remove)
            stack.callback(module.register_forward_hook(_exit).remove)
        return len(modules)


_PROBES: dict[str, ModelProbe] = {
    "pi05": Pi05Probe(),
    "act": ActProbe(),
    "smolvla": SmolVlaProbe(),
    "xr0": SdpaPolicyProbe("xr0", re.compile(r"dit\..*layers\.(\d+)\.attn$")),
    "molmoact2": SdpaPolicyProbe("molmoact2", re.compile(r"blocks\.(\d+)\.cross_attn$")),
}
_DEFAULT_PROBE = ModelProbe()


def probe_for(policy_name: str | None) -> ModelProbe:
    """Return the registered probe for ``policy_name``, or the generic fallback."""
    return _PROBES.get((policy_name or "").lower(), _DEFAULT_PROBE)


def capabilities_of(
    model: Any, *, policy_name: str | None = None, backend: str = "torch", has_images: bool = True
) -> IntrospectionCapabilities:
    """Inspect a loaded ``InferenceModel`` and return its dynamic introspection capabilities."""
    name = policy_name or getattr(model, "policy_name", "")
    return probe_for(name).capabilities(model, backend, has_images=has_images)


class VisionMaps:
    """Captured taps for one loaded model, plus temporal smoothing state for auto head selection."""

    def __init__(self, probe: ModelProbe | None = None, *, attention_hooked: bool = False) -> None:
        self.probe = probe or _DEFAULT_PROBE
        self.attention_hooked = attention_hooked
        self.cleanup = ExitStack()
        self.data = _CapturedData()
        self._ema_scores: dict[str, np.ndarray] = {}

    @property
    def outputs(self) -> list[Any]:
        return self.data.vision_outputs

    @outputs.setter
    def outputs(self, value: list[Any]) -> None:
        self.data.vision_outputs = value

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
        self.data.clear()
        if options is None or (not outputs and not attention):
            self._ema_scores.clear()
            return AttentionSnapshot()

        snapshot_data = _CapturedData(vision_outputs=outputs, attention=attention, text=text, extra=extra)
        if options.source == "attention" and attention:
            weights = {layer: _to_hk(_numpy(value)) for layer, value in attention.items()}
            return self._drain_attention(weights, cameras, options, snapshot_data)

        grids = [grid for output in outputs for grid in _grids(_numpy(output))]
        if len(grids) < len(cameras):
            return AttentionSnapshot()
        vision_maps = {
            camera: _normalized(_uncropped(grid, spec.height / spec.width, self.probe.pad_mode)).round(3).tolist()
            for (camera, spec), grid in zip(cameras.items(), grids, strict=False)
        }
        return AttentionSnapshot(vision_maps=vision_maps)

    def _drain_attention(
        self,
        weights: dict[int, np.ndarray],
        cameras: Mapping[str, ImageSpec],
        options: VisionMapOptions,
        data: _CapturedData,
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
            grids = [grid for output in data.vision_outputs for grid in _grids(_numpy(output))]
            if len(grids) < len(cameras):
                return AttentionSnapshot()
            return AttentionSnapshot(
                vision_maps={
                    camera: _normalized(_uncropped(grid, spec.height / spec.width, self.probe.pad_mode))
                    .round(3)
                    .tolist()
                    for (camera, spec), grid in zip(cameras.items(), grids, strict=False)
                }
            )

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
            cropped = _normalized(_uncropped(chosen_grid, spec.height / spec.width, sl.pad_mode))
            vision_maps[sl.name] = cropped.round(3).tolist()
            if selected is not None:
                selected_heads[sl.name] = selected
            if gallery:
                head_gallery[sl.name] = gallery

        summary_weights = _aggregate_key_weights(stacked, options.head)
        modality_shares = _modality_shares(summary_weights, slices, include_self=options.include_self)
        token_attention = self.probe.token_words(summary_weights, slices, data)

        return AttentionSnapshot(
            vision_maps=vision_maps,
            modality_shares=modality_shares,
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
        scores = np.array([_head_focus_score(grid) for grid in candidates], dtype=np.float32)

        gallery: list[HeadThumbnail] = []
        if options.include_head_gallery:
            order = np.argsort(scores)[::-1][:_TOP_K_GALLERY]
            for flat_idx in order:
                l_idx, h_idx = divmod(int(flat_idx), num_heads)
                thumb = _downsample_grid(_normalized(_uncropped(candidates[flat_idx], aspect, pad_mode)), max_side=8)
                gallery.append(
                    HeadThumbnail(
                        layer=chosen_layers[l_idx],
                        head=h_idx,
                        score=round(float(scores[flat_idx]), 4),
                        grid=thumb.round(3).tolist(),
                    )
                )

        if options.head == "auto":
            prev = self._ema_scores.get(camera)
            if prev is not None and prev.shape == scores.shape:
                smoothed = (1.0 - _EMA_ALPHA) * prev + _EMA_ALPHA * scores
            else:
                smoothed = scores
            self._ema_scores[camera] = smoothed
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
    maps = VisionMaps(probe=probe, attention_hooked=attention)
    try:
        if (policy := _torch_policy(model)) is not None:
            tapped = probe.attach_torch(model, policy, maps.data, maps.cleanup, attention=attention)
        elif _openvino_compiled(model) is not None:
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
    probe = probe_for(policy_name) if policy_name else _detect_probe_from_module(policy)
    maps.probe = probe
    maps.attention_hooked = attention
    return probe.attach_torch(None, policy, maps.data, maps.cleanup, attention=attention)


def tap_openvino(adapter: Any, model_path: Any, sink: Callable[[list[np.ndarray]], None]) -> bool:
    """Recompile the adapter's model with vision tap outputs added; ``sink`` gets them on each call."""
    import openvino as ov
    from physicalai.inference.adapters.openvino import _compile_config

    core = ov.Core()
    model = core.read_model(str(model_path))
    taps = _find_ov_vision_taps(model)
    if not taps:
        return False
    first = len(model.outputs)
    model.add_outputs(taps)
    compiled = core.compile_model(model, adapter.device, _compile_config(adapter.device, adapter.config))

    def infer(inputs: Any) -> Any:
        results = compiled(inputs)
        sink([np.asarray(results[index]) for index in range(first, len(compiled.outputs))])
        return results

    adapter.compiled_model = infer
    return True


# ---------------------------------------------------------------------------
# OpenVINO graph discovery & tapping
# ---------------------------------------------------------------------------


def _openvino_model_path(model: Any) -> Any:
    getter = getattr(model, "_get_model_path", None)
    return getter() if callable(getter) else None


def _find_ov_vision_taps(ov_model: Any) -> list[Any]:
    return [op.output(0) for op in ov_model.get_ordered_ops() if _is_tap_output(op)]


def _discover_ov_attention_ops(ov_model: Any) -> _OvAttentionSpec | None:
    """Locate the last denoising step's expert attention ops across any OpenVINO export.

    Supports both eager ``Softmax`` graphs (SmolVLA, Pi0.5 ONNX->OV, ACT) and fused
    ``ScaledDotProductAttention`` graphs (XR0, MolmoAct2, future SDPA models) by matching 4D
    cross/suffix attention ops with ``K > Q`` and keeping the final layer pass.
    """
    candidates: list[tuple[Any, int]] = []
    for op in ov_model.get_ordered_ops():
        op_type = op.get_type_name()
        if op_type == "Softmax":
            ps = op.output(0).get_partial_shape()
            if not ps.rank.is_static or ps.rank.get_length() != 4:
                continue
            _b, heads, q_len, k_len = ps
        elif op_type == "ScaledDotProductAttention":
            q_ps = op.input(0).get_partial_shape()
            k_ps = op.input(1).get_partial_shape()
            if not (q_ps.rank.is_static and k_ps.rank.is_static and q_ps.rank.get_length() == 4):
                continue
            heads, q_len, k_len = q_ps[1], q_ps[2], k_ps[2]
        else:
            continue
        if not (heads.is_static and q_len.is_static and k_len.is_static):
            continue
        if int(k_len.get_length()) > int(q_len.get_length()) > 0:
            candidates.append((op, int(heads.get_length())))

    if not candidates:
        return None

    # Prefer named layer indices (e.g. lm_expert.layers.<i>.self_attn.o_proj downstream); keeping the last
    # occurrence per layer index naturally selects the final denoising step.
    named_layers: dict[int, Any] = {}
    num_heads = candidates[-1][1]
    for op, heads in candidates:
        layer_idx = _downstream_layer_index(op)
        if layer_idx is not None:
            named_layers[layer_idx] = op
            num_heads = heads
    if named_layers:
        return _OvAttentionSpec(layer_ops=named_layers, num_heads=num_heads)

    # Fallback for ONNX->OV exports with stripped layer names: infer step count from shared consumer weights
    # or standard 10-step / 1-step layout and take the final pass.
    num_layers = _infer_ov_layer_count(candidates)
    last_pass = candidates[-num_layers:]
    return _OvAttentionSpec(
        layer_ops={idx: op for idx, (op, _h) in enumerate(last_pass)},
        num_heads=last_pass[-1][1],
    )


def _downstream_layer_index(op: Any, max_hops: int = 8) -> int | None:
    seen: set[int] = set()
    frontier = [op]
    for _ in range(max_hops):
        nxt: list[Any] = []
        for node in frontier:
            if id(node) in seen:
                continue
            seen.add(id(node))
            if match := _LAYER_IDX_RE.search(node.get_friendly_name()):
                return int(match[1])
            for out in node.outputs():
                for target in out.get_target_inputs():
                    nxt.append(target.get_node())
        frontier = nxt
    return None


def _infer_ov_layer_count(candidates: Sequence[tuple[Any, int]]) -> int:
    total = len(candidates)
    # Detect repeating layer pattern via shared MatMul constant weights (o_proj) if preserved.
    seen_weights: list[str] = []
    for op, _ in candidates:
        w = _downstream_matmul_weight(op)
        if w is not None and w not in seen_weights:
            seen_weights.append(w)
    if 0 < len(seen_weights) < total and total % len(seen_weights) == 0:
        return len(seen_weights)
    # Standard flow-matching exports unroll 10 denoising steps (e.g. Pi0.5: 10 * 18 = 180).
    if total >= 10 and total % 10 == 0:
        return total // 10
    return total


def _downstream_matmul_weight(op: Any, max_hops: int = 8) -> str | None:
    seen: set[int] = set()
    frontier = [op]
    for _ in range(max_hops):
        nxt: list[Any] = []
        for node in frontier:
            if id(node) in seen:
                continue
            seen.add(id(node))
            if node.get_type_name() == "MatMul":
                for inp in node.inputs():
                    src = inp.get_source_output().get_node()
                    if src.get_type_name() == "Constant":
                        return src.get_friendly_name()
                    if src.get_type_name() == "Convert":
                        inner = src.input(0).get_source_output().get_node()
                        if inner.get_type_name() == "Constant":
                            return inner.get_friendly_name()
            for out in node.outputs():
                for target in out.get_target_inputs():
                    nxt.append(target.get_node())
        frontier = nxt
    return None


def _ov_attention_mean_output(op: Any) -> Any:
    """Attach an in-graph query-mean node to an OV Softmax or ScaledDotProductAttention op."""
    import openvino as ov
    from openvino import opset13 as opset

    if op.get_type_name() == "Softmax":
        # (B, H, Q, K) or (H, Q, K) -> mean over Q axis (-2) -> (B, H, K) or (H, K)
        return opset.reduce_mean(op.output(0), opset.constant([-2], dtype=ov.Type.i64), keep_dims=False).output(0)

    # ScaledDotProductAttention: reconstruct softmax(Q @ K^T / sqrt(d) + mask) -> mean over query axis (-2).
    q_out = op.input(0).get_source_output()
    k_out = op.input(1).get_source_output()
    d = int(q_out.get_partial_shape()[-1].get_length())
    scale = opset.constant(d**-0.5, dtype=q_out.get_element_type())
    # Handle GQA where K has fewer heads than Q.
    q_ps = q_out.get_partial_shape()
    k_ps = k_out.get_partial_shape()
    if (
        q_ps.rank.is_static
        and q_ps.rank.get_length() == 4
        and q_ps[1].is_static
        and k_ps[1].is_static
        and int(q_ps[1].get_length()) != int(k_ps[1].get_length())
        and int(q_ps[1].get_length()) % int(k_ps[1].get_length()) == 0
    ):
        repeat = int(q_ps[1].get_length()) // int(k_ps[1].get_length())
        k_unsq = opset.unsqueeze(k_out, opset.constant([2], dtype=ov.Type.i64))
        k_tiled = opset.tile(k_unsq, opset.constant([1, 1, repeat, 1, 1], dtype=ov.Type.i64))
        k_out = opset.reshape(
            k_tiled,
            opset.constant([0, int(q_ps[1].get_length()), -1, d], dtype=ov.Type.i64),
            special_zero=True,
        ).output(0)
    scores = opset.multiply(opset.matmul(q_out, k_out, False, True), scale)
    if op.get_input_size() >= 4:
        mask_out = op.input(3).get_source_output()
        mask_ps = mask_out.get_partial_shape()
        if mask_ps.rank.is_static and mask_ps.rank.get_length() >= 2:
            if mask_out.get_element_type() == ov.Type.boolean:
                neg_inf = opset.constant(-1e9, dtype=scores.get_element_type())
                zero = opset.constant(0.0, dtype=scores.get_element_type())
                scores = opset.add(scores, opset.select(mask_out, zero, neg_inf))
            else:
                scores = opset.add(scores, opset.convert(mask_out, scores.get_element_type()))
    weights = opset.softmax(scores, axis=-1)
    return opset.reduce_mean(weights, opset.constant([-2], dtype=ov.Type.i64), keep_dims=False).output(0)


def _tap_openvino_model(
    adapter: Any,
    model_path: Any,
    data: _CapturedData,
    *,
    attention_finder: Callable[[Any], _OvAttentionSpec | None] | None,
) -> bool:
    """Recompile an OpenVINO model with vision taps and optional query-averaged attention outputs."""
    import openvino as ov
    from physicalai.inference.adapters.openvino import _compile_config

    core = ov.Core()
    ov_model = core.read_model(str(model_path))
    vision_taps = _find_ov_vision_taps(ov_model)
    attn_spec = attention_finder(ov_model) if attention_finder is not None else None
    attn_layers = sorted(attn_spec.layer_ops) if attn_spec is not None else []
    attn_taps = [_ov_attention_mean_output(attn_spec.layer_ops[layer]) for layer in attn_layers] if attn_spec else []

    extra_outputs = [*vision_taps, *attn_taps]
    if not extra_outputs:
        return False

    first = len(ov_model.outputs)
    vision_end = first + len(vision_taps)
    ov_model.add_outputs(extra_outputs)
    compiled = core.compile_model(ov_model, adapter.device, _compile_config(adapter.device, adapter.config))

    def infer(inputs: Any) -> Any:
        results = compiled(inputs)
        if vision_taps:
            data.vision_outputs.extend(np.asarray(results[i]) for i in range(first, vision_end))
        for offset, layer in enumerate(attn_layers):
            data.attention[layer] = np.asarray(results[vision_end + offset])
        return results

    adapter.compiled_model = infer
    return True


# ---------------------------------------------------------------------------
# Scoring, modality aggregation, and prompt tokenization helpers
# ---------------------------------------------------------------------------


def _head_focus_score(grid: np.ndarray) -> float:
    """Score one head's 2D camera map: high camera mass, low entropy, coherent multi-patch focus (sink-safe)."""
    import cv2

    grid_f = np.maximum(grid.astype(np.float32, copy=False), 0.0)
    mass = float(grid_f.sum())
    if mass < _MIN_CAMERA_MASS:
        return 0.0
    p = (grid_f / mass).ravel()
    nonzero = p[p > 0]
    max_entropy = math.log(max(len(p), 2))
    entropy = float(-(nonzero * np.log(nonzero)).sum())
    concentration = max(0.0, 1.0 - entropy / max_entropy)
    peak = float(grid_f.max())
    # BORDER_CONSTANT avoids replicating corner attention sinks across 4 of 9 blur cells.
    blurred_peak = float(cv2.blur(grid_f, (3, 3), borderType=cv2.BORDER_CONSTANT).max())
    # A 1-patch sink has blurred_peak / peak = 1/9 (~0.11); a 3x3 coherent object blob has ~1.0.
    coherence = (blurred_peak / peak) ** 2 if peak > 0 else 0.0
    return mass * concentration * coherence


def _aggregate_key_weights(stacked: np.ndarray, head: Literal["mean", "auto"] | int) -> np.ndarray:
    """Collapse ``(L, H, K)`` attention to ``(K,)`` according to the head option."""
    if isinstance(head, int) and 0 <= head < stacked.shape[1]:
        return stacked[:, head, :].mean(axis=0)
    return stacked.mean(axis=(0, 1))


def _modality_shares(
    weights_1d: np.ndarray, slices: Sequence[AttentionSlice], *, include_self: bool
) -> dict[str, float]:
    """Normalized attention share per modality/camera (sums to 1.0)."""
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


def _split_pi05_prompt_spans(
    raw_text: str, token_ids: list[int], tokenizer: Any
) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
    """Locate (task_span, state_span) in Pi0.5's ``Task: ..., State: ...;\\nAction: `` prompt."""
    if not token_ids or tokenizer is None:
        return None, None
    if raw_text and "State:" in raw_text and callable(tokenizer):
        try:
            enc = tokenizer(raw_text, return_offsets_mapping=True, add_special_tokens=True)
            offsets = enc.get("offset_mapping")
            if offsets is not None:
                task_char_start = raw_text.find("Task:")
                task_char_start = task_char_start + len("Task:") if task_char_start >= 0 else 0
                state_marker = raw_text.find(", State:")
                if state_marker < 0:
                    state_marker = raw_text.find("State:")
                    state_char_start = state_marker + len("State:")
                else:
                    state_char_start = state_marker + len(", State:")
                action_marker = raw_text.find(";\nAction:")
                if action_marker < 0:
                    action_marker = len(raw_text)

                task_indices = [
                    i
                    for i, (s, e) in enumerate(offsets[: len(token_ids)])
                    if e > s >= task_char_start and e <= state_marker
                ]
                state_indices = [
                    i
                    for i, (s, e) in enumerate(offsets[: len(token_ids)])
                    if e > s >= state_char_start and e <= action_marker
                ]
                task_span = (task_indices[0], task_indices[-1] + 1) if task_indices else None
                state_span = (state_indices[0], state_indices[-1] + 1) if state_indices else None
                return task_span, state_span
        except Exception:
            logger.debug("Offset mapping unavailable on tokenizer; falling back to token scan")

    pieces = [tokenizer.decode([tid]) for tid in token_ids]
    state_idx = next((i for i, p in enumerate(pieces) if "State" in p), None)
    action_idx = next((i for i, p in enumerate(pieces) if "Action" in p), len(pieces))
    if state_idx is None:
        return (0, len(pieces)), None
    return (0, state_idx), (state_idx, action_idx)


def _tokens_to_words(
    token_ids: list[int],
    weights: np.ndarray,
    tokenizer: Any,
    *,
    strip_prefix: str = "",
) -> list[TokenAttention]:
    """Merge subword tokens into readable words, summing each word's attention mass."""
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


# ---------------------------------------------------------------------------
# Hook and geometry utilities
# ---------------------------------------------------------------------------


def _vision_hook(data: _CapturedData) -> Callable[..., None]:
    import torch

    def capture(_module: Any, _inputs: Any, output: Any) -> None:
        values = output.values() if isinstance(output, dict) else [output]
        tensor = next((value for value in values if isinstance(value, torch.Tensor)), None)
        if tensor is not None:
            data.vision_outputs.append(tensor.detach())

    return capture


def _connector_tokens_hook(data: _CapturedData) -> Callable[..., None]:
    import torch

    def capture(_module: Any, _inputs: Any, output: Any) -> None:
        if isinstance(output, torch.Tensor) and output.ndim == 3:
            data.extra["connector_tokens"] = int(output.shape[1])

    return capture


def _eager_attention_hook(data: _CapturedData, layer: int) -> Callable[..., None]:
    import torch

    def capture_weights(_module: Any, _inputs: Any, output: Any) -> None:
        if isinstance(output, tuple) and len(output) > 1 and isinstance(output[1], torch.Tensor):
            data.attention[layer] = output[1].detach().mean(dim=2)

    return capture_weights


def _load_ov_vocab_tokenizer(artifact: Any) -> _OvVocabTokenizer | None:
    """Extract BPE vocabulary and special token IDs from OpenVINO's ``tokenizer.xml`` + ``.bin``.

    Reads the IR XML + binary buffer directly instead of ``ov.Core().read_model`` to avoid the
    ``openvino_tokenizers`` C++ extension teardown segfault on interpreter exit.
    """
    from pathlib import Path
    from xml.etree import ElementTree

    try:
        xml_path = Path(artifact)
        bin_path = xml_path.with_suffix(".bin")
        if not xml_path.is_file() or not bin_path.is_file():
            return None
        root = ElementTree.parse(xml_path).getroot()  # noqa: S314 - local export artifact
        layers = {layer.attrib["id"]: layer for layer in root.findall("./layers/layer")}
        edges = {
            (edge.attrib["to-layer"], int(edge.attrib["to-port"])): edge.attrib["from-layer"]
            for edge in root.findall("./edges/edge")
        }
        raw_bin = bin_path.read_bytes()
        dtypes: dict[str, Any] = {"i32": np.int32, "i64": np.int64, "u8": np.uint8}

        def read_const(layer_id: str) -> np.ndarray:
            data_el = layers[layer_id].find("data")
            if data_el is None:
                raise ValueError("Missing data element on Constant layer")
            dtype = dtypes[data_el.attrib["element_type"]]
            offset = int(data_el.attrib["offset"])
            size = int(data_el.attrib["size"])
            return np.frombuffer(raw_bin, dtype=dtype, count=size // np.dtype(dtype).itemsize, offset=offset)

        for lid, layer in layers.items():
            if layer.attrib.get("type") != "BPETokenizer":
                continue
            if not all((lid, port) in edges for port in (5, 6, 7)):
                continue
            begins = read_const(edges[(lid, 5)])
            ends = read_const(edges[(lid, 6)])
            chars = read_const(edges[(lid, 7)]).tobytes()
            vocab = [chars[b:e].decode("utf-8", errors="replace") for b, e in zip(begins, ends, strict=True)]
            special_ids = set(read_const(edges[(lid, 17)]).tolist()) if (lid, 17) in edges else set()
            return _OvVocabTokenizer(vocab, special_ids=special_ids)
    except Exception:
        logger.debug("Could not extract vocabulary from OpenVINO tokenizer artifact")
    return None


def _find_model_tokenizer(model: Any) -> Any:
    for prep in getattr(model, "preprocessors", None) or ():
        if (tok := getattr(prep, "_tokenizer", None)) is not None:
            return tok
        if (artifact := getattr(prep, "_artifact", None)) is not None and (
            ov_tok := _load_ov_vocab_tokenizer(artifact)
        ) is not None:
            return ov_tok
    return None


def _hook_preprocessors_for_text(model: Any, data: _CapturedData, stack: ExitStack) -> None:
    """Wrap any HFTokenizer or OVTokenizer preprocessor on ``InferenceModel`` to record prompt & token IDs."""
    preprocessors = getattr(model, "preprocessors", None)
    if not preprocessors:
        return
    for index, prep in enumerate(list(preprocessors)):
        tokenizer = getattr(prep, "_tokenizer", None)
        if tokenizer is None and (artifact := getattr(prep, "_artifact", None)) is not None:
            tokenizer = _load_ov_vocab_tokenizer(artifact)
        if tokenizer is None:
            continue

        def _wrap(original: Any, tok: Any) -> Callable[[Any], Any]:
            def _call(inputs: dict[str, Any]) -> Any:
                raw_tasks = inputs.get("task")
                if isinstance(raw_tasks, list) and raw_tasks:
                    raw_text = raw_tasks[0]
                elif isinstance(raw_tasks, str):
                    raw_text = raw_tasks
                else:
                    raw_text = ""
                result = original(inputs)
                ids = result.get("tokenized_prompt")
                mask = result.get("tokenized_prompt_mask")
                if ids is not None and mask is not None:
                    data.text = _CapturedText(
                        raw_text=str(raw_text),
                        token_ids=np.asarray(ids)[0].tolist(),
                        mask=[bool(v) for v in np.asarray(mask)[0].tolist()],
                        tokenizer=tok,
                    )
                return result

            return _call

        stack.callback(preprocessors.__setitem__, index, prep)
        preprocessors[index] = _wrap(prep, tokenizer)


def _hook_policy_preprocessor_for_text(policy: Any, data: _CapturedData, stack: ExitStack) -> None:
    """Capture prompt tokens from a torch policy's internal ``_preprocessor`` (used by SmolVLA/Pi0.5 torch exports)."""
    if policy is None:
        return
    preproc = getattr(policy, "_preprocessor", None)
    if preproc is None or not hasattr(preproc, "register_forward_hook"):
        return

    def capture(_module: Any, inputs: Any, output: Any) -> None:
        if not isinstance(output, dict):
            return
        ids = output.get("tokenized_prompt")
        mask = output.get("tokenized_prompt_mask")
        if ids is None or mask is None:
            return
        raw_text = ""
        if inputs and isinstance(inputs[0], dict):
            raw_tasks = inputs[0].get("task")
            if isinstance(raw_tasks, list) and raw_tasks:
                raw_text = str(raw_tasks[0])
            elif isinstance(raw_tasks, str):
                raw_text = raw_tasks
        tok = getattr(preproc, "_tokenizer", None) or getattr(preproc, "tokenizer", None)
        data.text = _CapturedText(
            raw_text=raw_text,
            token_ids=_numpy(ids)[0].astype(int).tolist(),
            mask=[bool(v) for v in _numpy(mask)[0].tolist()],
            tokenizer=tok,
        )

    stack.callback(preproc.register_forward_hook(capture).remove)


def _compute_eager_weights_bhk(query: Any, key: Any, mask: Any, head_dim: int) -> Any:
    """Compute ``(batch, heads, keys)`` attention weights averaged over queries for SmolVLA's (B, T, H, D) tensors."""
    import torch

    q = query.detach().float().transpose(1, 2)
    k = key.detach().float().transpose(1, 2)
    if q.shape[1] != k.shape[1] and q.shape[1] % k.shape[1] == 0:
        k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
    if mask is not None:
        m = mask.detach()
        if m.ndim == 3:
            m = m[:, None, :, :]
        scores = scores.masked_fill(~m.bool(), float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    weights = torch.nan_to_num(weights, nan=0.0)
    return weights.mean(dim=2)


def _sdpa_weights_bhk(
    query: Any, key: Any, *, attn_mask: Any = None, is_causal: bool = False, scale: float | None = None
) -> Any:
    """Compute ``(batch, heads, keys)`` weights from standard SDPA ``(B, H, T, D)`` inputs."""
    import torch

    if query.ndim != 4 or key.ndim != 4:
        return None
    q = query.detach().float()
    k = key.detach().float()
    if q.shape[1] != k.shape[1] and q.shape[1] % k.shape[1] == 0:
        k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    inv_scale = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(q, k.transpose(-2, -1)) * inv_scale
    if is_causal:
        q_len, k_len = q.shape[2], k.shape[2]
        causal = torch.tril(torch.ones((q_len, k_len), dtype=torch.bool, device=q.device))
        scores = scores.masked_fill(~causal, float("-inf"))
    if attn_mask is not None:
        m = attn_mask.detach()
        if m.dtype == torch.bool:
            scores = scores.masked_fill(~m, float("-inf"))
        else:
            scores = scores + m.float()
    weights = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
    return weights.mean(dim=2)


def _to_hk(arr: np.ndarray) -> np.ndarray:
    """Normalize ``(B, H, K)`` or ``(H, K)`` attention tensor to ``(H, K)``."""
    return arr[0] if arr.ndim == 3 else arr


def _torch_policy(model: Any) -> Any:
    adapter = getattr(model, "adapter", None)
    return getattr(adapter, "_policy", None)


def _openvino_compiled(model: Any) -> Any:
    adapter = getattr(model, "adapter", None)
    return getattr(adapter, "compiled_model", None)


def _detect_probe_from_module(policy: Any) -> ModelProbe:
    """Best-effort probe detection when ``hook_torch`` is called directly on an ``nn.Module`` in tests."""
    names = [name for name, _ in policy.named_modules()]
    if any(_PI05_EXPERT_ATTN.search(n) for n in names):
        return _PROBES["pi05"]
    if any("decoder.layers." in n and n.endswith("multihead_attn") for n in names):
        return _PROBES["act"]
    if _find_smolvla_vlm_with_expert(policy) is not None:
        return _PROBES["smolvla"]
    return _DEFAULT_PROBE


def _find_module_by_suffix(policy: Any, suffix: str) -> Any:
    for name, module in policy.named_modules():
        if name.endswith(suffix):
            return module
    return None


def _find_act_config(policy: Any) -> Any:
    for _, module in policy.named_modules():
        cfg = getattr(module, "config", None)
        if cfg is not None and hasattr(cfg, "robot_state_feature"):
            return cfg
    return None


def _find_smolvla_vlm_with_expert(policy: Any) -> Any:
    for _, module in policy.named_modules():
        if hasattr(module, "get_attention_interface") and hasattr(module, "lm_expert"):
            return module
    return None


def _infer_num_heads(module: Any) -> int:
    if module is None:
        return 0
    for attr in ("num_heads", "num_attention_heads"):
        if isinstance(val := getattr(module, attr, None), int) and val > 0:
            return val
    cfg = getattr(module, "config", None)
    if cfg is not None and isinstance(val := getattr(cfg, "num_attention_heads", None), int) and val > 0:
        return val
    q_proj = getattr(module, "q_proj", None)
    head_dim = getattr(module, "head_dim", None)
    if q_proj is not None and isinstance(head_dim, int) and head_dim > 0 and hasattr(q_proj, "out_features"):
        return int(q_proj.out_features) // head_dim
    return 0


def _default_layer_range(num_layers: int) -> list[int]:
    """Late-middle layers carry the cleanest task/object grounding in transformer action experts."""
    if num_layers <= 2:
        return [0, max(0, num_layers - 1)]
    first = max(0, round(num_layers * 0.75))
    last = max(first, num_layers - 2)
    return [first, last]


def _scope(op: Any) -> str | None:
    name: str = op.get_friendly_name()
    return name.removeprefix("__module.").split("/", 1)[0] if name.startswith("__module.") else None


def _tap_of(scope: str | None) -> str | None:
    """The tap module ``scope`` is in, such as ``_model.backbone`` for ``_model.backbone.layer4.1.relu``."""
    parts = (scope or "").split(".")
    end = next((index for index, part in enumerate(parts) if part in _GENERIC_VISION_TAPS), None)
    return None if end is None else ".".join(parts[: end + 1])


def _is_tap_output(op: Any) -> bool:
    """An op in a tap whose result leaves it: one per call of the tap, such as once per camera."""
    tap = _tap_of(_scope(op))
    return tap is not None and any(
        _tap_of(_scope(target.get_node())) != tap for output in op.outputs() for target in output.get_target_inputs()
    )


def _numpy(value: Any) -> np.ndarray:
    return value.float().cpu().numpy() if hasattr(value, "cpu") else np.asarray(value)


def _grids(output: np.ndarray) -> list[np.ndarray]:
    """Channel norm per position: ``(n, c, h, w)`` feature maps or ``(n, h * w, c)`` square patch tokens."""
    if output.ndim == 4:
        return list(np.linalg.norm(output, axis=1))
    side = math.isqrt(output.shape[1]) if output.ndim == 3 else 0
    if side and side * side == output.shape[1]:
        return list(np.linalg.norm(output, axis=2).reshape(-1, side, side))
    return []


def _uncropped(grid: np.ndarray, aspect: float, pad_mode: PadMode = "center") -> np.ndarray:
    """The part of ``grid`` the frame covers, ``aspect`` being its height over width."""
    if pad_mode == "none":
        return grid
    rows, cols = grid.shape
    if aspect < rows / cols:
        keep = max(1, round(cols * aspect))
        top = 0 if pad_mode == "top_left" else (rows - keep) // 2
        return grid[top : top + keep]
    keep = max(1, round(rows / aspect))
    left = 0 if pad_mode == "top_left" else (cols - keep) // 2
    return grid[:, left : left + keep]


def _normalized(grid: np.ndarray) -> np.ndarray:
    # The 99th percentile caps the odd patch that soaks up attention or activation everywhere (a "sink").
    low, high = float(grid.min()), float(np.percentile(grid, 99))
    return ((np.minimum(grid, high) - low) / (high - low if high > low else 1.0)).astype(np.float32)


def _downsample_grid(grid: np.ndarray, *, max_side: int) -> np.ndarray:
    import cv2

    h, w = grid.shape
    if max(h, w) <= max_side:
        return grid
    scale = max_side / max(h, w)
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    return cv2.resize(grid.astype(np.float32, copy=False), (new_w, new_h), interpolation=cv2.INTER_AREA)
