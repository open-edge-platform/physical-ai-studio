"""Per-policy introspection probes and probe registry."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any

from loguru import logger

from schemas.runtime_session import IntrospectionCapabilities, TokenAttention, VisionMapSource
from workers.vision_maps.openvino_tap import (
    OvAttentionSpec,
    discover_ov_attention_ops,
    find_ov_vision_taps,
    openvino_compiled,
    openvino_model_path,
    tap_openvino_model,
)
from workers.vision_maps.scoring import (
    GENERIC_VISION_TAPS,
    AttentionSlice,
    CapturedData,
    PadMode,
    as_numpy,
    default_layer_range,
    tokens_to_words,
)
from workers.vision_maps.torch_hooks import (
    compute_eager_weights_bhk,
    connector_tokens_hook,
    eager_attention_hook,
    find_model_tokenizer,
    find_module_by_suffix,
    hook_policy_preprocessor_for_text,
    hook_preprocessors_for_text,
    infer_num_heads,
    sdpa_weights_bhk,
    torch_policy,
    vision_hook,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from contextlib import ExitStack

    import numpy as np

    from runtime_session.store import ImageSpec

_PI05_EXPERT_ATTN = re.compile(r"gemma_expert\.model\.layers\.(\d+)\.self_attn$")
_SDPA_BLOCK_RE = re.compile(r"(?:layers|blocks)\.(\d+)\.(?:self_attn|cross_attn)$")


class ModelProbe:
    """Base introspection adapter for a policy family."""

    policy_name: str = ""
    pad_mode: PadMode = "center"
    supports_text_tokens: bool = False

    def capabilities(self, model: Any, backend: str, *, has_images: bool) -> IntrospectionCapabilities:
        """Inspect a loaded ``InferenceModel`` and report supported introspection features."""
        policy = torch_policy(model)
        if policy is not None:
            return self._torch_capabilities(policy, has_images=has_images)
        if openvino_compiled(model) is not None and has_images and backend == "openvino":
            return self._openvino_capabilities(model)
        return IntrospectionCapabilities()

    def _torch_capabilities(self, policy: Any, *, has_images: bool) -> IntrospectionCapabilities:
        sources: list[VisionMapSource] = []
        attn_modules = self._find_attention_modules(policy)
        num_layers = len(attn_modules)
        num_heads = infer_num_heads(next(iter(attn_modules.values()), None)) if attn_modules else 0
        if has_images and num_layers > 0:
            sources.append("attention")
        if has_images and self._find_vision_modules(policy):
            sources.append("activation")
        default_layers = default_layer_range(num_layers) if num_layers > 0 else None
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
        model_path = openvino_model_path(model)
        if model_path is None:
            return IntrospectionCapabilities()
        try:
            import openvino as ov

            ov_model = ov.Core().read_model(str(model_path))
        except Exception:
            logger.exception("Could not inspect OpenVINO model graph for introspection capabilities")
            return IntrospectionCapabilities()

        vision_ops = find_ov_vision_taps(ov_model)
        attn_spec = self._find_ov_attention_ops(ov_model)
        sources: list[VisionMapSource] = []
        num_layers = len(attn_spec.layer_ops) if attn_spec is not None else 0
        num_heads = attn_spec.num_heads if attn_spec is not None else 0
        if num_layers > 0:
            sources.append("attention")
        if vision_ops:
            sources.append("activation")
        has_tokenizer = self.supports_text_tokens and find_model_tokenizer(model) is not None
        return IntrospectionCapabilities(
            sources=sources,
            num_layers=num_layers,
            num_heads=num_heads,
            default_layers=default_layer_range(num_layers) if num_layers > 0 else None,
            supports_modality=num_layers > 0,
            supports_tokens=num_layers > 0 and has_tokenizer,
            supports_live_toggle=False,
        )

    def _find_ov_attention_ops(self, ov_model: Any) -> OvAttentionSpec | None:
        return discover_ov_attention_ops(ov_model)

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
            if leaf in GENERIC_VISION_TAPS:
                found.append((name, module))
        return found

    def _find_attention_modules(self, policy: Any) -> dict[int, Any]:  # noqa: ARG002
        return {}

    def attach_torch(self, model: Any, policy: Any, data: CapturedData, stack: ExitStack, *, attention: bool) -> bool:
        """Install forward hooks on a torch export; returns whether any tap was attached."""
        taps = 0
        for _name, module in self._find_vision_modules(policy):
            stack.callback(module.register_forward_hook(vision_hook(data)).remove)
            taps += 1
        if attention:
            taps += self._hook_attention(model, policy, data, stack)
        return taps > 0

    def attach_openvino(self, model: Any, data: CapturedData, stack: ExitStack, *, attention: bool) -> bool:
        """Recompile the OpenVINO model with vision and (optionally) attention mean outputs."""
        adapter = model.adapter
        compiled = adapter.compiled_model
        model_path = openvino_model_path(model)
        if model_path is None:
            return False
        stack.callback(setattr, adapter, "compiled_model", compiled)
        if attention:
            hook_preprocessors_for_text(model, data, stack)
        return tap_openvino_model(
            adapter,
            model_path,
            data,
            attention_finder=self._find_ov_attention_ops if attention else None,
        )

    def _hook_attention(self, model: Any, policy: Any, data: CapturedData, stack: ExitStack) -> int:  # noqa: ARG002
        modules = self._find_attention_modules(policy)
        for layer_idx, module in modules.items():
            stack.callback(module.register_forward_hook(eager_attention_hook(data, layer_idx)).remove)
        return len(modules)

    def key_slices(
        self,
        total_keys: int,
        cameras: Mapping[str, ImageSpec],
        data: CapturedData,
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

    def _camera_token_count(self, cameras: Mapping[str, ImageSpec], data: CapturedData) -> int | None:
        if not data.vision_outputs or not cameras:
            return None
        first = as_numpy(data.vision_outputs[0])
        if first.ndim != 3:
            return None
        return int(first.shape[1])

    def token_words(
        self,
        weights_1d: np.ndarray,
        slices: Sequence[AttentionSlice],
        data: CapturedData,
    ) -> list[TokenAttention]:
        text_slice = next((s for s in slices if s.kind == "text"), None)
        if text_slice is None:
            return []
        ids, start, strip_prefix = self.text_token_span(slices, data)
        if not ids or data.text.tokenizer is None:
            return []
        end = min(start + len(ids), text_slice.end)
        if end <= start:
            return []
        return tokens_to_words(
            ids[: end - start], weights_1d[start:end], data.text.tokenizer, strip_prefix=strip_prefix
        )

    def text_token_span(
        self,
        slices: Sequence[AttentionSlice],  # noqa: ARG002
        data: CapturedData,  # noqa: ARG002
    ) -> tuple[list[int], int, str]:
        """Return ``(token_ids, slice_start_index, strip_prefix)`` aligned with the text attention slice."""
        return [], 0, ""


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

    def _hook_attention(self, model: Any, policy: Any, data: CapturedData, stack: ExitStack) -> int:
        count = super()._hook_attention(model, policy, data, stack)
        hook_preprocessors_for_text(model, data, stack)
        hook_policy_preprocessor_for_text(policy, data, stack)
        empty_cameras = _find_pi05_empty_cameras(model, policy)
        if empty_cameras > 0:
            data.persistent["empty_cameras"] = empty_cameras
        return count

    def attach_openvino(self, model: Any, data: CapturedData, stack: ExitStack, *, attention: bool) -> bool:
        empty_cameras = _find_pi05_empty_cameras(model, None)
        if empty_cameras > 0:
            data.persistent["empty_cameras"] = empty_cameras
        return super().attach_openvino(model, data, stack, attention=attention)

    def _camera_token_count(self, cameras: Mapping[str, ImageSpec], data: CapturedData) -> int | None:
        tokens = super()._camera_token_count(cameras, data)
        if tokens is not None:
            return tokens
        # Pi0.5 ONNX->OV exports drop vision tap names; PaliGemma SigLIP 224/14 produces 16x16 = 256 tokens/camera.
        return 256 if cameras else None

    def key_slices(
        self,
        total_keys: int,
        cameras: Mapping[str, ImageSpec],
        data: CapturedData,
    ) -> list[AttentionSlice]:
        slices = super().key_slices(total_keys, cameras, data)
        if not slices:
            return []
        tokens_per_cam = slices[0].end - slices[0].start
        # Account for masked dummy camera slots appended after real cameras in Pi0.5 preprocessors.
        total_cam_slots = len(slices) + int(data.persistent.get("empty_cameras", 0))
        if data.vision_outputs:
            first = as_numpy(data.vision_outputs[0])
            if first.ndim == 3 and first.shape[0] > total_cam_slots:
                total_cam_slots = int(first.shape[0])
        prefix_end = min(total_cam_slots * tokens_per_cam, total_keys)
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

    def text_token_span(self, slices: Sequence[AttentionSlice], data: CapturedData) -> tuple[list[int], int, str]:
        text_slice = next((s for s in slices if s.kind == "text"), None)
        if text_slice is None or not data.text.token_ids:
            return [], 0, ""
        cam_slices = [s for s in slices if s.kind == "camera"]
        tokens_per_cam = (cam_slices[0].end - cam_slices[0].start) if cam_slices else 0
        total_cam_slots = len(cam_slices) + int(data.persistent.get("empty_cameras", 0))
        if data.vision_outputs:
            first = as_numpy(data.vision_outputs[0])
            if first.ndim == 3 and first.shape[0] > total_cam_slots:
                total_cam_slots = int(first.shape[0])
        prompt_start = total_cam_slots * tokens_per_cam
        rel_start = max(0, text_slice.start - prompt_start)
        rel_end = max(rel_start, text_slice.end - prompt_start)
        return data.text.token_ids[rel_start:rel_end], prompt_start + rel_start, "Task:"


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

    def _find_ov_attention_ops(self, ov_model: Any) -> OvAttentionSpec | None:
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
        return OvAttentionSpec(layer_ops=layer_ops, num_heads=num_heads) if layer_ops else None

    def _hook_attention(self, model: Any, policy: Any, data: CapturedData, stack: ExitStack) -> int:  # noqa: ARG002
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
            data.persistent["act_config"] = inner
        return len(modules)

    def key_slices(
        self,
        total_keys: int,
        cameras: Mapping[str, ImageSpec],
        data: CapturedData,
    ) -> list[AttentionSlice]:
        # ACT encoder sequence: [latent, (robot_state), (env_state), (task), img_0_tokens, img_1_tokens, ...]
        grids: list[tuple[int, int]] = []
        for out in data.vision_outputs:
            arr = as_numpy(out)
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
        cfg = data.persistent.get("act_config")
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
        num_layers = 0
        if vlm_with_expert is not None:
            num_layers = int(
                getattr(vlm_with_expert, "num_expert_layers", 0) or getattr(vlm_with_expert, "num_vlm_layers", 0)
            )
        num_heads = 0
        if vlm_with_expert is not None:
            lm_expert = getattr(vlm_with_expert, "lm_expert", None)
            layers = getattr(lm_expert, "layers", None)
            if layers:
                num_heads = infer_num_heads(getattr(layers[0], "self_attn", None))
        sources: list[VisionMapSource] = []
        if has_images and num_layers > 0:
            sources.append("attention")
        if has_images and self._find_vision_modules(policy):
            sources.append("activation")
        return IntrospectionCapabilities(
            sources=sources,
            num_layers=num_layers,
            num_heads=num_heads,
            default_layers=default_layer_range(num_layers) if num_layers > 0 else None,
            supports_modality=num_layers > 0,
            supports_tokens=num_layers > 0,
            supports_live_toggle=True,
        )

    def _find_vision_modules(self, policy: Any) -> list[tuple[str, Any]]:
        found = [(n, m) for n, m in policy.named_modules() if n.endswith("vision_model.post_layernorm")]
        return found or super()._find_vision_modules(policy)

    def attach_torch(self, model: Any, policy: Any, data: CapturedData, stack: ExitStack, *, attention: bool) -> bool:
        taps = super().attach_torch(model, policy, data, stack, attention=attention)
        # SmolVLA's connector pixel-shuffles 1024 (32x32) SigLIP patches down to 64 (8x8) VLM tokens per camera.
        connector = find_module_by_suffix(policy, "vlm.model.connector")
        if connector is not None:
            stack.callback(connector.register_forward_hook(connector_tokens_hook(data)).remove)
        _hook_smolvla_camera_layout(model, policy, data, stack)
        return taps

    def attach_openvino(self, model: Any, data: CapturedData, stack: ExitStack, *, attention: bool) -> bool:
        taps = super().attach_openvino(model, data, stack, attention=attention)
        if taps:
            _hook_smolvla_camera_layout(model, None, data, stack)
        return taps

    def _hook_attention(self, model: Any, policy: Any, data: CapturedData, stack: ExitStack) -> int:
        vlm_with_expert = _find_smolvla_vlm_with_expert(policy)
        if vlm_with_expert is None:
            return 0
        hook_preprocessors_for_text(model, data, stack)
        hook_policy_preprocessor_for_text(policy, data, stack)
        orig_get_attn = getattr(vlm_with_expert, "get_attention_interface", None)
        if orig_get_attn is None:
            return 0

        layer_counter = {"idx": 0}
        num_vlm = int(getattr(vlm_with_expert, "num_vlm_layers", 0))
        num_expert = int(getattr(vlm_with_expert, "num_expert_layers", num_vlm) or num_vlm)
        active_layers = max(num_expert, 1)
        data.on_drain.append(lambda: layer_counter.__setitem__("idx", 0))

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
                    layer_idx = layer_counter["idx"] % active_layers
                    layer_counter["idx"] += 1
                    weights = compute_eager_weights_bhk(query_states, key_states, attention_mask, head_dim)
                    if weights is not None:
                        data.attention[layer_idx] = weights
                return out

            return capturing_attn

        stack.callback(setattr, vlm_with_expert, "get_attention_interface", orig_get_attn)
        vlm_with_expert.get_attention_interface = wrapped_get_attn
        return num_expert

    def _camera_token_count(self, cameras: Mapping[str, ImageSpec], data: CapturedData) -> int | None:
        # Prefer the post-connector token count (e.g. 64 after 4x4 pixel shuffle); fallback to 64 or vision output.
        connector_tokens = data.extra.get("connector_tokens")
        if isinstance(connector_tokens, int) and connector_tokens > 0:
            return connector_tokens
        if data.vision_outputs:
            first = as_numpy(data.vision_outputs[0])
            if first.ndim == 3:
                raw = int(first.shape[1])
                # SigLIP 512/16 = 32x32 (1024) pixel-shuffled by scale_factor=4 -> 8x8 (64) in SmolVLM2.
                return raw // 16 if raw == 1024 else raw
        return 64 if cameras else None

    def _camera_slices(
        self,
        total_keys: int,
        cameras: Mapping[str, ImageSpec],
        data: CapturedData,
    ) -> tuple[list[AttentionSlice], int]:
        slot_layout = data.extra.get("camera_slots")
        if not (isinstance(slot_layout, list) and slot_layout):
            fallback = super().key_slices(total_keys, cameras, data)
            return fallback, (fallback[-1].end if fallback else 0)
        tokens = self._camera_token_count(cameras, data)
        if tokens is None:
            return [], 0
        side = math.isqrt(tokens)
        if side * side != tokens:
            return [], 0
        slices: list[AttentionSlice] = []
        for slot_idx, camera in enumerate(slot_layout):
            start = slot_idx * tokens
            if start + tokens > total_keys:
                break
            if camera is not None and camera in cameras:
                slices.append(
                    AttentionSlice(
                        kind="camera",
                        name=camera,
                        start=start,
                        end=start + tokens,
                        grid_shape=(side, side),
                        pad_mode=self.pad_mode,
                    )
                )
        return slices, min(len(slot_layout) * tokens, total_keys)

    def key_slices(
        self,
        total_keys: int,
        cameras: Mapping[str, ImageSpec],
        data: CapturedData,
    ) -> list[AttentionSlice]:
        # SmolVLA prefix: [slot_0..slot_N (connector tokens each, including empty slots), lang_tokens, state_emb (1)]
        slices, offset = self._camera_slices(total_keys, cameras, data)
        if not slices:
            return []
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

    def text_token_span(self, slices: Sequence[AttentionSlice], data: CapturedData) -> tuple[list[int], int, str]:
        text_slice = next((s for s in slices if s.kind == "text"), None)
        if text_slice is None or not data.text.token_ids:
            return [], 0, ""
        length = text_slice.end - text_slice.start
        return data.text.token_ids[:length], text_slice.start, ""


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

    def _hook_attention(self, model: Any, policy: Any, data: CapturedData, stack: ExitStack) -> int:
        import torch
        import torch.nn.functional as nn_functional

        modules = self._find_attention_modules(policy)
        if not modules:
            return 0
        hook_preprocessors_for_text(model, data, stack)
        hook_policy_preprocessor_for_text(policy, data, stack)

        active_layer: list[int | None] = [None]
        data.on_drain.append(lambda: active_layer.__setitem__(0, None))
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
                weights = sdpa_weights_bhk(query, key, attn_mask=attn_mask, is_causal=is_causal, scale=scale)
                if weights is not None:
                    data.attention[layer_idx] = weights
            return orig_sdpa(query, key, value, *args, **kwargs)

        def _wrap_forward(module: Any, layer: int) -> Callable[..., Any]:
            orig_forward = module.forward

            def guarded_forward(*args: Any, **kwargs: Any) -> Any:
                prev = active_layer[0]
                active_layer[0] = layer
                try:
                    return orig_forward(*args, **kwargs)
                finally:
                    active_layer[0] = prev

            return guarded_forward

        stack.callback(setattr, nn_functional, "scaled_dot_product_attention", orig_sdpa)
        nn_functional.scaled_dot_product_attention = wrapped_sdpa
        for layer_idx, module in modules.items():
            stack.callback(setattr, module, "forward", module.forward)
            module.forward = _wrap_forward(module, layer_idx)
        return len(modules)


_PROBES: dict[str, ModelProbe] = {
    "pi05": Pi05Probe(),
    "act": ActProbe(),
    "smolvla": SmolVlaProbe(),
}
DEFAULT_PROBE = ModelProbe()


def probe_for(policy_name: str | None) -> ModelProbe:
    """Return the registered probe for ``policy_name``, or the generic fallback."""
    return _PROBES.get((policy_name or "").lower(), DEFAULT_PROBE)


def detect_probe_from_module(policy: Any) -> ModelProbe:
    """Best-effort probe detection when ``hook_torch`` is called directly on an ``nn.Module`` in tests."""
    names = [name for name, _ in policy.named_modules()]
    if any(_PI05_EXPERT_ATTN.search(n) for n in names):
        return _PROBES["pi05"]
    if any("decoder.layers." in n and n.endswith("multihead_attn") for n in names):
        return _PROBES["act"]
    if _find_smolvla_vlm_with_expert(policy) is not None:
        return _PROBES["smolvla"]
    return DEFAULT_PROBE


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
    # Use the last occurrence so a user task mentioning "State" or "Action" does not split early.
    state_idx = next((i for i in range(len(pieces) - 1, -1, -1) if "State" in pieces[i]), None)
    action_idx = next((i for i in range(len(pieces) - 1, -1, -1) if "Action" in pieces[i]), len(pieces))
    if state_idx is None:
        return (0, len(pieces)), None
    if action_idx < state_idx:
        action_idx = len(pieces)
    # Skip the "State" and ":" header tokens so only the discretized state bins count as state.
    state_start = state_idx + 1
    while state_start < action_idx and pieces[state_start].strip() in {"", ":", ","}:
        state_start += 1
    return (0, state_idx), (state_start, action_idx)


def _find_pi05_empty_cameras(model: Any, policy: Any) -> int:
    """Read ``empty_cameras`` from a Pi0.5 Torch policy's preprocessor or InferenceModel preprocessors."""
    if policy is not None:
        preproc = getattr(policy, "_preprocessor", None)
        if isinstance(val := getattr(preproc, "empty_cameras", None), int) and val > 0:
            return val
    for prep in getattr(model, "preprocessors", None) or ():
        for attr in ("_empty_cameras", "empty_cameras"):
            if isinstance(val := getattr(prep, attr, None), int) and val > 0:
                return val
    return 0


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


def _strip_camera_key(key: str | None) -> str | None:
    if key is None:
        return None
    for prefix in ("observation.images.", "images."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _hook_smolvla_camera_layout(model: Any, policy: Any, data: CapturedData, stack: ExitStack) -> None:
    """Record the preprocessor's resolved camera slot order (including empty slots) per forward pass."""
    preproc = getattr(policy, "_preprocessor", None) if policy is not None else None
    if preproc is not None and callable(getattr(preproc, "_camera_slot_layout", None)):
        orig = preproc._camera_slot_layout

        def wrapped_torch(batch_img_keys: list[str]) -> list[str | None]:
            layout = orig(batch_img_keys)
            data.extra["camera_slots"] = [_strip_camera_key(k) for k in layout]
            return layout

        stack.callback(setattr, preproc, "_camera_slot_layout", orig)
        preproc._camera_slot_layout = wrapped_torch
        return

    for prep in getattr(model, "preprocessors", None) or ():
        if callable(getattr(prep, "_camera_slot_layout", None)):
            orig = prep._camera_slot_layout

            def wrapped_ov(
                image_keys: list[str], _orig: Callable[[list[str]], list[str | None]] = orig
            ) -> list[str | None]:
                layout = _orig(image_keys)
                data.extra["camera_slots"] = [_strip_camera_key(k) for k in layout]
                return layout

            stack.callback(setattr, prep, "_camera_slot_layout", orig)
            prep._camera_slot_layout = wrapped_ov
            return
