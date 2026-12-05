"""OpenVINO graph discovery, output tapping, and vocabulary extraction for model introspection."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.etree import ElementTree  # nosec B405

import numpy as np
from loguru import logger

from workers.vision_maps.scoring import GENERIC_VISION_TAPS, CapturedData

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

_LAYER_IDX_RE = re.compile(r"(?:layers|blocks)\.(\d+)\.")


@dataclass(frozen=True)
class OvAttentionSpec:
    """Discovered OpenVINO attention layers (either Softmax or ScaledDotProductAttention ops)."""

    layer_ops: dict[int, Any]
    num_heads: int


class OvVocabTokenizer:
    """Minimal decode-only tokenizer wrapper built from an OpenVINO ``BPETokenizer`` graph."""

    def __init__(self, vocab: list[str], special_ids: set[int] | None = None) -> None:
        self._vocab = vocab
        self.all_special_ids = sorted(special_ids or set())

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self._vocab[i] if 0 <= i < len(self._vocab) else "" for i in ids]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.convert_ids_to_tokens(ids))


def openvino_compiled(model: Any) -> Any:
    """Return the adapter's compiled OpenVINO model, if present."""
    adapter = getattr(model, "adapter", None)
    return getattr(adapter, "compiled_model", None)


def openvino_model_path(model: Any) -> Any:
    """Return the path to the model's OpenVINO IR XML file, if available."""
    getter = getattr(model, "_get_model_path", None)
    return getter() if callable(getter) else None


def find_ov_vision_taps(ov_model: Any) -> list[Any]:
    """Return output ports leaving vision encoder tap modules in ``ov_model``."""
    return [op.output(0) for op in ov_model.get_ordered_ops() if _is_tap_output(op)]


def discover_ov_attention_ops(ov_model: Any) -> OvAttentionSpec | None:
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
        return OvAttentionSpec(layer_ops=named_layers, num_heads=num_heads)

    # Fallback for ONNX->OV exports with stripped layer names: infer step count from shared consumer weights
    # or standard 10-step / 1-step layout and take the final pass.
    num_layers = _infer_ov_layer_count(candidates)
    last_pass = candidates[-num_layers:]
    return OvAttentionSpec(
        layer_ops={idx: op for idx, (op, _h) in enumerate(last_pass)},
        num_heads=last_pass[-1][1],
    )


def tap_openvino_model(
    adapter: Any,
    model_path: Any,
    data: CapturedData,
    *,
    attention_finder: Callable[[Any], OvAttentionSpec | None] | None,
) -> bool:
    """Recompile an OpenVINO model with vision taps and optional query-averaged attention outputs."""
    import openvino as ov
    from physicalai.inference.adapters.openvino import _compile_config

    core = ov.Core()
    ov_model = core.read_model(str(model_path))
    vision_taps = find_ov_vision_taps(ov_model)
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


def load_ov_vocab_tokenizer(artifact: Any) -> OvVocabTokenizer | None:
    """Extract BPE vocabulary and special token IDs from OpenVINO's ``tokenizer.xml`` + ``.bin``.

    Reads the IR XML + binary buffer directly instead of ``ov.Core().read_model`` to avoid the
    ``openvino_tokenizers`` C++ extension teardown segfault on interpreter exit.
    """
    try:
        xml_path = Path(artifact)
        bin_path = xml_path.with_suffix(".bin")
        if not xml_path.is_file() or not bin_path.is_file():
            return None
        # Studio writes these artifacts itself during export; models cannot be uploaded.
        # nosemgrep: python.lang.security.use-defused-xml-parse.use-defused-xml-parse
        root = ElementTree.parse(xml_path).getroot()  # noqa: S314  # nosec B314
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
            return OvVocabTokenizer(vocab, special_ids=special_ids)
    except Exception:
        logger.debug("Could not extract vocabulary from OpenVINO tokenizer artifact")
    return None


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


def _scope(op: Any) -> str | None:
    name: str = op.get_friendly_name()
    return name.removeprefix("__module.").split("/", 1)[0] if name.startswith("__module.") else None


def _tap_of(scope: str | None) -> str | None:
    """The tap module ``scope`` is in, such as ``_model.backbone`` for ``_model.backbone.layer4.1.relu``."""
    parts = (scope or "").split(".")
    end = next((index for index, part in enumerate(parts) if part in GENERIC_VISION_TAPS), None)
    if end is None:
        return None
    tap = ".".join(parts[: end + 1])
    if parts[end] == "post_layernorm" and "vision" not in tap and any(p in tap for p in ("dit", "expert", "action")):
        return None
    return tap


def _is_tap_output(op: Any) -> bool:
    """An op in a tap whose result leaves it: one per call of the tap, such as once per camera."""
    tap = _tap_of(_scope(op))
    return tap is not None and any(
        _tap_of(_scope(target.get_node())) != tap for output in op.outputs() for target in output.get_target_inputs()
    )
