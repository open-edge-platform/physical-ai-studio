# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Ported from RLWRLD/RLDX-1 (Apache-2.0)

"""Inference-only Intel XPU fast paths for the Qwen3-VL backbone.

- Text decoder linears get a ``(K, N)``-contiguous weight so oneDNN runs an NN GEMM.
- Vision blocks fuse ``proj + residual``, ``fc1 + GELU`` and ``fc2 + residual`` via oneDNN post-ops.

Parameter names, shapes and values are unchanged, so checkpoints and exports are unaffected.
"""

from __future__ import annotations

from functools import partial
from types import MethodType
from typing import Any

import torch
from torch import nn

from physicalai.policies.rldx1.components.backbone.modeling_qwen3_vl import (
    Qwen3VLTextDecoderLayer,
    Qwen3VLVisionBlock,
)

_ONEDNN_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_TANH_GELUS = {"GELUTanh", "PytorchGELUTanh", "NewGELUActivation"}


def _has_onednn_postops() -> bool:
    linear_pointwise = getattr(torch.ops.mkldnn, "_linear_pointwise", None)
    return bool(torch._C._has_mkldnn) and hasattr(linear_pointwise, "binary")  # noqa: SLF001


def _fused_vision_block_forward(
    module: Qwen3VLVisionBlock,
    hidden_states: torch.Tensor,
    *args: Any,  # noqa: ANN401
    approximate: str,
    **kwargs: Any,  # noqa: ANN401
) -> torch.Tensor:
    if torch.is_grad_enabled() or hidden_states.device.type != "xpu":
        return Qwen3VLVisionBlock.forward(module, hidden_states, *args, **kwargs)
    linear_pointwise = torch.ops.mkldnn._linear_pointwise  # noqa: SLF001
    attn, mlp = module.attn, module.mlp
    attn_out = attn(module.norm1(hidden_states), *args, project=False, **kwargs)
    # Out-of-place "add" keeps the residual intact ("sum" would mutate it).
    hidden_states = linear_pointwise.binary(attn_out, hidden_states, attn.proj.weight, attn.proj.bias, "add")
    act = linear_pointwise(
        module.norm2(hidden_states),
        mlp.linear_fc1.weight,
        mlp.linear_fc1.bias,
        "gelu",
        [],
        approximate,
    )
    return linear_pointwise.binary(act, hidden_states, mlp.linear_fc2.weight, mlp.linear_fc2.bias, "add")


def _gelu_approximate(block: Qwen3VLVisionBlock) -> str | None:
    linears = (block.attn.proj, block.mlp.linear_fc1, block.mlp.linear_fc2)
    if not all(
        type(m) is nn.Linear and m.weight.device.type == "xpu" and m.weight.dtype in _ONEDNN_DTYPES for m in linears
    ):
        return None
    act = block.mlp.act_fn
    if isinstance(act, nn.GELU):
        return act.approximate
    if type(act).__name__ in _TANH_GELUS:
        return "tanh"
    return None


def _pretranspose_linears(layer: nn.Module) -> None:
    for linear in layer.modules():
        weight = getattr(linear, "weight", None)
        if type(linear) is nn.Linear and weight is not None and weight.device.type == "xpu" and weight.is_contiguous():
            linear.weight.data = weight.data.t().contiguous().t()


def prepare_xpu_inference(backbone: nn.Module) -> None:
    """Install the XPU inference fast paths on every Qwen3-VL text layer and vision block in ``backbone``."""
    fuse_vision = _has_onednn_postops()
    with torch.no_grad():
        for module in backbone.modules():
            if isinstance(module, Qwen3VLTextDecoderLayer):
                _pretranspose_linears(module)
            elif fuse_vision and isinstance(module, Qwen3VLVisionBlock):
                approximate = _gelu_approximate(module)
                if approximate is not None:
                    forward = partial(_fused_vision_block_forward, approximate=approximate)
                    module.forward = MethodType(forward, module)  # type: ignore[method-assign]
    torch.xpu.empty_cache()
