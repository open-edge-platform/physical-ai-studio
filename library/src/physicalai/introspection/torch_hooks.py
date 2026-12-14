# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PyTorch forward hooks, attention weight helpers, and preprocessor text capture."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch

from physicalai.introspection.scoring import CapturedData, as_numpy
from physicalai.introspection.types import CapturedText

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import ExitStack


def vision_hook(data: CapturedData) -> Callable[..., None]:
    """Build a forward hook that appends detached vision feature tensors to ``data``.

    Returns:
        PyTorch forward hook callable.
    """

    def capture(_module: object, _inputs: object, output: object) -> None:
        values = output.values() if isinstance(output, dict) else [output]
        tensor = next((value for value in values if isinstance(value, torch.Tensor)), None)
        if tensor is not None:
            data.vision_outputs.append(tensor.detach())

    return capture


def connector_tokens_hook(data: CapturedData) -> Callable[..., None]:
    """Build a forward hook that records the post-connector token count per camera.

    Returns:
        PyTorch forward hook callable.
    """

    def capture(_module: object, _inputs: object, output: object) -> None:
        if isinstance(output, torch.Tensor) and output.ndim == 3:  # noqa: PLR2004
            data.extra["connector_tokens"] = int(output.shape[1])

    return capture


def eager_attention_hook(data: CapturedData, layer: int) -> Callable[..., None]:
    """Build a forward hook that records query-averaged attention weights for ``layer``.

    Returns:
        PyTorch forward hook callable.
    """

    def capture_weights(_module: object, _inputs: object, output: object) -> None:
        if isinstance(output, tuple) and len(output) > 1 and isinstance(output[1], torch.Tensor):
            data.attention[layer] = output[1].detach().mean(dim=2)

    return capture_weights


def hook_policy_preprocessor_for_text(policy: object, data: CapturedData, stack: ExitStack) -> None:
    """Capture prompt tokens from a torch policy's internal ``_preprocessor`` (SmolVLA / Pi0.5)."""
    if policy is None:
        return
    preproc = getattr(policy, "_preprocessor", None)
    if preproc is None or not hasattr(preproc, "register_forward_hook"):
        return

    def capture(_module: object, inputs: tuple[object, ...], output: object) -> None:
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
        data.text = CapturedText(
            raw_text=raw_text,
            token_ids=as_numpy(ids)[0].astype(int).tolist(),
            mask=[bool(v) for v in as_numpy(mask)[0].tolist()],
            tokenizer=tok,
        )

    stack.callback(preproc.register_forward_hook(capture).remove)


def compute_eager_weights_bhk(
    query: torch.Tensor,
    key: torch.Tensor,
    mask: torch.Tensor | None,
    head_dim: int,
) -> torch.Tensor:
    """Compute ``(batch, heads, keys)`` attention weights averaged over queries for SmolVLA's ``(B, T, H, D)``.

    Returns:
        Query-averaged attention weights tensor of shape ``(B, H, K)``.
    """
    q = query.detach().float().transpose(1, 2)
    k = key.detach().float().transpose(1, 2)
    if q.shape[1] != k.shape[1] and q.shape[1] % k.shape[1] == 0:
        k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
    if mask is not None:
        m = mask.detach()
        if m.ndim == 3:  # noqa: PLR2004
            m = m[:, None, :, :]
        scores = scores.masked_fill(~m.bool(), float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    weights = torch.nan_to_num(weights, nan=0.0)
    return weights.mean(dim=2)


def sdpa_weights_bhk(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor | None:
    """Compute ``(batch, heads, keys)`` weights from standard SDPA ``(B, H, T, D)`` inputs.

    Returns:
        Query-averaged attention weights tensor of shape ``(B, H, K)``, or ``None`` for non-4D inputs.
    """
    if query.ndim != 4 or key.ndim != 4:  # noqa: PLR2004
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
        scores = scores.masked_fill(~m, float("-inf")) if m.dtype == torch.bool else scores + m.float()
    weights = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
    return weights.mean(dim=2)


def infer_num_heads(module: object) -> int:
    """Infer attention head count from a torch attention module's attributes or config.

    Returns:
        Positive head count, or ``0`` if it cannot be inferred.
    """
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


def find_module_by_suffix(policy: torch.nn.Module, suffix: str) -> Any:  # noqa: ANN401
    """Return the first submodule whose dotted name equals or ends with ``suffix``."""
    for name, module in policy.named_modules():
        if name == suffix or name.endswith(f".{suffix}"):
            return module
    return None
