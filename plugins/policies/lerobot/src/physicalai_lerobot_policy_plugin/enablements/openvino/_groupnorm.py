# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared FX graph GroupNorm decomposition for OpenVINO CPU stability.

Decomposes ``aten.native_group_norm.default`` and ``aten.group_norm.default`` into
primitive PyTorch FX operations (``reshape -> mean -> sub/mul/add/rsqrt -> optional
affine``) so OpenVINO CPU compilation avoids the Snippets ``GroupNormalization``
residual graph SIGSEGV (``CVS-201816``). Keeps zero top-level ``torch`` or
``lerobot`` imports so isolated workers and tests stay lightweight.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

_NATIVE_GROUP_NORM_ARITY = 8
_MIN_GROUP_NORM_RANK = 2
_GETITEM_ARITY = 2
_GROUP_NORM_WEIGHT_IDX = 2
_GROUP_NORM_BIAS_IDX = 3
_GROUP_NORM_EPS_IDX = 4


# TODO(samet-akcay): #1578 (CVS-201816) remove once OV CPU Snippets fixes GroupNorm.  # ruff: ignore[line-contains-todo]
def decompose_group_norm(program: Any) -> bool:  # ruff: ignore[any-type]
    """Decompose GroupNorm FX nodes into primitive ops before OpenVINO lowering.

    Handles both ``aten.native_group_norm.default`` (rewritten only when all users
    exclusively read output index ``0`` via ``operator.getitem``) and
    ``aten.group_norm.default``.

    Returns:
        ``True`` if at least one GroupNorm node was decomposed.
    """
    import operator  # ruff: ignore[import-outside-top-level]

    import torch  # ruff: ignore[import-outside-top-level]

    graph = program.graph
    changed = False
    for node in list(graph.nodes):
        if node.op != "call_function":
            continue
        if node.target is torch.ops.aten.native_group_norm.default:
            changed |= _rewrite_native_group_norm(program, node, operator.getitem)
        elif node.target is torch.ops.aten.group_norm.default:
            changed |= _rewrite_group_norm(program, node)
    if changed:
        graph.eliminate_dead_code()
        program.graph_module.recompile()
    return changed


def _rewrite_native_group_norm(program: Any, node: Any, getitem_op: object) -> bool:  # ruff: ignore[any-type]
    if len(node.args) != _NATIVE_GROUP_NORM_ARITY or not node.users:
        return False
    users = list(node.users)
    for user in users:
        if user.op != "call_function" or user.target is not getitem_op:
            return False
        args = user.args
        if len(args) != _GETITEM_ARITY or args[0] is not node or type(args[1]) is not int or args[1] != 0:
            return False

    x, weight, bias, batch, channels, hxw, groups, eps = node.args
    raw_shape = _extract_shape(node, x, users[0])
    if raw_shape is None:
        return False

    with program.graph.inserting_before(node):
        replacement, created = _emit_decomposed_group_norm(
            graph=program.graph,
            x=x,
            weight=weight,
            bias=bias,
            batch=batch,
            channels=channels,
            hxw=hxw,
            groups=groups,
            eps=eps,
            raw_shape=raw_shape,
        )
    _propagate_fake_vals(created, x)
    for key, value in users[0].meta.items():
        replacement.meta.setdefault(key, value)

    old_names = {user.name for user in users}
    for user in users:
        user.replace_all_uses_with(replacement)
        program.graph.erase_node(user)
    program.graph.erase_node(node)
    _update_output_specs(program, old_names, replacement.name)
    return True


def _rewrite_group_norm(program: Any, node: Any) -> bool:  # ruff: ignore[any-type]
    if len(node.args) < _MIN_GROUP_NORM_RANK:
        return False
    x = node.args[0]
    groups = node.args[1]
    weight = node.args[_GROUP_NORM_WEIGHT_IDX] if len(node.args) > _GROUP_NORM_WEIGHT_IDX else node.kwargs.get("weight")
    bias = node.args[_GROUP_NORM_BIAS_IDX] if len(node.args) > _GROUP_NORM_BIAS_IDX else node.kwargs.get("bias")
    eps = node.args[_GROUP_NORM_EPS_IDX] if len(node.args) > _GROUP_NORM_EPS_IDX else node.kwargs.get("eps", 1e-5)

    raw_shape = _extract_shape(node, x, None)
    if raw_shape is None:
        return False

    spatial = raw_shape[2:]
    static_spatial = [int(dim) for dim in spatial if isinstance(dim, int) and not isinstance(dim, bool)]
    hxw: object = math.prod(static_spatial) if len(static_spatial) == len(spatial) else -1
    with program.graph.inserting_before(node):
        replacement, created = _emit_decomposed_group_norm(
            graph=program.graph,
            x=x,
            weight=weight,
            bias=bias,
            batch=raw_shape[0],
            channels=raw_shape[1],
            hxw=hxw,
            groups=groups,
            eps=eps,
            raw_shape=raw_shape,
        )
    _propagate_fake_vals(created, x)
    for key, value in node.meta.items():
        replacement.meta.setdefault(key, value)

    old_name = node.name
    node.replace_all_uses_with(replacement)
    program.graph.erase_node(node)
    _update_output_specs(program, {old_name}, replacement.name)
    return True


def _extract_shape(node: Any, x: Any, user: Any) -> tuple[object, ...] | None:  # ruff: ignore[any-type]
    node_val = getattr(node, "meta", {}).get("val")
    if isinstance(node_val, (tuple, list)) and node_val:
        shape = getattr(node_val[0], "shape", None)
        if shape is not None and len(shape) >= _MIN_GROUP_NORM_RANK:
            return tuple(shape)
    elif node_val is not None:
        shape = getattr(node_val, "shape", None)
        if shape is not None and len(shape) >= _MIN_GROUP_NORM_RANK:
            return tuple(shape)
    for candidate in (x, user):
        if candidate is None:
            continue
        val = getattr(candidate, "meta", {}).get("val")
        shape = getattr(val, "shape", None)
        if shape is not None and len(shape) >= _MIN_GROUP_NORM_RANK:
            return tuple(shape)
    return None


def _resolve_dim(
    graph: Any,  # ruff: ignore[any-type]
    x: Any,  # ruff: ignore[any-type]
    value: object,
    dim_index: int | None,
    created: list[Any],
) -> object:
    import torch  # ruff: ignore[import-outside-top-level]

    if type(value) is int:
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    if hasattr(value, "op") and hasattr(value, "meta"):
        return value
    if dim_index is not None:
        size_node = graph.call_function(torch.ops.aten.sym_size.int, args=(x, dim_index))
        created.append(size_node)
        return size_node
    return -1


def _emit_decomposed_group_norm(
    *,
    graph: Any,  # ruff: ignore[any-type]
    x: Any,  # ruff: ignore[any-type]
    weight: object,
    bias: object,
    batch: object,
    channels: object,
    hxw: object,
    groups: object,
    eps: object,
    raw_shape: tuple[object, ...],
) -> tuple[Any, list[Any]]:
    import operator  # ruff: ignore[import-outside-top-level]

    import torch  # ruff: ignore[import-outside-top-level]

    created: list[Any] = []

    def emit(target: object, args: tuple[object, ...]) -> Any:  # ruff: ignore[any-type]
        created_node = graph.call_function(target, args=args)
        created.append(created_node)
        return created_node

    batch_dim = _resolve_dim(graph, x, batch, 0, created)
    channels_dim = _resolve_dim(graph, x, channels, 1, created)
    inner_dim = _resolve_dim(graph, x, hxw, None, created)
    channels_per_group: object = (
        channels_dim // groups
        if isinstance(channels_dim, int)
        and not isinstance(channels_dim, bool)
        and isinstance(groups, int)
        and not isinstance(groups, bool)
        else emit(operator.floordiv, (channels_dim, groups))
    )
    target_shape = [
        int(dim) if isinstance(dim, int) and not isinstance(dim, bool) else emit(torch.ops.aten.sym_size.int, (x, idx))
        for idx, dim in enumerate(raw_shape)
    ]

    grouped = emit(torch.ops.aten.reshape.default, (x, [batch_dim, groups, channels_per_group, inner_dim]))
    mean = emit(torch.ops.aten.mean.dim, (grouped, [2, 3], True))
    centered = emit(torch.ops.aten.sub.Tensor, (grouped, mean))
    var = emit(torch.ops.aten.mean.dim, (emit(torch.ops.aten.mul.Tensor, (centered, centered)), [2, 3], True))
    add_eps_op = torch.ops.aten.add.Tensor if hasattr(eps, "meta") else torch.ops.aten.add.Scalar
    rstd = emit(torch.ops.aten.rsqrt.default, (emit(add_eps_op, (var, eps)),))
    out = emit(torch.ops.aten.reshape.default, (emit(torch.ops.aten.mul.Tensor, (centered, rstd)), target_shape))
    out = _emit_affine(
        emit=emit,
        out=out,
        weight=weight,
        bias=bias,
        bcast_shape=[1, channels_dim, *([1] * (len(raw_shape) - _MIN_GROUP_NORM_RANK))],
    )
    return out, created


def _emit_affine(
    *,
    emit: Any,  # ruff: ignore[any-type]
    out: Any,  # ruff: ignore[any-type]
    weight: object,
    bias: object,
    bcast_shape: list[object],
) -> Any:  # ruff: ignore[any-type]
    import torch  # ruff: ignore[import-outside-top-level]

    if weight is not None:
        out = emit(torch.ops.aten.mul.Tensor, (out, emit(torch.ops.aten.reshape.default, (weight, bcast_shape))))
    if bias is not None:
        out = emit(torch.ops.aten.add.Tensor, (out, emit(torch.ops.aten.reshape.default, (bias, bcast_shape))))
    return out


def _propagate_fake_vals(nodes: Sequence[Any], reference_node: Any) -> None:  # ruff: ignore[any-type]
    ref_val = getattr(reference_node, "meta", {}).get("val")
    fake_mode = getattr(ref_val, "fake_mode", None)
    if fake_mode is None:
        return

    def resolve(arg: object) -> object:
        if hasattr(arg, "meta") and hasattr(arg, "op"):
            return arg.meta.get("val")
        if isinstance(arg, list):
            return [resolve(item) for item in arg]
        if isinstance(arg, tuple):
            return tuple(resolve(item) for item in arg)
        return arg

    with fake_mode:
        for node in nodes:
            if "val" not in node.meta and callable(node.target):
                node.meta["val"] = node.target(
                    *(resolve(arg) for arg in node.args),
                    **{key: resolve(val) for key, val in node.kwargs.items()},
                )


def _update_output_specs(program: Any, old_names: set[str], replacement_name: str) -> None:  # ruff: ignore[any-type]
    signature = getattr(program, "graph_signature", None)
    for spec in getattr(signature, "output_specs", ()):
        arg = getattr(spec, "arg", None)
        if arg is not None and getattr(arg, "name", None) in old_names:
            arg.name = replacement_name


__all__ = ["decompose_group_norm"]
