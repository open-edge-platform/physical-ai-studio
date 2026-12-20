# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Direct OpenVINO IR compiler backend (``.xml`` + ``.bin``) for ``lerobot-export``."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from lerobot.export.configs import ExportBackendConfig

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from torch import Tensor, nn
    from torch.export import ExportedProgram
    from torch.fx import Graph


@ExportBackendConfig.register_subclass("openvino")
@dataclass
class OpenVINOConfig(ExportBackendConfig):
    """Compile each traced policy part directly to portable OpenVINO IR (``.xml`` + ``.bin``).

    Tracing runs on CPU and emits hardware-portable OpenVINO IR that can be compiled at runtime
    for Intel CPU, iGPU, dGPU, NPU, or ``AUTO``.
    """

    runtime: ClassVar[str] = "openvino"
    file_suffix: ClassVar[str] = ".xml"
    device: ClassVar[str] = "cpu"
    runtime_imports: ClassVar[tuple[str, ...]] = (
        "openvino",
        "physicalai_lerobot_policy_plugin.enablements.openvino.runtime",
    )
    runtime_modules: ClassVar[tuple[str, ...]] = ("openvino",)
    packages: ClassVar[tuple[str, ...]] = ("openvino", "nncf")
    quantizations: ClassVar[tuple[str, ...]] = ("fp16", "int8", "int4")

    ov_device: str = "CPU"
    compression: str | None = None

    def quantized(
        self,
        module: nn.Module,
        example_inputs: tuple[Tensor, ...],
        mode: str,
    ) -> contextlib.AbstractContextManager[None]:
        """Record the requested NNCF/FP16 compression mode for the compile step.

        Weight-only compression (``fp16``, ``int8``, ``int4``) operates directly on the
        converted OpenVINO IR in :meth:`compile`, so tracing runs unmodified.

        Returns:
            A no-op context manager around tracing.

        Raises:
            ValueError: If *mode* is not in :attr:`quantizations`.
        """
        del module, example_inputs
        if mode not in self.quantizations:
            offered = ", ".join(self.quantizations)
            msg = f"Unsupported OpenVINO quantization mode {mode!r}; expected one of: {offered}."
            raise ValueError(msg)
        self.compression = mode
        return contextlib.nullcontext()

    def compile(self, program: ExportedProgram, path: Path) -> Path:
        """Convert *program* to OpenVINO IR, optionally compress weights, and save ``.xml`` + ``.bin``.

        Returns:
            Path to the companion ``.bin`` weights file.
        """
        import openvino as ov  # ruff: ignore[import-outside-top-level]

        # Decompose high-level ATen ops and normalize PyTorch-only idioms before OpenVINO conversion.
        program = program.run_decompositions()
        _normalize_for_openvino(program)
        ov_model = ov.convert_model(program, extension=_openvino_extensions())
        _freeze_static_input_shapes(ov_model, program)

        if self.compression in {"int8", "int4"}:
            import nncf  # ruff: ignore[import-outside-top-level]

            if self.compression == "int8":
                ov_model = nncf.compress_weights(ov_model, mode=nncf.CompressWeightsMode.INT8_SYM)
            else:
                ov_model = nncf.compress_weights(
                    ov_model,
                    mode=nncf.CompressWeightsMode.INT4_ASYM,
                    group_size=128,
                    advanced_parameters=nncf.AdvancedCompressionParameters(
                        group_size_fallback_mode=nncf.GroupSizeFallbackMode.ADJUST,
                    ),
                )

        compress_to_fp16 = self.compression == "fp16"
        ov.save_model(ov_model, str(path), compress_to_fp16=compress_to_fp16)
        return path.with_suffix(".bin")

    def run(self, path: Path, data: Path | None, inputs: Sequence[Tensor]) -> tuple[Tensor, ...]:
        """Run a compiled OpenVINO IR part on PyTorch tensors for per-part parity checking.

        Returns:
            Output tensors returned by OpenVINO converted back to PyTorch tensors.
        """
        del data
        import numpy as np  # ruff: ignore[import-outside-top-level]
        import openvino as ov  # ruff: ignore[import-outside-top-level]
        import torch  # ruff: ignore[import-outside-top-level]

        core = ov.Core()
        compiled = core.compile_model(str(path), self.ov_device)
        np_inputs: list[np.ndarray] = []
        for tensor, port in zip(inputs, compiled.inputs, strict=True):
            host = tensor.detach().cpu()
            if host.dtype == torch.bfloat16:
                host = host.to(torch.float32)
            array = np.ascontiguousarray(host.numpy())
            expected_dtype = port.get_element_type().to_dtype()
            if array.dtype != expected_dtype:
                array = array.astype(expected_dtype, copy=False)
            np_inputs.append(array)

        results = compiled(np_inputs)
        return tuple(torch.from_numpy(np.array(results[output], copy=True)) for output in compiled.outputs)


def _openvino_extensions() -> list[object]:
    """Return PyTorch frontend ConversionExtensions for ops missing in OpenVINO 2026.4.

    - ``aten._upsample_bilinear2d_aa.default`` -> OpenVINO ``Interpolate(mode="bilinear_pillow")``
    - ``aten._upsample_bicubic2d_aa.default`` -> OpenVINO ``Interpolate(mode="bicubic_pillow")``
    """
    import numpy as np  # ruff: ignore[import-outside-top-level]
    import openvino as ov  # ruff: ignore[import-outside-top-level]
    import openvino.opset11 as ops  # ruff: ignore[import-outside-top-level]
    from openvino.frontend.pytorch import ConversionExtension  # ruff: ignore[import-outside-top-level]

    def _make_aa_upsample(op_name: str, mode: str) -> ConversionExtension:
        def _convert(context: object) -> object:
            x = context.get_input(0)  # type: ignore[attr-defined]
            sizes = ops.convert(context.get_input(1), ov.Type.i64)  # type: ignore[attr-defined]
            axes = ops.constant(np.array([2, 3], dtype=np.int64))
            return ops.interpolate(
                x,
                sizes,
                axes=axes,
                mode=mode,
                shape_calculation_mode="sizes",
                coordinate_transformation_mode="half_pixel",
                antialias=False,
            ).outputs()

        return ConversionExtension(op_name, _convert)

    return [
        _make_aa_upsample("aten._upsample_bilinear2d_aa.default", "bilinear_pillow"),
        _make_aa_upsample("aten._upsample_bicubic2d_aa.default", "bicubic_pillow"),
    ]


_CUMSUM_POSITIONAL_DTYPE_INDEX = 2


def _normalize_for_openvino(program: ExportedProgram) -> None:
    """Normalize PyTorch FX idioms not directly accepted by OpenVINO's PyTorch frontend.

    - ``aten.native_group_norm.default`` -> explicit ``reshape -> mean -> sub/mul/add/rsqrt``
      (work around OpenVINO CPU Snippets ``GroupNormalization`` residual SIGSEGV, ``CVS-201816``).
    - ``aten.cumsum.default`` on ``bool`` or narrow integers without explicit ``dtype`` -> insert
      ``aten._to_copy.default(..., dtype=torch.int64)`` (match PyTorch promotion rules missing in OV).
    - ``aten.empty_permuted.default`` -> ``aten.empty.memory_format`` (stride layout is irrelevant to IR).
    - ``aten.trunc.default(x)`` -> ``where(x >= 0, floor(x), ceil(x))`` (missing translator in OV frontend).
    - Drop 1-D empty ``(0,)`` tensors from ``aten.cat.default`` (PyTorch treats them as no-ops even when
      their rank differs from the concatenation axis, which OpenVINO's Concat shape validation rejects).
    """
    import torch  # ruff: ignore[import-outside-top-level]

    from ._groupnorm import decompose_group_norm  # ruff: ignore[import-outside-top-level]

    # TODO(samet-akcay): #1578 (CVS-201816) drop once OV CPU Snippets fixes GroupNorm.  # ruff: ignore[line-contains-todo]
    decompose_group_norm(program)
    graph = program.graph
    # TODO(samet-akcay): #1618 drop once OV promotes bool/narrow-int cumsum inputs to int64.  # ruff: ignore[line-contains-todo]
    changed = _promote_cumsum_inputs(graph)
    for node in list(graph.nodes):
        if node.op != "call_function":
            continue
        if node.target is torch.ops.aten.empty_permuted.default:
            # Signature: empty_permuted(size, physical_layout, *, dtype=..., layout=..., device=..., pin_memory=...)
            size = node.args[0]
            with graph.inserting_before(node):
                replacement = graph.call_function(
                    torch.ops.aten.empty.memory_format,
                    args=(size,),
                    kwargs=dict(node.kwargs),
                )
                replacement.meta = dict(node.meta)
            node.replace_all_uses_with(replacement)
            graph.erase_node(node)
            changed = True
        elif node.target is torch.ops.aten.trunc.default:
            x = node.args[0]
            with graph.inserting_before(node):
                ge_zero = graph.call_function(torch.ops.aten.ge.Scalar, args=(x, 0))
                floored = graph.call_function(torch.ops.aten.floor.default, args=(x,))
                ceiled = graph.call_function(torch.ops.aten.ceil.default, args=(x,))
                replacement = graph.call_function(torch.ops.aten.where.self, args=(ge_zero, floored, ceiled))
                replacement.meta = dict(node.meta)
            node.replace_all_uses_with(replacement)
            graph.erase_node(node)
            changed = True
        elif node.target is torch.ops.aten.cat.default and node.args and isinstance(node.args[0], (list, tuple)):
            tensors = list(node.args[0])
            kept = [t for t in tensors if not _is_1d_empty_tensor(t)]
            if len(kept) != len(tensors) and kept:
                if len(kept) == 1:
                    node.replace_all_uses_with(kept[0])
                    graph.erase_node(node)
                else:
                    new_args = (kept, *node.args[1:])
                    node.args = new_args
                changed = True
    if changed:
        graph.eliminate_dead_code()
        program.graph_module.recompile()


# TODO(samet-akcay): #1618 drop once OV promotes bool/narrow-int cumsum inputs to int64.  # ruff: ignore[line-contains-todo]
def _promote_cumsum_inputs(graph: Graph) -> bool:
    """Promote ``bool`` and narrow integer ``aten.cumsum.default`` inputs to ``torch.int64``.

    Returns:
        ``True`` if at least one ``aten.cumsum.default`` node was rewritten.
    """
    import torch  # ruff: ignore[import-outside-top-level]

    to_copy_op = torch.ops.aten._to_copy.default  # ruff: ignore[private-member-access]
    narrow_int_dtypes = frozenset({torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32})
    changed = False
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target is not torch.ops.aten.cumsum.default or not node.args:
            continue
        explicit_dtype = node.kwargs.get("dtype")
        if explicit_dtype is None and len(node.args) > _CUMSUM_POSITIONAL_DTYPE_INDEX:
            explicit_dtype = node.args[_CUMSUM_POSITIONAL_DTYPE_INDEX]
        if explicit_dtype is not None:
            continue
        x = node.args[0]
        x_meta = getattr(x, "meta", None)
        x_val = x_meta.get("val") if isinstance(x_meta, dict) else None
        if getattr(x_val, "dtype", None) not in narrow_int_dtypes:
            continue
        with graph.inserting_before(node):
            cast = graph.call_function(
                to_copy_op,
                args=(x,),
                kwargs={"dtype": torch.int64},
            )
            fake_mode = getattr(x_val, "fake_mode", None)
            if fake_mode is not None:
                with fake_mode:
                    cast.meta["val"] = to_copy_op(x_val, dtype=torch.int64)
            elif x_val is not None and hasattr(x_val, "to"):
                cast.meta["val"] = x_val.to(torch.int64)
        node.args = (cast, *node.args[1:])
        if "dtype" in node.kwargs and node.kwargs["dtype"] is None:
            node.kwargs = {key: value for key, value in node.kwargs.items() if key != "dtype"}
        changed = True
    return changed


def _freeze_static_input_shapes(ov_model: object, program: ExportedProgram) -> None:
    """Propagate concrete static input dimensions from *program* onto *ov_model*.

    ``ov.convert_model(ExportedProgram)`` currently leaves ``Parameter`` inputs fully
    dynamic (``[?,?,...]``) even when every dimension in ``program`` is a concrete
    ``int``. Freezing static dimensions prevents OpenVINO Intel GPU ``ProgramBuilder``
    dynamic-shape failures and avoids dynamic-shape GPU kernel numerical divergence,
    while preserving any explicit ``torch.SymInt`` dynamic dimensions.
    """
    import openvino as ov  # ruff: ignore[import-outside-top-level]

    # OpenVINO 2026.5 Intel Arc GPU static-shape bf16 MatMul kernels diverge from CPU
    # (e.g. SmolVLA SigLIP vision encoder); keep bf16 IRs on the dynamic-shape path.
    if any(out.get_element_type() == ov.Type.bf16 for op in ov_model.get_ordered_ops() for out in op.outputs()):  # type: ignore[attr-defined]
        return

    user_input_names = list(program.graph_signature.user_inputs)
    placeholders = {
        node.name: node for node in program.graph.nodes if node.op == "placeholder" and node.name in user_input_names
    }
    ordered_nodes = [placeholders[name] for name in user_input_names if name in placeholders]
    ov_inputs = list(ov_model.inputs)  # type: ignore[attr-defined]
    if len(ordered_nodes) != len(ov_inputs):
        return

    new_shapes: dict[object, object] = {}
    changed = False
    for ov_input, node in zip(ov_inputs, ordered_nodes, strict=True):
        val = node.meta.get("val") if isinstance(node.meta, dict) else None
        shape = getattr(val, "shape", None)
        if shape is None or len(shape) != len(ov_input.partial_shape):
            continue
        dims = [ov.Dimension(dim) if type(dim) is int else ov.Dimension.dynamic() for dim in shape]
        target = ov.PartialShape(dims)
        if target != ov_input.partial_shape:
            new_shapes[ov_input] = target
            changed = True
    if changed:
        ov_model.reshape(new_shapes)  # type: ignore[attr-defined]


def _is_1d_empty_tensor(node: object) -> bool:
    meta = getattr(node, "meta", None)
    if not isinstance(meta, dict):
        return False
    val = meta.get("val")
    shape = getattr(val, "shape", None)
    return shape is not None and len(shape) == 1 and shape[0] == 0
