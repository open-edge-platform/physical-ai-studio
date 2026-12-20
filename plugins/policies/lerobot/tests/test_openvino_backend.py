# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the LeRobot OpenVINO FX GroupNorm, CumSum, and graph normalizations."""

from __future__ import annotations

import importlib.util
import operator
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

import numpy as np
import openvino as ov
import pytest
import torch
from torch import nn

from physicalai_lerobot_policy_plugin.enablements.openvino import _groupnorm

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


def _load_backend_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import ``enablements/openvino/backend.py`` even when ``lerobot.export`` is not installed.

    Returns:
        Imported ``enablements.openvino.backend`` module.
    """
    if importlib.util.find_spec("lerobot.export") is None:
        lerobot_pkg = sys.modules.get("lerobot") or ModuleType("lerobot")
        export_pkg = ModuleType("lerobot.export")
        configs_mod = ModuleType("lerobot.export.configs")

        class _StubExportBackendConfig:
            @classmethod
            def register_subclass(cls, _name: str) -> Callable[[type], type]:
                def _decorator(sub: type) -> type:
                    return sub

                return _decorator

        configs_mod.ExportBackendConfig = _StubExportBackendConfig  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "lerobot", lerobot_pkg)
        monkeypatch.setitem(sys.modules, "lerobot.export", export_pkg)
        monkeypatch.setitem(sys.modules, "lerobot.export.configs", configs_mod)

    mod_name = "physicalai_lerobot_policy_plugin.enablements.openvino.backend"
    monkeypatch.delitem(sys.modules, mod_name, raising=False)
    backend_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "physicalai_lerobot_policy_plugin"
        / "enablements"
        / "openvino"
        / "backend.py"
    )
    spec = importlib.util.spec_from_file_location(mod_name, backend_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, mod_name, module)
    spec.loader.exec_module(module)
    return module


class _ConvGroupNormReLU(nn.Module):
    def __init__(self, *, affine: bool, num_groups: int = 4, channels: int = 8) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, channels, kernel_size=3, padding=1)
        self.gn = nn.GroupNorm(num_groups, channels, affine=affine)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.gn(self.conv(x)))


class _PureGroupNorm(nn.Module):
    def __init__(self, *, affine: bool, num_groups: int = 4, channels: int = 8) -> None:
        super().__init__()
        self.gn = nn.GroupNorm(num_groups, channels, affine=affine)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gn(x)


def _assert_openvino_cpu_parity(
    backend: ModuleType,
    program: Any,
    model: nn.Module,
    sample: torch.Tensor,
    *,
    atol: float = 1e-5,
) -> None:
    group_norm_ops = {torch.ops.aten.group_norm.default, torch.ops.aten.native_group_norm.default}
    assert not any(node.op == "call_function" and node.target in group_norm_ops for node in program.graph.nodes)
    program.validate()
    ov_model = ov.convert_model(program, extension=backend._openvino_extensions())
    assert all(op.get_type_name() != "GroupNormalization" for op in ov_model.get_ops())

    compiled = ov.Core().compile_model(ov_model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    ov_out = compiled([sample.detach().cpu().numpy()])[compiled.outputs[0]]
    with torch.no_grad():
        expected = model(sample).detach().cpu().numpy()
    np.testing.assert_allclose(ov_out, expected, atol=atol, rtol=atol)


@pytest.mark.parametrize("affine", [True, False], ids=["affine", "non-affine"])
def test_normalize_for_openvino_conv_gn_relu_matches_pytorch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    affine: bool,
) -> None:
    backend = _load_backend_module(monkeypatch)
    torch.manual_seed(0)
    model = _ConvGroupNormReLU(affine=affine).eval()
    sample = torch.randn(2, 3, 12, 12)

    with torch.no_grad():
        program = torch.export.export(model, (sample,), strict=False).run_decompositions()
    assert any(
        node.op == "call_function" and node.target is torch.ops.aten.native_group_norm.default
        for node in program.graph.nodes
    )

    backend._normalize_for_openvino(program)
    _assert_openvino_cpu_parity(backend, program, model, sample)


@pytest.mark.parametrize("pre_decomp", [True, False], ids=["aten.group_norm", "aten.native_group_norm"])
def test_decompose_group_norm_handles_both_aten_forms(
    monkeypatch: pytest.MonkeyPatch,
    *,
    pre_decomp: bool,
) -> None:
    backend = _load_backend_module(monkeypatch)
    torch.manual_seed(3)
    model = _ConvGroupNormReLU(affine=True).eval()
    sample = torch.randn(2, 3, 10, 10)

    with torch.no_grad():
        program = torch.export.export(model, (sample,), strict=False)
        program = program.run_decompositions({}) if pre_decomp else program.run_decompositions()

    assert _groupnorm.decompose_group_norm(program) is True
    _assert_openvino_cpu_parity(backend, program, model, sample)


@pytest.mark.parametrize(
    ("shape", "affine"),
    [
        ((2, 8), True),
        ((2, 8, 5), False),
        ((2, 8, 4, 4), True),
        ((2, 8, 4, 4), False),
    ],
    ids=["2d-affine", "3d-non-affine", "4d-affine", "4d-non-affine"],
)
def test_normalize_for_openvino_handles_direct_group_norm_output_ranks(
    monkeypatch: pytest.MonkeyPatch,
    shape: tuple[int, ...],
    *,
    affine: bool,
) -> None:
    backend = _load_backend_module(monkeypatch)
    torch.manual_seed(1)
    model = _PureGroupNorm(affine=affine).eval()
    sample = torch.randn(*shape)

    with torch.no_grad():
        program = torch.export.export(model, (sample,), strict=False).run_decompositions()

    backend._normalize_for_openvino(program)
    _assert_openvino_cpu_parity(backend, program, model, sample)


def test_decompose_group_norm_supports_dynamic_shapes(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = _load_backend_module(monkeypatch)
    torch.manual_seed(2)
    model = _ConvGroupNormReLU(affine=True).eval()
    sample = torch.randn(2, 3, 12, 12)
    batch_dim = torch.export.Dim("batch", min=1, max=8)
    height_dim = torch.export.Dim("height", min=4, max=32)

    with torch.no_grad():
        program = torch.export.export(
            model,
            (sample,),
            dynamic_shapes={"x": {0: batch_dim, 2: height_dim}},
            strict=False,
        ).run_decompositions()

    assert _groupnorm.decompose_group_norm(program) is True
    program.validate()
    ov_model = ov.convert_model(program, extension=backend._openvino_extensions())
    assert all(op.get_type_name() != "GroupNormalization" for op in ov_model.get_ops())
    compiled = ov.Core().compile_model(ov_model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})

    for runtime_shape in [(1, 3, 6, 12), (3, 3, 20, 12)]:
        test_x = torch.randn(*runtime_shape)
        ov_out = compiled([test_x.numpy()])[compiled.outputs[0]]
        with torch.no_grad():
            expected = model(test_x).numpy()
        np.testing.assert_allclose(ov_out, expected, atol=1e-5, rtol=1e-5)


def test_decompose_group_norm_leaves_multi_output_nodes_untouched() -> None:
    model = _ConvGroupNormReLU(affine=True).eval()
    sample = torch.randn(2, 3, 8, 8)
    with torch.no_grad():
        program = torch.export.export(model, (sample,), strict=False).run_decompositions()

    gn_node = next(
        node
        for node in program.graph.nodes
        if node.op == "call_function" and node.target is torch.ops.aten.native_group_norm.default
    )
    # Attach a secondary getitem(gn, 1) consumer (mean output) as in multi-output/training graphs.
    with program.graph.inserting_after(gn_node):
        extra = program.graph.call_function(operator.getitem, args=(gn_node, 1))
    out_node = next(node for node in program.graph.nodes if node.op == "output")
    out_node.args = ((*out_node.args[0], extra),)

    assert _groupnorm.decompose_group_norm(program) is False
    assert any(
        node.op == "call_function" and node.target is torch.ops.aten.native_group_norm.default
        for node in program.graph.nodes
    )


class _FnModule(nn.Module):
    def __init__(self, fn: Callable[..., Any], *children: nn.Module) -> None:
        super().__init__()
        self._fn, self._children = fn, nn.ModuleList(children)

    def forward(self, *args: torch.Tensor) -> Any:
        return self._fn(*args)


def _run_ov_cumsum(
    backend: ModuleType,
    fn: Callable[..., Any],
    args: tuple[torch.Tensor, ...],
    *,
    dynamic_shapes: tuple[Any, ...] | None = None,
    force_none_kwarg: bool = False,
    expect_promoted: bool = True,
    runtime_cases: Sequence[tuple[torch.Tensor, ...]] = (),
) -> None:
    model = _FnModule(fn).eval()
    with torch.no_grad():
        program = torch.export.export(model, args, dynamic_shapes=dynamic_shapes, strict=False).run_decompositions()
    if force_none_kwarg:
        for n in program.graph.nodes:
            if n.op == "call_function" and n.target is torch.ops.aten.cumsum.default:
                n.kwargs = {"dtype": None}
    else:
        assert backend._promote_cumsum_inputs(program.graph) is expect_promoted

    backend._normalize_for_openvino(program)
    assert backend._promote_cumsum_inputs(program.graph) is False  # idempotent
    calls = [n for n in program.graph.nodes if n.op == "call_function"]
    to_copies = [n for n in calls if n.target is torch.ops.aten._to_copy.default]
    assert bool(to_copies) is expect_promoted
    if expect_promoted:
        cumsums = [n for n in calls if n.target is torch.ops.aten.cumsum.default]
        assert cumsums and all(n.args[0] in to_copies and n.args[0].kwargs.get("dtype") is torch.int64 for n in cumsums)
    program.validate()

    ov_model = ov.convert_model(program, extension=backend._openvino_extensions())
    if expect_promoted:
        ov_cs = [op for op in ov_model.get_ops() if op.get_type_name() == "CumSum"]
        assert ov_cs and all(
            op.input(0).get_element_type() == ov.Type.i64 and op.output(0).get_element_type() == ov.Type.i64
            for op in ov_cs
        )

    compiled = ov.Core().compile_model(ov_model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    for case in (args, *runtime_cases):
        results = compiled([t.numpy() for t in case])
        with torch.no_grad():
            expected = model(*case)
        expected_tuple = expected if isinstance(expected, tuple) else (expected,)
        for port, pt in zip(compiled.outputs, expected_tuple, strict=True):
            ov_arr, pt_arr = results[port], pt.numpy()
            assert ov_arr.dtype == pt_arr.dtype
            if np.issubdtype(pt_arr.dtype, np.floating):
                np.testing.assert_allclose(ov_arr, pt_arr, atol=1e-5, rtol=1e-5)
            else:
                np.testing.assert_array_equal(ov_arr, pt_arr)


@pytest.mark.parametrize(
    ("in_dtype", "length"),
    [(torch.bool, 576), (torch.uint8, 576), (torch.int8, 576), (torch.int16, 32800), (torch.int32, 576)],
    ids=["bool", "uint8", "int8", "int16", "int32"],
)
def test_normalize_for_openvino_promotes_narrow_integer_cumsum_inputs(
    monkeypatch: pytest.MonkeyPatch, in_dtype: torch.dtype, length: int
) -> None:
    backend = _load_backend_module(monkeypatch)
    sample = torch.ones((1, length), dtype=in_dtype)
    if in_dtype is torch.bool:
        seq_dim = torch.export.Dim("seq", min=1, max=1024)
        mixed = sample.clone()
        mixed[0, [12, 255, 300]] = False
        _run_ov_cumsum(
            backend,
            lambda x: torch.cumsum(x, dim=1) - 1,
            (sample,),
            dynamic_shapes=(({1: seq_dim},),),
            runtime_cases=((torch.ones((1, 32), dtype=torch.bool),), (mixed,)),
        )
        _run_ov_cumsum(backend, lambda x: torch.cumsum(x, dim=1), (sample,), force_none_kwarg=True)
    else:
        _run_ov_cumsum(backend, lambda x: torch.cumsum(x, dim=1), (sample,))


def test_normalize_for_openvino_preserves_explicit_cumsum_dtype_and_wide_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = _load_backend_module(monkeypatch)
    args = tuple(torch.ones((1, 576), dtype=dt) for dt in (torch.bool, torch.uint8, torch.int64, torch.float32))
    _run_ov_cumsum(
        backend,
        lambda b, u8, i64, f32: (
            torch.cumsum(b, 1, dtype=torch.int32),
            torch.cumsum(u8, 1, dtype=torch.float32),
            torch.cumsum(i64, 1),
            torch.cumsum(f32, 1),
        ),
        args,
        expect_promoted=False,
    )


def test_openvino_config_compile_and_run_end_to_end_with_cumsum_and_groupnorm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backend = _load_backend_module(monkeypatch)
    torch.manual_seed(4)
    conv_gn = _ConvGroupNormReLU(affine=True).eval()
    model = _FnModule(lambda img, msk: (conv_gn(img), torch.cumsum(msk, dim=1) - 1), conv_gn).eval()
    image, mask = torch.randn(2, 3, 12, 12), torch.ones((1, 576), dtype=torch.bool)
    with torch.no_grad():
        program = torch.export.export(model, (image, mask), strict=False)
        expected_feat, expected_pos = model(image, mask)

    xml_path = tmp_path / "part.xml"
    cfg = backend.OpenVINOConfig(ov_device="CPU")
    assert cfg.compile(program, xml_path).is_file() and xml_path.is_file()

    ov_model = ov.Core().read_model(str(xml_path))
    assert all(op.get_type_name() != "GroupNormalization" for op in ov_model.get_ops())
    ov_cs = [op for op in ov_model.get_ops() if op.get_type_name() == "CumSum"]
    assert len(ov_cs) == 1 and ov_cs[0].input(0).get_element_type() == ov.Type.i64

    compiled = ov.Core().compile_model(ov_model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    ov_res = compiled([image.numpy(), mask.numpy()])
    np.testing.assert_allclose(ov_res[compiled.outputs[0]], expected_feat.numpy(), atol=1e-4, rtol=1e-4)
    np.testing.assert_array_equal(ov_res[compiled.outputs[1]], expected_pos.numpy())

    run_feat, run_pos = cfg.run(xml_path, None, (image, mask))
    assert run_pos.dtype == torch.int64 and torch.equal(run_pos, expected_pos)
    assert run_feat.shape == expected_feat.shape and torch.isfinite(run_feat).all()
    assert torch.allclose(run_feat, expected_feat, atol=5e-2, rtol=5e-2)


def test_openvino_backend_and_groupnorm_have_no_top_level_heavy_imports() -> None:
    openvino_dir = (
        Path(__file__).resolve().parents[1] / "src" / "physicalai_lerobot_policy_plugin" / "enablements" / "openvino"
    )
    code = (
        "import importlib.util, sys, types; "
        f"sg = importlib.util.spec_from_file_location('g', {str(openvino_dir / '_groupnorm.py')!r}); "
        "mg = importlib.util.module_from_spec(sg); sys.modules['g'] = mg; sg.loader.exec_module(mg); "
        "assert not ({'torch', 'lerobot', 'openvino', 'nncf', 'numpy'} & set(sys.modules)); "
        "sys.modules.setdefault('lerobot', types.ModuleType('lerobot')); "
        "sys.modules.setdefault('lerobot.export', types.ModuleType('lerobot.export')); "
        "cfg = types.ModuleType('lerobot.export.configs'); "
        "cfg.ExportBackendConfig = type('ExportBackendConfig', (), "
        "{'register_subclass': classmethod(lambda cls, name: (lambda sub: sub))}); "
        "sys.modules['lerobot.export.configs'] = cfg; "
        f"sb = importlib.util.spec_from_file_location('b', {str(openvino_dir / 'backend.py')!r}); "
        "mb = importlib.util.module_from_spec(sb); sys.modules['b'] = mb; sb.loader.exec_module(mb); "
        "assert not ({'torch', 'openvino', 'nncf', 'numpy'} & set(sys.modules))"
    )
    result = subprocess.run([sys.executable, "-P", "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_freeze_static_input_shapes_freezes_fp32_and_preserves_dynamic_and_bf16(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    backend = _load_backend_module(monkeypatch)
    cfg = backend.OpenVINOConfig()

    # 1. Pure fp32 static export -> static OpenVINO IR inputs.
    static_mod = _FnModule(lambda x: x + 1.0).eval()
    with torch.no_grad():
        static_prog = torch.export.export(static_mod, (torch.randn(2, 4),), strict=False)
    static_xml = tmp_path / "static.xml"
    cfg.compile(static_prog, static_xml)
    static_ov = ov.Core().read_model(str(static_xml))
    assert not static_ov.is_dynamic()
    assert list(static_ov.inputs[0].shape) == [2, 4]

    # 2. Explicit dynamic_shapes dim -> preserved as dynamic while static dims freeze.
    batch_dim = torch.export.Dim("batch", min=1, max=8)
    with torch.no_grad():
        dyn_prog = torch.export.export(
            static_mod, (torch.randn(2, 4),), dynamic_shapes={"args": ({0: batch_dim},)}, strict=False
        )
    dyn_xml = tmp_path / "dyn.xml"
    cfg.compile(dyn_prog, dyn_xml)
    dyn_ov = ov.Core().read_model(str(dyn_xml))
    assert dyn_ov.inputs[0].partial_shape[0].is_dynamic
    assert dyn_ov.inputs[0].partial_shape[1] == ov.Dimension(4)

    # 3. bf16 IR -> left unreshaped to avoid Intel Arc GPU static-shape bf16 MatMul divergence.
    bf16_mod = _FnModule(lambda x: (x.to(torch.bfloat16) + 1.0).to(torch.float32)).eval()
    with torch.no_grad():
        bf16_prog = torch.export.export(bf16_mod, (torch.randn(2, 4),), strict=False)
    bf16_xml = tmp_path / "bf16.xml"
    cfg.compile(bf16_prog, bf16_xml)
    bf16_ov = ov.Core().read_model(str(bf16_xml))
    assert bf16_ov.is_dynamic()
