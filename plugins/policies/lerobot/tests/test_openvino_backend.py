# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the LeRobot OpenVINO FX GroupNorm decomposition and normalizations."""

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
    from collections.abc import Callable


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
