# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the isolated LeRobot export worker module."""

from __future__ import annotations

import os
import subprocess
import sys
from importlib import resources
from pathlib import Path
from types import ModuleType

import numpy as np
import openvino as ov
import pytest
import torch
from torch import nn

from physicalai_lerobot_policy_plugin.envs import OPENVINO_ENABLEMENT_DIR
from physicalai_lerobot_policy_plugin.worker import export as worker_export


def test_worker_staging_device_forwarding_and_isolation_boundaries(tmp_path: Path) -> None:
    with resources.as_file(OPENVINO_ENABLEMENT_DIR) as ov_dir:
        staged = worker_export._stage_openvino_enablement(tmp_path / "stage", str(ov_dir))
    assert staged is not None
    assert (Path(staged) / "physicalai_lerobot_policy_plugin" / "enablements" / "openvino" / "runtime.py").is_file()
    assert worker_export._requested_ov_device(["--backend.ov_device=GPU"]) == "GPU"
    assert worker_export._requested_ov_device(["--backend.ov_device", "NPU"]) == "NPU"

    with resources.as_file(resources.files("physicalai_lerobot_policy_plugin") / "worker" / "export.py") as path:
        code = (
            "import importlib.util, sys; "
            f"s = importlib.util.spec_from_file_location('w', {str(path)!r}); "
            "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "assert not any(k == 'physicalai' or k.startswith('physicalai.') for k in sys.modules); "
            "assert 'torch' not in sys.modules; "
            "assert 'lerobot' not in sys.modules"
        )
        result = subprocess.run([sys.executable, "-P", "-c", code], capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stderr


class _TinyConvGroupNorm(nn.Module):
    def __init__(self, *, affine: bool = True) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.gn = nn.GroupNorm(4, 8, affine=affine)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.gn(self.conv(x)))


def test_worker_export_wraps_and_restores_executorch_openvino_compile(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    assert worker_export._needs_executorch_openvino_patch(["--backend.type=executorch_openvino"]) is True
    assert worker_export._needs_executorch_openvino_patch(["--backend.type", "executorch_openvino"]) is True
    assert worker_export._needs_executorch_openvino_patch(["--backend.type=openvino"]) is False

    observed_programs: list[object] = []

    class _FakeExecuTorchOpenVINOConfig:
        def compile(self, program: object, path: Path) -> None:
            del path
            observed_programs.append(program)

    original_compile = _FakeExecuTorchOpenVINOConfig.compile

    lerobot_pkg = sys.modules.get("lerobot") or ModuleType("lerobot")
    scripts_mod = ModuleType("lerobot.scripts")
    lerobot_export_mod = ModuleType("lerobot.scripts.lerobot_export")
    utils_mod = ModuleType("lerobot.utils")
    export_pkg = ModuleType("lerobot.export")
    backends_pkg = ModuleType("lerobot.export.backends")
    et_ov_mod = ModuleType("lerobot.export.backends.executorch_openvino")
    et_ov_mod.ExecuTorchOpenVINOConfig = _FakeExecuTorchOpenVINOConfig  # type: ignore[attr-defined]
    utils_mod.init_logging = lambda: None  # type: ignore[attr-defined]

    model = _TinyConvGroupNorm(affine=True).eval()
    sample = torch.randn(2, 3, 10, 10)
    with torch.no_grad():
        ep_pre_decomp = torch.export.export(model, (sample,), strict=False).run_decompositions({})
        ep_post_decomp = torch.export.export(model, (sample,), strict=False).run_decompositions()

    out_bundle = tmp_path / "bundle_out"
    seen_args: list[list[str]] = []

    def fake_export(args: list[str]) -> Path:
        seen_args.append(list(args))
        assert _FakeExecuTorchOpenVINOConfig.compile is not original_compile
        plugin_flag = next(a for a in args if a.startswith("--backend.groupnorm_discover_packages_path="))
        pkg_name = plugin_flag.split("=", 1)[1]
        staged_root = Path(os.environ["PYTHONPATH"].split(os.pathsep)[0])
        staged_files = {p.name for p in (staged_root / pkg_name).iterdir() if p.name != "__pycache__"}
        assert staged_files == {"__init__.py", "_groupnorm.py"}
        assert not (staged_root / "physicalai_lerobot_policy_plugin").exists()

        cfg = _FakeExecuTorchOpenVINOConfig()
        cfg.compile(ep_pre_decomp, tmp_path / "encoder.pte")
        cfg.compile(ep_post_decomp, tmp_path / "step.pte")
        return out_bundle

    lerobot_export_mod.export = fake_export  # type: ignore[attr-defined]
    scripts_mod.lerobot_export = lerobot_export_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lerobot", lerobot_pkg)
    monkeypatch.setitem(sys.modules, "lerobot.scripts", scripts_mod)
    monkeypatch.setitem(sys.modules, "lerobot.scripts.lerobot_export", lerobot_export_mod)
    monkeypatch.setitem(sys.modules, "lerobot.utils", utils_mod)
    monkeypatch.setitem(sys.modules, "lerobot.export", export_pkg)
    monkeypatch.setitem(sys.modules, "lerobot.export.backends", backends_pkg)
    monkeypatch.setitem(sys.modules, "lerobot.export.backends.executorch_openvino", et_ov_mod)

    with resources.as_file(OPENVINO_ENABLEMENT_DIR) as ov_dir:
        result = worker_export.export(
            ["--backend.type=executorch_openvino", f"--output_dir={out_bundle}"],
            openvino_enablement_dir=str(ov_dir),
        )
    assert result == {"output_dir": str(out_bundle), "checkpoint": str(out_bundle)}
    assert _FakeExecuTorchOpenVINOConfig.compile is original_compile
    assert len(observed_programs) == 2

    with torch.no_grad():
        expected = model(sample).numpy()
    for compiled_program in observed_programs:
        nodes = list(compiled_program.graph.nodes)  # type: ignore[attr-defined]
        assert not any(
            n.op == "call_function"
            and n.target in {torch.ops.aten.group_norm.default, torch.ops.aten.native_group_norm.default}
            for n in nodes
        )
        compiled_program.validate()  # type: ignore[attr-defined]
        ov_model = ov.convert_model(compiled_program)
        assert all(op.get_type_name() != "GroupNormalization" for op in ov_model.get_ops())
        cm = ov.Core().compile_model(ov_model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
        ov_out = cm([sample.numpy()])[cm.outputs[0]]
        np.testing.assert_allclose(ov_out, expected, atol=1e-5, rtol=1e-5)

    # Restore holds even if lerobot_export.export raises, and repeated in-process export re-patches cleanly.
    def failing_export(_args: list[str]) -> Path:
        assert _FakeExecuTorchOpenVINOConfig.compile is not original_compile
        msg = "boom"
        raise RuntimeError(msg)

    lerobot_export_mod.export = failing_export  # type: ignore[attr-defined]
    with resources.as_file(OPENVINO_ENABLEMENT_DIR) as ov_dir, pytest.raises(RuntimeError, match="boom"):
        worker_export.export(
            ["--backend.type=executorch_openvino", f"--output_dir={out_bundle}"],
            openvino_enablement_dir=str(ov_dir),
        )
    assert _FakeExecuTorchOpenVINOConfig.compile is original_compile

    # Missing enablement directory fails explicitly for executorch_openvino.
    with pytest.raises(ValueError, match="OpenVINO enablement directory is required"):
        worker_export.export(["--backend.type=executorch_openvino", f"--output_dir={out_bundle}"])


def test_worker_staged_executorch_openvino_patch_loads_in_subprocess(tmp_path: Path) -> None:
    with resources.as_file(OPENVINO_ENABLEMENT_DIR) as ov_dir:
        pkg_name = worker_export._stage_executorch_openvino_patch(tmp_path, str(ov_dir))
    staged_files = {p.name for p in (tmp_path / pkg_name).iterdir()}
    assert staged_files == {"__init__.py", "_groupnorm.py"}

    code = (
        "import importlib, sys, types; "
        "lerobot = types.ModuleType('lerobot'); "
        "export = types.ModuleType('lerobot.export'); "
        "backends = types.ModuleType('lerobot.export.backends'); "
        "et_ov = types.ModuleType('lerobot.export.backends.executorch_openvino'); "
        "orig = lambda self, program, path: 'orig'; "
        "ExecuTorchOpenVINOConfig = type('ExecuTorchOpenVINOConfig', (), {'compile': orig}); "
        "et_ov.ExecuTorchOpenVINOConfig = ExecuTorchOpenVINOConfig; "
        "sys.modules.update({'lerobot': lerobot, 'lerobot.export': export, "
        "'lerobot.export.backends': backends, 'lerobot.export.backends.executorch_openvino': et_ov}); "
        f"mod = importlib.import_module({pkg_name!r}); "
        "wrapped = ExecuTorchOpenVINOConfig.compile; "
        "assert wrapped is not orig; "
        f"assert getattr(wrapped, {worker_export._PATCH_MARKER!r}, False); "
        "mod.install(); "
        "assert ExecuTorchOpenVINOConfig.compile is wrapped; "
        "assert 'torch' not in sys.modules"
    )
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    result = subprocess.run([sys.executable, "-P", "-c", code], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
