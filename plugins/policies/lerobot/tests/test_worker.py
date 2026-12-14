# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the isolated LeRobot worker module.

Training through the real worker is covered by ``library/tests/regression/test_plugin.py``.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from importlib import resources
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import openvino as ov
import pytest
import torch
from torch import nn

from physicalai_lerobot_policy_plugin import validation, worker


def _config(policy: str, reward_model: str | None = None) -> SimpleNamespace:
    reward = SimpleNamespace(type=reward_model) if reward_model else None
    return SimpleNamespace(policy=SimpleNamespace(type=policy), reward_model=reward)


@pytest.mark.parametrize(
    ("config", "error"),
    [
        (_config("act"), None),
        (_config("groot"), None),
        (_config("xvla"), None),
        (_config("../escape"), "LeRobot policy type must match"),
        (_config(""), "LeRobot policy type must match"),
        (_config("act", "reward_classifier"), "LeRobot reward model 'reward_classifier' is not supported"),
    ],
    ids=["act", "groot", "xvla", "path-traversal", "empty", "reward-model"],
)
def test_worker_validates_resolved_model_and_rejects_reward_models(
    config: SimpleNamespace,
    error: str | None,
) -> None:
    if error is None:
        worker._require_supported_training(config)
    else:
        with pytest.raises(ValueError, match=error):
            worker._require_supported_training(config)


def test_worker_warns_for_remote_code_policies_and_stays_in_sync_with_validation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert worker._REMOTE_CODE_POLICIES == validation.REMOTE_CODE_POLICIES
    with caplog.at_level(logging.WARNING, logger=worker.__name__):
        worker._require_supported_training(_config("groot"))
    assert any("unpinned remote code" in record.getMessage() for record in caplog.records)


def test_worker_staging_device_forwarding_and_isolation_boundaries(tmp_path: Path) -> None:
    with resources.as_file(resources.files("physicalai_lerobot_policy_plugin") / "enablements" / "openvino") as ov_dir:
        staged = worker._stage_openvino_enablement(tmp_path / "stage", str(ov_dir))
    assert staged is not None
    assert (Path(staged) / "physicalai_lerobot_policy_plugin" / "enablements" / "openvino" / "runtime.py").is_file()
    assert worker._requested_ov_device(["--backend.ov_device=GPU"]) == "GPU"
    assert worker._requested_ov_device(["--backend.ov_device", "NPU"]) == "NPU"

    with resources.as_file(resources.files("physicalai_lerobot_policy_plugin") / "worker.py") as path:
        code = (
            "import importlib.util, sys; "
            f"s = importlib.util.spec_from_file_location('w', {str(path)!r}); "
            "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "assert not any(k == 'physicalai' or k.startswith('physicalai.') for k in sys.modules); "
            "assert 'torch' not in sys.modules"
        )
        result = subprocess.run([sys.executable, "-P", "-c", code], capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("ema_config", "create_ema_dir", "expected_subdir"),
    [
        (SimpleNamespace(type="warmup"), True, "pretrained_model_ema"),
        (SimpleNamespace(type="warmup"), False, "pretrained_model"),
        (None, True, "pretrained_model"),
    ],
    ids=["ema-enabled-complete", "ema-enabled-missing-config", "ema-disabled"],
)
def test_worker_train_selects_ema_checkpoint_when_enabled_and_valid(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    ema_config: object,
    *,
    create_ema_dir: bool,
    expected_subdir: str,
) -> None:
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.scripts import lerobot_train

    run_dir = tmp_path / "run"
    last_dir = run_dir / "checkpoints" / "last"
    live_dir = last_dir / "pretrained_model"
    live_dir.mkdir(parents=True)
    (live_dir / "config.json").write_text('{"type": "diffusion"}', encoding="utf-8")
    if create_ema_dir:
        ema_dir = last_dir / "pretrained_model_ema"
        ema_dir.mkdir(parents=True)
        (ema_dir / "config.json").write_text('{"type": "diffusion"}', encoding="utf-8")

    monkeypatch.setattr(TrainPipelineConfig, "validate", lambda _self: None)

    def fake_main() -> None:
        cfg = SimpleNamespace(
            output_dir=run_dir,
            policy=SimpleNamespace(type="diffusion"),
            reward_model=None,
            ema=ema_config,
            steps=5,
        )
        TrainPipelineConfig.validate(cfg)  # type: ignore[arg-type]

    monkeypatch.setattr(lerobot_train, "main", fake_main)
    result = worker.train(SimpleNamespace(hosted=False), [])
    assert result == {"output_dir": str(run_dir), "checkpoint": str(last_dir / expected_subdir)}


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
    assert worker._needs_executorch_openvino_patch(["--backend.type=executorch_openvino"]) is True
    assert worker._needs_executorch_openvino_patch(["--backend.type", "executorch_openvino"]) is True
    assert worker._needs_executorch_openvino_patch(["--backend.type=openvino"]) is False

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
        assert (staged_root / pkg_name / "__init__.py").is_file()
        assert (staged_root / pkg_name / "_worker.py").is_file()
        assert (staged_root / pkg_name / "_groupnorm.py").is_file()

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

    result = worker.export(["--backend.type=executorch_openvino", f"--output_dir={out_bundle}"])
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

    # Restore holds even if lerobot_export.export raises.
    def failing_export(_args: list[str]) -> Path:
        assert _FakeExecuTorchOpenVINOConfig.compile is not original_compile
        msg = "boom"
        raise RuntimeError(msg)

    lerobot_export_mod.export = failing_export  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="boom"):
        worker.export(["--backend.type=executorch_openvino", f"--output_dir={out_bundle}"])
    assert _FakeExecuTorchOpenVINOConfig.compile is original_compile


def test_worker_staged_executorch_openvino_patch_loads_in_subprocess(tmp_path: Path) -> None:
    pkg_name = worker._stage_executorch_openvino_patch(tmp_path)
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
        f"importlib.import_module({pkg_name!r}); "
        "assert ExecuTorchOpenVINOConfig.compile is not orig; "
        f"assert getattr(ExecuTorchOpenVINOConfig.compile, {worker._PATCH_MARKER!r}, False); "
        "assert 'torch' not in sys.modules"
    )
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    result = subprocess.run([sys.executable, "-P", "-c", code], env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
