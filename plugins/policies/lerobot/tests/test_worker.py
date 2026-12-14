# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the isolated LeRobot worker module.

Training through the real worker is covered by ``library/tests/regression/test_plugin.py``.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from importlib import resources
from pathlib import Path
from types import SimpleNamespace

import pytest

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
