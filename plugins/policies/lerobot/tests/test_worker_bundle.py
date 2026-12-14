# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the isolated LeRobot Tier 2 bundle worker module."""

from __future__ import annotations

import subprocess
import sys
from importlib import resources

import pytest

from physicalai_lerobot_policy_plugin.worker.bundle import BundlePolicy


def test_worker_bundle_isolation_boundaries() -> None:
    with resources.as_file(resources.files("physicalai_lerobot_policy_plugin") / "worker" / "bundle.py") as path:
        code = (
            "import importlib.util, sys; "
            f"s = importlib.util.spec_from_file_location('w', {str(path)!r}); "
            "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "assert not any(k == 'physicalai' or k.startswith('physicalai.') for k in sys.modules); "
            "assert 'torch' not in sys.modules; "
            "assert 'lerobot' not in sys.modules; "
            "assert 'numpy' not in sys.modules"
        )
        result = subprocess.run([sys.executable, "-P", "-c", code], capture_output=True, text=True, check=False)
        assert result.returncode == 0, result.stderr


def test_bundle_policy_guards_unloaded_calls_and_invalid_action_steps() -> None:
    policy = BundlePolicy()
    with pytest.raises(RuntimeError, match="Call load\\(\\) first"):
        policy.predict_chunk({})
    with pytest.raises(RuntimeError, match="Call load\\(\\) first"):
        policy.get_action({})
    with pytest.raises(RuntimeError, match="Call load\\(\\) first"):
        policy.reset()
    for bad_steps in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            policy.load("/tmp/unused", n_action_steps=bad_steps)  # type: ignore[arg-type]
