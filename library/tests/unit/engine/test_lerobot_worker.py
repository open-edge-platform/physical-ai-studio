# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The LeRobot worker re-checks the policy allowlist on the config LeRobot resolved.

The host cannot read every input, such as a config file's ``policy.path``; the worker checks what
LeRobot will train after ``validate()``. Training through the real worker is covered by
``tests/regression/test_plugin.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("physicalai_lerobot_policy_plugin", reason="needs the lerobot extra: uv sync --extra lerobot")

from physicalai_lerobot_policy_plugin import _worker, policy_support


def _config(policy: str, reward_model: str | None = None) -> SimpleNamespace:
    reward = SimpleNamespace(type=reward_model) if reward_model else None
    return SimpleNamespace(policy=SimpleNamespace(type=policy), reward_model=reward)


def test_worker_allowlist_matches_the_plugin() -> None:
    assert _worker._SUPPORTED_POLICY_TYPES == policy_support.SUPPORTED_POLICY_TYPES


@pytest.mark.parametrize(
    ("config", "error"),
    [
        (_config("act"), None),
        (_config("groot"), "LeRobot policy 'groot' is not supported"),
        (_config("act", "reward_classifier"), "LeRobot reward model 'reward_classifier' is not supported"),
    ],
    ids=["supported", "policy", "reward-model"],
)
def test_worker_rejects_an_unsupported_resolved_model(config: SimpleNamespace, error: str | None) -> None:
    if error is None:
        _worker._require_supported_training(config)
    else:
        with pytest.raises(ValueError, match=error):
            _worker._require_supported_training(config)
