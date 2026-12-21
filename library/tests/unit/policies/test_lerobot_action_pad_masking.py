# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""End-of-episode action padding through the LeRobot-wrapped Pi0 / Pi0.5 path.

Studio trains the ``pi0`` and ``pi05`` LeRobot aliases by delegating the loss to
LeRobot's own ``PI0Policy.forward`` / ``PI05Policy.forward``. LeRobot clamps
action-chunk queries at episode boundaries and flags the clamped steps as
``action_is_pad``; those steps must not contribute to the training loss
(see issue #1089, fixed upstream in huggingface/lerobot#5106 and
huggingface/lerobot#5108, released in LeRobot v0.7.1).

This test runs Studio's real ``LeRobotPolicy.forward`` (Observation ->
``FormatConverter`` -> LeRobot policy) on top of LeRobot's real
``forward``, with the network replaced by fixed per-element losses, so no
model weights are needed.
"""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch
from torch import Tensor

pytest.importorskip("lerobot", reason="LeRobot not installed")

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.pi0.modeling_pi0 import PI0Policy
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

from physicalai.data import Observation
from physicalai.policies.lerobot.policy import LeRobotPolicy

if TYPE_CHECKING:
    from collections.abc import Callable

BATCH, CHUNK, ACTION_DIM, MAX_ACTION_DIM = 2, 4, 2, 3


def _losses() -> Tensor:
    """Per-element loss ``t + 1`` at step ``t``; the padded action dimension (100) is truncated by LeRobot."""
    losses = torch.arange(1, CHUNK + 1, dtype=torch.float32).view(1, CHUNK, 1)
    losses = losses.expand(BATCH, CHUNK, MAX_ACTION_DIM).clone()
    losses[..., ACTION_DIM:] = 100.0
    return losses


def _lerobot_harness(policy_cls: type[PI0Policy | PI05Policy], losses: Tensor) -> Callable[[dict], tuple]:
    """LeRobot's real ``forward``, bound to a stand-in ``self`` whose model returns fixed losses."""
    harness = SimpleNamespace(
        config=SimpleNamespace(
            output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(ACTION_DIM,))},
            rtc_training_max_delay=0,
        ),
        model=SimpleNamespace(
            sample_noise=lambda shape, device: torch.zeros(shape, device=device),
            sample_time=lambda batch_size, device: torch.zeros(batch_size, device=device),
            forward=lambda *_args, **_kwargs: losses,
        ),
        _preprocess_images=lambda _batch: ([], []),
        _prepare_memory_states=lambda _batch: (None, None),
        prepare_state=lambda _batch: torch.zeros(BATCH, 1),
        prepare_action=lambda batch: batch[ACTION],
    )
    return partial(policy_cls.forward, harness)


def _wrapper(policy_cls: type[PI0Policy | PI05Policy], losses: Tensor) -> SimpleNamespace:
    """Stand-in ``self`` for Studio's ``LeRobotPolicy.forward`` in training mode."""
    return SimpleNamespace(
        training=True,
        _preprocessor=lambda batch: batch,
        lerobot_policy=_lerobot_harness(policy_cls, losses),
    )


def _observation(action_is_pad: Tensor) -> Observation:
    """Studio ``Observation`` as produced by the data pipeline, with padding in ``extra``."""
    return Observation(
        action=torch.zeros(BATCH, CHUNK, MAX_ACTION_DIM),
        extra={
            "action_is_pad": action_is_pad,
            OBS_LANGUAGE_TOKENS: torch.zeros(BATCH, 1, dtype=torch.long),
            OBS_LANGUAGE_ATTENTION_MASK: torch.ones(BATCH, 1, dtype=torch.bool),
        },
    )


def _tail_padded() -> Tensor:
    """Sample 0 has its last two steps padded; sample 1 has none."""
    action_is_pad = torch.zeros(BATCH, CHUNK, dtype=torch.bool)
    action_is_pad[0, CHUNK // 2 :] = True
    return action_is_pad


@pytest.mark.parametrize("policy_cls", [PI0Policy, PI05Policy], ids=["pi0", "pi05"])
def test_padded_steps_are_excluded_from_the_loss(policy_cls: type[PI0Policy | PI05Policy]) -> None:
    """Only valid steps count: sample 0 steps [1, 2] + sample 1 steps [1..4], over ACTION_DIM dims."""
    loss, _ = LeRobotPolicy.forward(_wrapper(policy_cls, _losses()), _observation(_tail_padded()))
    torch.testing.assert_close(loss, torch.tensor(26.0 / 12.0))
