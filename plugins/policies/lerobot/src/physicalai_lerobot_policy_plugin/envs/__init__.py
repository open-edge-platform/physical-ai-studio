# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Isolated worker environment declarations for the LeRobot plugin.

Uses only ``physicalai.isolate`` so Runtime-only installations (without
``physicalai-train``) can inspect and reuse environment definitions alongside
Studio training jobs.
"""

from __future__ import annotations

from importlib import resources  # nosemgrep  # Python 3.10+ only.

from physicalai.isolate import BundledProject, Environment, SyncProfile

PLUGIN_DISTRIBUTION = "physicalai-lerobot-policy-plugin"
PLUGIN_ROOT = resources.files("physicalai_lerobot_policy_plugin")
ENVS_ROOT = resources.files(__package__)
WORKER_FILE = PLUGIN_ROOT / "worker.py"

_TRAINING_ACCELERATOR_EXTRAS = {"cpu": "cpu", "cuda": "cu132", "xpu": "xpu"}

TRAIN_ENV = Environment(
    source=BundledProject(ENVS_ROOT / "train"),
    profiles={accelerator: SyncProfile(extras=(extra,)) for accelerator, extra in _TRAINING_ACCELERATOR_EXTRAS.items()},
    name="train",
    owner="lerobot",
    package="lerobot",
    version_spec=">=0.7,<0.8",
    distribution=PLUGIN_DISTRIBUTION,
)

__all__ = [
    "ENVS_ROOT",
    "PLUGIN_DISTRIBUTION",
    "PLUGIN_ROOT",
    "TRAIN_ENV",
    "WORKER_FILE",
]
