# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Isolated worker environment declarations for the LeRobot plugin.

Uses only ``physicalai.isolate`` so Runtime-only installations (without
``physicalai-train``) can prepare and launch the Tier 2 export/ExecuTorch
environment alongside Studio training and export jobs.

``envs/train/`` (PyPI ``lerobot`` 0.7) and ``envs/export/`` (temporary
``lerobot-export`` fork) stay separate only while they pin different
``lerobot`` versions; once ``lerobot-export`` ships upstream, both collapse
into one environment selected via ``SyncProfile(extras=...)``.
"""

from __future__ import annotations

from importlib import resources  # nosemgrep  # Python 3.10+ only.

from physicalai.isolate import BundledProject, Environment, SyncProfile

PLUGIN_DISTRIBUTION = "physicalai-lerobot-policy-plugin"
PLUGIN_ROOT = resources.files("physicalai_lerobot_policy_plugin")
ENVS_ROOT = resources.files(__package__)
LEROBOT_EXPORT_UPSTREAM_REV = "8f00284b59d0257868719f7083e99d5e9a856128"
LEROBOT_EXPORT_UPSTREAM_REF = f"https://github.com/n3puiol/lerobot@{LEROBOT_EXPORT_UPSTREAM_REV}"

WORKER_DIR = PLUGIN_ROOT / "worker"
TRAIN_WORKER = WORKER_DIR / "train.py"
EXPORT_WORKER = WORKER_DIR / "export.py"
BUNDLE_WORKER = WORKER_DIR / "bundle.py"
OPENVINO_ENABLEMENT_DIR = PLUGIN_ROOT / "enablements" / "openvino"

_TRAINING_ACCELERATOR_EXTRAS = {"cpu": "cpu", "cuda": "cu132", "xpu": "xpu"}

TRAIN_ENV = Environment(
    source=BundledProject(ENVS_ROOT / "train"),
    profiles={accelerator: SyncProfile(extras=(extra,)) for accelerator, extra in _TRAINING_ACCELERATOR_EXTRAS.items()},
    name="train",
    owner="lerobot",
    package="lerobot",
    # 0.7.1 added `trackio.push_to_hub`, which every new run sets.
    version_spec=">=0.7.1,<0.8",
    distribution=PLUGIN_DISTRIBUTION,
)

EXPORT_ENV = Environment(
    source=BundledProject(ENVS_ROOT / "export"),
    profiles={"cpu": SyncProfile(extras=("cpu",))},
    name="export",
    owner="lerobot",
    package="lerobot",
    version_spec=">=0.7,<0.8",
    distribution=PLUGIN_DISTRIBUTION,
)

__all__ = [
    "BUNDLE_WORKER",
    "ENVS_ROOT",
    "EXPORT_ENV",
    "EXPORT_WORKER",
    "LEROBOT_EXPORT_UPSTREAM_REF",
    "LEROBOT_EXPORT_UPSTREAM_REV",
    "OPENVINO_ENABLEMENT_DIR",
    "PLUGIN_DISTRIBUTION",
    "PLUGIN_ROOT",
    "TRAIN_ENV",
    "TRAIN_WORKER",
    "WORKER_DIR",
]
