# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Locked worker environment and entrypoint for FLUX 3 Action."""

from __future__ import annotations

from importlib import resources  # nosemgrep  # Python 3.10+ only.

from physicalai.isolate import BundledProject, Environment, SyncProfile

_PACKAGE = resources.files("physicalai_flux3_policy_plugin")
WORKER_FILE = _PACKAGE / "worker.py"

# Upstream publishes CUDA 12.8 Torch only, and NATTEN wheels are built per Torch/CUDA pair.
ENV = Environment(
    source=BundledProject(_PACKAGE / "envs" / "default"),
    profiles={"cu128": SyncProfile(python="3.12")},
    name="default",
    owner="flux3",
    package="flux-action",
    distribution="physicalai-flux3-policy-plugin",
)

__all__ = ["ENV", "WORKER_FILE"]
