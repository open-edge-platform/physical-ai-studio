# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PhysicalAI trainer."""

from importlib.metadata import version

import physicalai.devices.xpu  # noqa: F401 - ensure xpu device is registered if available

from .callbacks import (
    DeviceMemoryUtilization,
    IterationTimer,
    ProgressReportingCallback,
    RolloutVideoRecorderCallback,
    SnapFlowPhaseCallback,
)
from .trainer import Trainer

PhysicalAIEngine = Trainer

__version__ = version("physicalai-train")

__all__ = [
    "DeviceMemoryUtilization",
    "IterationTimer",
    "PhysicalAIEngine",
    "ProgressReportingCallback",
    "RolloutVideoRecorderCallback",
    "SnapFlowPhaseCallback",
    "Trainer",
    "__version__",
]
