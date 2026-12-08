# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lightweight shared types for framework engines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from physicalai.isolate import Environment

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


class TrainingCancelledError(RuntimeError):
    """Raised when a training hook requests cancellation."""

    def __init__(self, step: int | None = None) -> None:
        self.step = step
        detail = f" after step {step}" if step is not None else ""
        super().__init__(f"Training cancelled{detail}.")


class TrainHooks(Protocol):
    """Progress and cancellation hooks shared by all native trainers."""

    def on_step(self, step: int, total: int | None, metrics: Mapping[str, float]) -> None:
        """Report one completed optimization step."""

    def should_stop(self) -> bool:
        """Return whether the current training run should stop."""


@dataclass(frozen=True)
class Run:
    """Result of a native framework training invocation."""

    framework: str
    output_dir: Path | None
    checkpoint: Path | None


@dataclass(frozen=True)
class Capabilities:
    """Validated training and export capabilities for one policy."""

    training_accelerators: tuple[str, ...] = ()
    export_formats: tuple[str, ...] = ()
    enablements: tuple[str, ...] = ()


@dataclass(frozen=True)
class Enablement:
    """Validated capabilities that an engine adds beyond its stock framework.

    An enablement that needs different framework code or dependencies declares
    its own :class:`~physicalai.isolate.Environment` in ``env``; for example, an
    upstream checkout with a verified downstream patch series. Capabilities are
    listed only after they pass validation. A ``"*"`` key in ``provides`` applies
    to every policy reported by the engine.

    Attributes:
        name: Enablement identifier, unique within its engine.
        provides: Per-policy operations and formats, such as ``{"act": {"export": ("openvino",)}}``.
        upstream: Human-readable reference of the code providing the capability.
        env: Environment providing the capability, if it differs from the engine's.
    """

    name: str
    provides: Mapping[str, Mapping[str, tuple[str, ...]]] = field(default_factory=dict)
    upstream: str | None = None
    env: Environment | None = None


__all__ = [
    "Capabilities",
    "Enablement",
    "Environment",
    "Run",
    "TrainHooks",
    "TrainingCancelledError",
]
