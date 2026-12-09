# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lazy Runtime adapter registration for native LeRobot policies."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from physicalai.inference.adapters.registry import RuntimeAdapterRegistry

_NATIVE_ADAPTER_MODULE = f"{__name__}.native"


def register(registry: RuntimeAdapterRegistry) -> None:
    """Register the LeRobot native Runtime adapter without importing heavy dependencies.

    Args:
        registry: Runtime's inference-adapter registry.
    """
    registry.register_lazy_module(
        "lerobot",
        _NATIVE_ADAPTER_MODULE,
        extensions=(".lerobot",),
    )


def __getattr__(name: str) -> object:
    """Lazily resolve ``LeRobotResetCallback`` for manifests created before ``runtime/`` split.

    Returns:
        The lazily imported legacy attribute.

    Raises:
        AttributeError: If *name* is not a supported legacy export.
    """
    if name == "LeRobotResetCallback":
        from .native import LeRobotResetCallback  # ruff: ignore[import-outside-top-level]

        return LeRobotResetCallback
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


__all__ = ["register"]
