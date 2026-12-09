# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lazy Runtime adapter registration for FLUX 3 Action packages."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from physicalai.inference.adapters.registry import RuntimeAdapterRegistry

_ADAPTER_MODULE = f"{__name__}.adapter"


def register(registry: RuntimeAdapterRegistry) -> None:
    """Register the FLUX 3 Runtime adapter lazily without importing worker/inference modules.

    Args:
        registry: Runtime's inference-adapter registry.
    """
    registry.register_lazy_module("flux3", _ADAPTER_MODULE, extensions=(".flux3",))


__all__ = ["register"]
