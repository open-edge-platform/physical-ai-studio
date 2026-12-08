# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lazy Runtime adapter registration for GR00T packages."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from physicalai.inference.adapters.registry import RuntimeAdapterRegistry
    from physicalai.inference.callbacks.base import Callback

    class Gr00tResetCallback(Callback):
        """No-op compatibility callback for pre-#507 GR00T manifests."""


_RUNTIME_ADAPTER_MODULE = "physicalai_gr00t_policy_plugin.runtime.adapter"


def register(registry: RuntimeAdapterRegistry) -> None:
    """Register the GR00T Runtime adapter lazily without importing adapter or envs code.

    Args:
        registry: Runtime's inference-adapter registry.
    """
    registry.register_lazy_module("gr00t", _RUNTIME_ADAPTER_MODULE, extensions=(".gr00t",))


def __getattr__(name: str) -> Any:  # ruff: ignore[any-type]  # PEP 562 module attribute lookup.
    """Lazily construct compatibility symbols without importing ``physicalai.inference`` at package import time.

    Args:
        name: Attribute name being resolved on this module.

    Returns:
        The requested module attribute.

    Raises:
        AttributeError: If *name* is not a public attribute of this module.
    """
    if name == "Gr00tResetCallback":
        from physicalai.inference.callbacks.base import (  # ruff: ignore[import-outside-top-level]  # Avoid circular import when runtime submodules load before physicalai.inference.
            Callback,
        )

        class _Gr00tResetCallback(Callback):
            """No-op compatibility callback for pre-#507 GR00T manifests."""

            # InferenceModel.reset() calls adapter.reset() directly since physicalai#507;
            # keep as no-op to avoid double-reset.

        _Gr00tResetCallback.__name__ = "Gr00tResetCallback"
        _Gr00tResetCallback.__qualname__ = "Gr00tResetCallback"
        _Gr00tResetCallback.__module__ = __name__
        globals()["Gr00tResetCallback"] = _Gr00tResetCallback
        return _Gr00tResetCallback
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


__all__ = ["Gr00tResetCallback", "register"]
