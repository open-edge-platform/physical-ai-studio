# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Zero-cost lazy Runtime adapter registration and pre-#507 reset callback shim.

Importing this package must never eagerly load ``.native``, ``.openvino``, ``..envs``,
``physicalai.isolate``, ``physicalai.engine``, or ``torch``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from physicalai.inference.adapters.registry import RuntimeAdapterRegistry
    from physicalai.inference.callbacks.base import Callback

    class StarVLAResetCallback(Callback):
        """No-op compatibility callback for pre-#507 StarVLA manifests."""


def register(registry: RuntimeAdapterRegistry) -> None:
    """Install the lazy Runtime adapter entry points for StarVLA."""
    registry.register_lazy_module(
        "starvla",
        "physicalai_starvla_policy_plugin.runtime.native",
        extensions=(".starvla",),
    )
    registry.register_lazy_module(
        "starvla_openvino",
        "physicalai_starvla_policy_plugin.runtime.openvino",
        extensions=(".starvla_ov",),
    )


def __getattr__(name: str) -> Any:  # ruff: ignore[any-type]  # PEP 562 lazy attribute hook.
    if name == "StarVLAResetCallback":
        from physicalai.inference.callbacks.base import Callback  # ruff: ignore[import-outside-top-level]

        class _StarVLAResetCallback(Callback):
            """No-op compatibility callback for pre-#507 StarVLA manifests."""

            # InferenceModel.reset() calls adapter.reset() directly since physicalai#507; keep as no-op.

        _StarVLAResetCallback.__name__ = "StarVLAResetCallback"
        _StarVLAResetCallback.__qualname__ = "StarVLAResetCallback"
        globals()["StarVLAResetCallback"] = _StarVLAResetCallback
        return _StarVLAResetCallback
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


__all__ = ["StarVLAResetCallback", "register"]
