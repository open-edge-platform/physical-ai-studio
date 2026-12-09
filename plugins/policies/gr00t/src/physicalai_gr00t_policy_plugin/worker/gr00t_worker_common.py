# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Worker-only helpers shared by GR00T's isolated training, export, and inference processes.

Runs inside GR00T's pinned Python 3.10/3.12 worker environments with only
standard-library imports at top level and zero ``physicalai`` imports.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

_AUTO_MODULES = (
    "transformers.models.auto.configuration_auto",
    "transformers.models.auto.auto_factory",
    "transformers.models.auto.tokenization_auto",
    "transformers.models.auto.processing_auto",
    "transformers.models.auto.image_processing_auto",
    "transformers.models.auto.feature_extraction_auto",
    "transformers.models.auto.video_processing_auto",
)


def guard_remote_code() -> None:
    """Block ``transformers`` remote-code execution.

    Fails closed: an upstream rename of ``get_class_from_dynamic_module`` raises
    :class:`AttributeError` instead of silently disabling the guard.
    """
    dynamic: Any = importlib.import_module("transformers.dynamic_module_utils")
    original = dynamic.get_class_from_dynamic_module

    for name in _AUTO_MODULES:
        try:
            importlib.import_module(name)  # nosemgrep  # Fixed Transformers auto-module names.
        except ImportError:
            continue

    def guarded(class_reference: str, *_args: Any, **_kwargs: Any) -> Any:  # ruff: ignore[any-type]
        msg = f"Loading Python code ({class_reference!r}) from a model repository is disabled by Physical AI."
        raise RuntimeError(msg)

    dynamic.get_class_from_dynamic_module = guarded
    # Transformers modules import the function by name, so rebind their copies too.
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict):
            continue
        mod_name = str(namespace.get("__name__", ""))
        if mod_name != "transformers" and not mod_name.startswith("transformers."):
            continue
        if namespace.get("get_class_from_dynamic_module") is original:
            namespace["get_class_from_dynamic_module"] = guarded


def project_dir(ctx: Any) -> Path:  # ruff: ignore[any-type]  # Isolate WorkerContext.
    """Return the Isaac-GR00T checkout of this worker's environment.

    Returns:
        The checkout directory.

    Raises:
        RuntimeError: If the worker was started without a project.
    """
    if ctx.project is None:
        msg = "PHYSICALAI_WORKER_PROJECT must name the Isaac-GR00T checkout of this environment."
        raise RuntimeError(msg)
    return Path(ctx.project)


__all__ = ["guard_remote_code", "project_dir"]
