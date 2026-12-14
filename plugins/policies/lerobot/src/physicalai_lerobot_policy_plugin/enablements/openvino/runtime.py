# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Torch-free OpenVINO runtime plugin for ``lerobot.bundle``."""

from __future__ import annotations

import os
from itertools import starmap
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

_CHECK_DEVICE_ENV = "PHYSICALAI_LEROBOT_OV_CHECK_DEVICE"
_DEVICE = os.environ.get(_CHECK_DEVICE_ENV, "CPU").strip() or "CPU"
_CACHE_DIR: str | None = None
_CORE: Any = None


def _get_core() -> Any:  # ruff: ignore[any-type]
    global _CORE  # ruff: ignore[global-statement]
    if _CORE is None:
        import openvino as ov  # ruff: ignore[import-outside-top-level]

        _CORE = ov.Core()
    if _CACHE_DIR:
        _CORE.set_property({"CACHE_DIR": _CACHE_DIR})
    return _CORE


def configure(options: Mapping[str, Mapping[str, bool | int | str]]) -> None:
    """Apply OpenVINO runtime options (``device``, ``cache_dir``) before loading programs."""
    global _DEVICE, _CACHE_DIR  # ruff: ignore[global-statement]
    ov_options = options.get("openvino")
    if not ov_options:
        return
    device = ov_options.get("device")
    if isinstance(device, str) and device.strip():
        _DEVICE = device.strip()
    cache_dir = ov_options.get("cache_dir")
    if isinstance(cache_dir, str) and cache_dir.strip():
        _CACHE_DIR = cache_dir.strip()


class OpenVINOProgram:
    """One OpenVINO IR program (``.xml`` + ``.bin``) implementing ``lerobot.bundle.runtime.Program``."""

    def __init__(self, path: Path, data: Path | None = None) -> None:
        """Compile the OpenVINO IR model at *path* for the configured device."""
        del data
        core = _get_core()
        self._compiled = core.compile_model(str(path), _DEVICE)
        self._input_dtypes = [port.get_element_type().to_dtype() for port in self._compiled.inputs]
        self._outputs = list(self._compiled.outputs)

    def __call__(self, *inputs: object) -> tuple[np.ndarray, ...]:
        """Execute the compiled OpenVINO model on positional NumPy-compatible inputs.

        Returns:
            Tuple of copied NumPy output arrays.
        """
        prepared = list(starmap(self._coerce, enumerate(inputs)))
        results = self._compiled(prepared)
        return tuple(np.array(results[output], copy=True) for output in self._outputs)

    def place(self, index: int, value: np.ndarray) -> np.ndarray:
        """Prepare *value* as a C-contiguous NumPy array matching input *index*'s dtype.

        Returns:
            C-contiguous NumPy array cast to the input port's expected dtype.
        """
        return self._coerce(index, value)

    @staticmethod
    def to_numpy(value: object) -> np.ndarray:
        """Return *value* as a host NumPy array.

        Returns:
            NumPy array view or conversion of *value*.
        """
        return np.asarray(value)

    def _coerce(self, index: int, value: object) -> np.ndarray:
        array = np.asarray(value)
        expected = self._input_dtypes[index]
        if array.dtype != expected:
            array = array.astype(expected, copy=False)
        return np.require(array, requirements="C")


def _register() -> None:
    from lerobot.bundle.runtime import RUNTIMES, Runtime, register_runtime  # ruff: ignore[import-outside-top-level]

    if "openvino" not in RUNTIMES:
        register_runtime("openvino", Runtime(load=OpenVINOProgram, configure=configure))


_register()
