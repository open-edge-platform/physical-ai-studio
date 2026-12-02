# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

# This module extends ``physicalai.inference.adapters`` module and corresponding
# namespace according to PEP 420. ``__init__.py`` is missing intentionally.
# ruff: noqa: INP001

"""ExecuTorch runtime adapter for inference."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

import numpy as np
from physicalai.inference.adapters.base import RuntimeAdapter
from physicalai.inference.adapters.registry import adapter_registry

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)


@adapter_registry.register("executorch", extensions=(".pte",))
class ExecuTorchAdapter(RuntimeAdapter):
    """Runtime adapter for ExecuTorch .pte model inference.

    This adapter loads and runs models exported for ExecuTorch runtime using
    the `.pte` format. Input and output names are read from constant methods
    embedded in the program, falling back to colocated `manifest.json` for
    artifacts exported before those methods existed. Inference expects NumPy array
    inputs, orders them, and normalizes their dtypes and memory layout for
    ExecuTorch's `method.execute(...)` API.

    Examples:
        >>> adapter = ExecuTorchAdapter()
        >>> adapter.load(Path("model.pte"))
        >>> outputs = adapter.predict({"state": state_array})
    """

    def __init__(self, device: str = "cpu", **kwargs: Any) -> None:  # noqa: ANN401
        """Initialize ExecuTorchAdapter.

        Args:
            device: Device hint for inference runtime configuration.
            **kwargs: Additional backend-specific adapter options.
        """
        super().__init__(device, **kwargs)
        self._program: Any = None
        self._method: Any = None
        self._input_names: list[str] = []
        self._output_names: list[str] = []
        self._input_dtypes: list[np.dtype[Any] | None] = []

    def load(self, model_path: Path) -> None:
        """Load .pte model and its input/output names.

        Args:
            model_path: Path to the ExecuTorch `.pte` model file.

        Raises:
            FileNotFoundError: If the model path does not exist.
            ImportError: If the `executorch` package is not installed.
            RuntimeError: If program or method loading fails.
        """
        if not model_path.exists():
            msg = f"Model file not found: {model_path}"
            raise FileNotFoundError(msg)

        try:
            from executorch.runtime import Runtime  # noqa: PLC0415
        except ImportError as exc:
            msg = "executorch package required for ExecuTorchAdapter. Install with: uv pip install executorch"
            raise ImportError(msg) from exc

        try:
            runtime = Runtime.get()
            self._program = runtime.load_program(model_path)
            self._method = self._program.load_method("forward")
        except (RuntimeError, OSError) as exc:
            msg = f"Failed to load ExecuTorch program from {model_path}: {exc}"
            raise RuntimeError(msg) from exc

        # set_inputs() requires an exact dtype match; cache expected dtypes.
        self._input_dtypes = self._read_input_dtypes()

        input_names = self._read_embedded_names("input_names")
        output_names = self._read_embedded_names("output_names")
        if input_names is not None and output_names is not None:
            self._input_names = input_names
            self._output_names = output_names
            return

        manifest_path = model_path.parent / "manifest.json"
        manifest_input_names: list[str] = []
        manifest_output_names: list[str] = []
        if manifest_path.exists():
            try:
                with manifest_path.open("r", encoding="utf-8") as handle:
                    manifest = json.load(handle) or {}

                manifest_input_names = [str(name) for name in manifest.get("input_names", [])]
                manifest_output_names = [str(name) for name in manifest.get("output_names", [])]
            except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
                logger.warning("Failed to read manifest from %s: %s", manifest_path, exc)

        self._input_names = input_names if input_names is not None else manifest_input_names
        self._output_names = output_names if output_names is not None else manifest_output_names

    def _read_embedded_names(self, method_name: str) -> list[str] | None:
        """Read names stored as an ExecuTorch constant method.

        Args:
            method_name: Constant method name in the program.

        Returns:
            Stored names, or ``None`` if the program was exported without them.

        Raises:
            ValueError: If the method does not return a list of strings.
        """
        if method_name not in self._program.method_names:
            return None

        names = self._program.load_method(method_name).execute([])
        if not isinstance(names, (list, tuple)) or not all(isinstance(name, str) for name in names):
            msg = f"ExecuTorch method {method_name!r} must return a list of strings"
            raise ValueError(msg)
        return list(names)

    def _read_input_dtypes(self) -> list[np.dtype[Any] | None]:
        """Read expected dtype per ``forward`` input.

        Returns:
            Expected dtype per input; ``None`` for non-tensor/unknown inputs. Empty if unavailable.
        """
        dtypes: list[np.dtype[Any] | None] = []
        try:
            meta = self._method.metadata
            num_inputs = meta.num_inputs
            if callable(num_inputs):
                num_inputs = num_inputs()
            if not isinstance(num_inputs, int):
                logger.warning("Could not read ExecuTorch input dtypes: input count must be an integer")
                return []
            for i in range(num_inputs):
                try:
                    dtypes.append(np.dtype(meta.input_tensor_meta(i).dtype_name()))
                except (RuntimeError, IndexError):
                    dtypes.append(None)  # non-tensor input
                except (TypeError, ValueError) as exc:
                    logger.warning("Could not read NumPy dtype for ExecuTorch input %d: %s", i, exc)
                    dtypes.append(None)
        except (AttributeError, RuntimeError, TypeError) as exc:
            logger.warning("Could not read ExecuTorch input dtypes: %s", exc)
            return []
        return dtypes

    def _cast_input_dtypes(self, ordered_inputs: list[np.ndarray]) -> list[np.ndarray]:
        """Cast each array to its expected dtype (``set_inputs()`` needs an exact match).

        Returns:
            Inputs with arrays cast to their expected dtypes.
        """
        if not self._input_dtypes:
            return ordered_inputs

        cast_inputs: list[np.ndarray] = []
        for i, value in enumerate(ordered_inputs):
            expected = self._input_dtypes[i] if i < len(self._input_dtypes) else None
            if expected is not None and value.dtype != expected:
                cast_inputs.append(value.astype(expected, copy=False))
            else:
                cast_inputs.append(value)
        return cast_inputs

    def predict(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run inference.

        Args:
            inputs: Mapping of input names to numpy arrays.

        Returns:
            Mapping of output names to numpy arrays.

        Raises:
            RuntimeError: If model has not been loaded.
            ValueError: If required named inputs are missing.
        """
        if self._method is None:
            msg = "Model not loaded. Call load() first."
            raise RuntimeError(msg)

        if self._input_names:
            missing_inputs = [name for name in self._input_names if name not in inputs]
            if missing_inputs:
                msg = f"Missing required inputs: {missing_inputs}. Expected: {self._input_names}"
                raise ValueError(msg)
            ordered_inputs = [inputs[name] for name in self._input_names]
        else:
            ordered_inputs = list(inputs.values())

        ordered_inputs = self._cast_input_dtypes(ordered_inputs)
        # ExecuTorch rejects non-dense slices and negative strides.
        ordered_inputs = [value if value.flags.c_contiguous else value.copy(order="C") for value in ordered_inputs]

        outputs = self._method.execute(ordered_inputs)

        if not isinstance(outputs, (list, tuple)):
            outputs = [outputs]

        if self._output_names and len(self._output_names) == len(outputs):
            names = self._output_names
        else:
            names = [f"output_{idx}" for idx in range(len(outputs))]

        return {name: np.asarray(output) for name, output in zip(names, outputs, strict=True)}

    @property
    def input_names(self) -> list[str]:
        """Model input names."""
        return self._input_names

    @property
    def output_names(self) -> list[str]:
        """Model output names."""
        return self._output_names

    def default_device(self) -> str:  # noqa: PLR6301
        """Get default ExecuTorch device.

        Returns:
            str: The default device string for ExecuTorch runtime.
        """
        return "cpu"
