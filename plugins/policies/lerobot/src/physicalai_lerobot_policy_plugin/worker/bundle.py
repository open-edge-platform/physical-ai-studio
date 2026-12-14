# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Isolated Tier 2 bundle inference handler for ExecuTorch LeRobot bundles.

Plain Python module executed inside ``envs/export/`` by ``physicalai.isolate.Worker``.
Needs zero imports from ``physicalai``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np


class BundlePolicy:
    """Stateful Tier 2 ``lerobot.bundle.BundleEngine`` handler for ``isolate.Worker``."""

    def __init__(self) -> None:
        """Create an unloaded Tier 2 bundle handler."""
        self._engine: Any = None
        self._n_action_steps: int | None = None

    def load(self, bundle_dir: str, task: str = "", n_action_steps: int | None = None) -> dict[str, Any]:
        """Load a LeRobot bundle without importing PyTorch and return its I/O metadata.

        Returns:
            Dictionary describing frame shapes/dtypes, action dimensions, task state, and torch load status.

        Raises:
            ValueError: If *n_action_steps* is not a positive integer.
        """
        if n_action_steps is not None and (
            isinstance(n_action_steps, bool) or not isinstance(n_action_steps, int) or n_action_steps < 1
        ):
            msg = f"n_action_steps must be a positive integer, got {n_action_steps!r}."
            raise ValueError(msg)
        from lerobot.bundle.engine import BundleEngine  # ruff: ignore[import-outside-top-level]
        from lerobot.bundle.manifest import Bundle  # ruff: ignore[import-outside-top-level]

        bundle = Bundle.read(Path(bundle_dir).expanduser().resolve())
        engine = BundleEngine(bundle, task=task)
        self._engine = engine
        self._n_action_steps = n_action_steps
        return {
            "frame_shapes": {name: list(shape) for name, shape in engine.frame_shapes.items()},
            "frame_dtypes": dict(engine.frame_dtypes),
            "action_dim": int(engine.action_dim),
            "chunk_length": int(engine.chunk_length),
            "has_history": bool(getattr(engine, "_history", None)),
            "has_task_tokens": getattr(engine, "_task_encoder", None) is not None,
            "task": str(engine.task),
            "torch_loaded": "torch" in sys.modules,
        }

    def predict_chunk(self, frame: Mapping[str, np.ndarray], task: str | None = None) -> np.ndarray:
        """Predict an action chunk for *frame*, updating the task prompt when requested.

        Returns:
            Contiguous action chunk array.
        """
        import numpy as np  # ruff: ignore[import-outside-top-level]

        engine = self._require_engine()
        if task and task != engine.task:
            engine.set_task(task)
        return np.ascontiguousarray(engine.predict_chunk(dict(frame)))

    def get_action(self, frame: Mapping[str, np.ndarray], task: str | None = None) -> np.ndarray:
        """Predict one action step for a history-bearing policy.

        Returns:
            Contiguous single-step action array.

        Raises:
            RuntimeError: If ``BundleEngine.get_action`` returns ``None``.
        """
        import numpy as np  # ruff: ignore[import-outside-top-level]

        engine = self._require_engine()
        if task and task != engine.task:
            engine.set_task(task)
        was_empty = not getattr(engine, "_actions", None)
        action = engine.get_action(dict(frame))
        if action is None:
            msg = "BundleEngine.get_action returned None."
            raise RuntimeError(msg)
        if was_empty and self._n_action_steps is not None:
            actions_queue = getattr(engine, "_actions", None)
            if actions_queue is not None:
                while len(actions_queue) > self._n_action_steps - 1:
                    actions_queue.pop()
        return np.ascontiguousarray(action)

    def reset(self) -> None:
        """Reset history and carry state inside the loaded ``BundleEngine``."""
        self._require_engine().reset()

    def _require_engine(self) -> Any:  # ruff: ignore[any-type]
        if self._engine is None:
            msg = "LeRobot bundle is not loaded. Call load() first."
            raise RuntimeError(msg)
        return self._engine
