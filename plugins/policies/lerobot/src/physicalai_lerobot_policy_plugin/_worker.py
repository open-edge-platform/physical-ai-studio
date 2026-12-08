# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run LeRobot's native CLI inside the isolated worker environment.

Plain Python handler invoked by ``physicalai.isolate.Worker`` (for Studio runs with progress
and cancellation) or ``physicalai.isolate.run_handler`` (for ``pai train lerobot`` with
inherited terminal streams). Needs no imports from ``physicalai``.
"""

from __future__ import annotations

import math
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from lerobot.configs.train import TrainPipelineConfig

_NON_METRIC_FIELDS = frozenset({"steps", "samples", "episodes", "epochs"})
# Mirrors policy_support.SUPPORTED_POLICY_TYPES; kept inline because workers run without the plugin installed.
_SUPPORTED_POLICY_TYPES = frozenset({"act", "diffusion", "pi05", "smolvla"})
# LeRobot trains `reward_model` instead of `policy` when one is set. None is supported yet:
# reward_classifier, robometer and topreward load remote code without a pinned revision.
_SUPPORTED_REWARD_MODEL_TYPES: frozenset[str] = frozenset()


def _require_supported_training(config: TrainPipelineConfig) -> None:
    """Check the model LeRobot will train, after ``validate()`` resolved its CLI and config file.

    Raises:
        ValueError: If the resolved reward model or policy is not supported.
    """
    reward_model = getattr(config, "reward_model", None)
    if reward_model is not None:
        reward_type = getattr(reward_model, "type", None)
        if not isinstance(reward_type, str) or reward_type not in _SUPPORTED_REWARD_MODEL_TYPES:
            supported = ", ".join(sorted(_SUPPORTED_REWARD_MODEL_TYPES)) or "none"
            msg = f"LeRobot reward model {reward_type!r} is not supported; supported reward models: {supported}."
            raise ValueError(msg)
        return
    policy_type = getattr(getattr(config, "policy", None), "type", None)
    if not isinstance(policy_type, str) or policy_type not in _SUPPORTED_POLICY_TYPES:
        supported = ", ".join(sorted(_SUPPORTED_POLICY_TYPES))
        msg = f"LeRobot policy {policy_type!r} is not supported; supported policies: {supported}."
        raise ValueError(msg)


@contextmanager
def _capture_config(total_steps: list[int | None]) -> Iterator[list[TrainPipelineConfig]]:
    from lerobot.configs.train import TrainPipelineConfig  # ruff: ignore[import-outside-top-level]

    original_validate = TrainPipelineConfig.validate
    configs: list[TrainPipelineConfig] = []

    def capture(config: TrainPipelineConfig) -> None:
        original_validate(config)
        _require_supported_training(config)
        configs.append(config)
        steps = getattr(config, "steps", None)
        total_steps[0] = steps if isinstance(steps, int) and not isinstance(steps, bool) else None

    TrainPipelineConfig.validate = capture
    try:
        yield configs
    finally:
        TrainPipelineConfig.validate = original_validate


class _NativeTrainModule(Protocol):
    update_policy: Callable[..., object]


@contextmanager
def _report_steps(
    train_module: _NativeTrainModule,
    ctx: Any,  # ruff: ignore[any-type]  # Worker context injected by physicalai.isolate.
    total_steps: list[int | None],
) -> Iterator[None]:
    original_update = train_module.update_policy

    def report_update(*args: object, **kwargs: object) -> object:
        tracker = args[0] if args else kwargs.get("tracker")
        current_step = getattr(tracker, "steps", None)
        ctx.raise_if_cancelled(current_step if isinstance(current_step, int) else None)

        result = original_update(*args, **kwargs)
        if not isinstance(result, tuple) or not result:
            msg = "LeRobot update_policy must return a non-empty tuple."
            raise TypeError(msg)
        updated_tracker = result[0]
        updated_step = getattr(updated_tracker, "steps", None)
        if not isinstance(updated_step, int):
            msg = "LeRobot update_policy returned a tracker without an integer 'steps' counter."
            raise TypeError(msg)
        step = updated_step + 1
        ctx.progress(step, total_steps[0], _read_metrics(updated_tracker))
        ctx.raise_if_cancelled(step)
        return result

    train_module.update_policy = report_update
    try:
        yield
    finally:
        train_module.update_policy = original_update


def _read_metrics(tracker: object) -> dict[str, float]:
    to_dict = getattr(tracker, "to_dict", None)
    if not callable(to_dict):
        msg = "LeRobot update tracker does not expose to_dict()."
        raise TypeError(msg)
    values = to_dict(use_avg=False)
    if not isinstance(values, dict):
        msg = "LeRobot tracker to_dict() must return a dictionary."
        raise TypeError(msg)
    return {
        name: float(value)
        for name, value in values.items()
        if isinstance(name, str)
        and name not in _NON_METRIC_FIELDS
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    }


def train(
    ctx: Any,  # ruff: ignore[any-type]  # Worker context injected by physicalai.isolate.
    argv: Sequence[str],
) -> dict[str, str | None]:
    """Execute LeRobot's native train command with *argv* and return run paths.

    Returns:
        Mapping with ``output_dir`` and ``checkpoint`` paths (or ``None``).
    """
    from lerobot.scripts import lerobot_train  # ruff: ignore[import-outside-top-level]

    previous_argv = sys.argv
    sys.argv = ["lerobot-train", *argv]
    total_steps: list[int | None] = [None]
    try:
        with _capture_config(total_steps) as configs:
            if ctx.hosted:
                with _report_steps(lerobot_train, ctx, total_steps):
                    lerobot_train.main()
            else:
                # Command-line run: LeRobot's help, exits and errors propagate unchanged.
                lerobot_train.main()
    finally:
        sys.argv = previous_argv
    config = configs[-1] if configs else None
    output_dir = getattr(config, "output_dir", None)
    checkpoint = None
    if output_dir is not None:
        candidate = Path(output_dir) / "checkpoints" / "last" / "pretrained_model"
        if candidate.is_dir():
            checkpoint = str(candidate)
    return {"output_dir": str(output_dir) if output_dir is not None else None, "checkpoint": checkpoint}
