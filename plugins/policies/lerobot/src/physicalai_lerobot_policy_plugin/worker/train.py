# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Isolated worker handlers for LeRobot training.

Plain Python module executed inside ``envs/train/`` by ``physicalai.isolate.Worker``
(or ``physicalai.isolate.run_handler`` for interactive CLI). Needs zero imports from
``physicalai``.
"""

from __future__ import annotations

import logging
import math
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from lerobot.configs.train import TrainPipelineConfig

logger = logging.getLogger(__name__)

_NON_METRIC_FIELDS = frozenset({"steps", "samples", "episodes", "epochs"})
_POLICY_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
# Must stay in sync with validation.REMOTE_CODE_POLICIES (worker/train.py remains stdlib-only).
_REMOTE_CODE_POLICIES = frozenset({"fineart_vla", "gaussian_actor", "groot", "pi0_fast", "wall_x"})
# LeRobot trains `reward_model` instead of `policy` when one is set; this engine trains policies only.
_SUPPORTED_REWARD_MODEL_TYPES: frozenset[str] = frozenset()


def _require_supported_training(config: TrainPipelineConfig) -> None:
    """Validate the resolved training target after LeRobot's ``validate()`` runs.

    Raises:
        ValueError: If the resolved reward model is unsupported or policy type is invalid.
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
    if not isinstance(policy_type, str) or _POLICY_NAME_RE.fullmatch(policy_type.strip()) is None:
        msg = f"LeRobot policy type must match [a-zA-Z0-9_-]{{1,64}}, got {policy_type!r}."
        raise ValueError(msg)
    normalized = policy_type.strip()
    if normalized in _REMOTE_CODE_POLICIES:
        logger.warning("LeRobot policy %r may execute unpinned remote code.", normalized)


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


def _resolve_run_checkpoint(output_dir: Path, config: object) -> str | None:
    """Prefer ``pretrained_model_ema`` when EMA is enabled and its checkpoint is complete.

    Returns:
        Path string to the selected checkpoint directory, or ``None`` if absent.
    """
    last_dir = output_dir / "checkpoints" / "last"
    if getattr(config, "ema", None) is not None:
        ema_candidate = last_dir / "pretrained_model_ema"
        if (ema_candidate / "config.json").is_file():
            return str(ema_candidate)
    live_candidate = last_dir / "pretrained_model"
    if (live_candidate / "config.json").is_file() or live_candidate.is_dir():
        return str(live_candidate)
    return None


def train(
    ctx: Any,  # ruff: ignore[any-type]  # Worker context injected by physicalai.isolate.
    argv: Sequence[str],
) -> dict[str, str | None]:
    """Execute LeRobot's native ``lerobot-train`` with *argv* and return run paths.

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
    checkpoint = _resolve_run_checkpoint(Path(output_dir), config) if output_dir is not None else None
    return {"output_dir": str(output_dir) if output_dir is not None else None, "checkpoint": checkpoint}
