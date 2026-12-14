# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Isolated worker handlers for LeRobot training.

Plain Python module executed inside ``envs/train/`` by ``physicalai.isolate.Worker``
(or ``physicalai.isolate.run_handler`` for interactive CLI). Needs zero imports from
``physicalai``.
"""

from __future__ import annotations

import importlib.util
import logging
import math
import os
import re
import shutil
import sys
import tempfile
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence

    import numpy as np
    from lerobot.configs.train import TrainPipelineConfig

logger = logging.getLogger(__name__)

_NON_METRIC_FIELDS = frozenset({"steps", "samples", "episodes", "epochs"})
_POLICY_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
# Must stay in sync with validation.REMOTE_CODE_POLICIES (worker.py remains stdlib-only).
_REMOTE_CODE_POLICIES = frozenset({"fineart_vla", "gaussian_actor", "groot", "pi0_fast", "wall_x"})
# LeRobot trains `reward_model` instead of `policy` when one is set; this engine trains policies only.
_SUPPORTED_REWARD_MODEL_TYPES: frozenset[str] = frozenset()
_CHECK_DEVICE_ENV = "PHYSICALAI_LEROBOT_OV_CHECK_DEVICE"
_ENABLEMENT_OV_PACKAGE = "physicalai_lerobot_policy_plugin.enablements.openvino"
# TODO(samet-akcay): #1578 (CVS-201816) drop ET-OV patch once OV fixes GroupNorm.  # ruff: ignore[line-contains-todo]
_ET_OV_PATCH_PACKAGE = "_physicalai_lerobot_ov_groupnorm_patch"
_PATCH_MARKER = "physicalai_groupnorm_patched"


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


def _stage_openvino_enablement(staging_root: Path, enablement_dir: str | None) -> str | None:
    """Copy the bundled OpenVINO enablement into its persistent importable package path.

    Returns:
        Staging root path to prepend to ``sys.path``, or ``None`` when no enablement dir was passed.

    Raises:
        FileNotFoundError: If *enablement_dir* does not exist.
        ValueError: If *enablement_dir* contains a symbolic link.
    """
    if not enablement_dir:
        return None
    source = Path(enablement_dir).expanduser().resolve()
    if not source.is_dir():
        msg = f"OpenVINO enablement directory not found: {source}"
        raise FileNotFoundError(msg)
    for item in source.rglob("*"):
        if item.is_symlink():
            msg = f"OpenVINO enablement contains symbolic link: {item}"
            raise ValueError(msg)
    package_parts = _ENABLEMENT_OV_PACKAGE.split(".")
    parent = staging_root
    for part in package_parts[:-1]:
        parent /= part
        parent.mkdir(parents=True, exist_ok=True)
        (parent / "__init__.py").write_text("", encoding="utf-8")
    shutil.copytree(source, parent / package_parts[-1])
    return str(staging_root)


def _requested_ov_device(arguments: Sequence[str]) -> str | None:
    for index, arg in enumerate(arguments):
        if arg.startswith("--backend.ov_device="):
            return arg.split("=", 1)[1].strip() or None
        if arg == "--backend.ov_device" and index + 1 < len(arguments):
            return arguments[index + 1].strip() or None
    return None


def _needs_openvino_plugin(arguments: Sequence[str]) -> bool:
    return any(
        arg == "--backend.type=openvino"
        or (arg == "--backend.type" and index + 1 < len(arguments) and arguments[index + 1] == "openvino")
        for index, arg in enumerate(arguments)
    )


def _has_backend_plugin_arg(arguments: Sequence[str]) -> bool:
    return any(
        arg == "--backend.discover_packages_path" or arg.startswith("--backend.discover_packages_path=")
        for arg in arguments
    )


def _needs_executorch_openvino_patch(arguments: Sequence[str]) -> bool:
    return any(
        arg == "--backend.type=executorch_openvino"
        or (arg == "--backend.type" and index + 1 < len(arguments) and arguments[index + 1] == "executorch_openvino")
        for index, arg in enumerate(arguments)
    )


def _groupnorm_module_path() -> Path:
    here = Path(__file__).resolve()
    sibling = here.with_name("_groupnorm.py")
    if sibling.is_file():
        return sibling
    return here.parent / "enablements" / "openvino" / "_groupnorm.py"


def _load_decompose_group_norm() -> Callable[[Any], bool]:
    if __package__:
        sibling_mod = sys.modules.get(f"{__package__}._groupnorm")
        if sibling_mod is not None:
            return sibling_mod.decompose_group_norm  # type: ignore[no-any-return]
        if not Path(__file__).resolve().with_name("_groupnorm.py").is_file():
            from .enablements.openvino._groupnorm import decompose_group_norm  # ruff: ignore[import-outside-top-level]

            return decompose_group_norm

    path = _groupnorm_module_path()
    spec = importlib.util.spec_from_file_location("_physicalai_lerobot_groupnorm", path)
    if spec is None or spec.loader is None:
        msg = f"Cannot load GroupNorm decomposition helper from {path}."
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.decompose_group_norm  # type: ignore[no-any-return]


def _stage_executorch_openvino_patch(staging_root: Path) -> str:
    """Stage a transient ``lerobot-export`` plugin so compile subprocesses patch ``ExecuTorchOpenVINOConfig``.

    Returns:
        Importable plugin package name created inside *staging_root*.
    """
    package_dir = staging_root / _ET_OV_PATCH_PACKAGE
    package_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__).resolve(), package_dir / "_worker.py")
    shutil.copy2(_groupnorm_module_path(), package_dir / "_groupnorm.py")
    (package_dir / "__init__.py").write_text(
        "from ._worker import _install_executorch_openvino_patch\n\n_install_executorch_openvino_patch()\n",
        encoding="utf-8",
    )
    return _ET_OV_PATCH_PACKAGE


def _install_executorch_openvino_patch() -> Callable[[], None]:
    """Wrap ``ExecuTorchOpenVINOConfig.compile`` idempotently.

    Returns:
        Callback that restores the original ``ExecuTorchOpenVINOConfig.compile`` method.
    """
    from lerobot.export.backends.executorch_openvino import (  # ruff: ignore[import-outside-top-level]
        ExecuTorchOpenVINOConfig,
    )

    current_compile = ExecuTorchOpenVINOConfig.compile
    if getattr(current_compile, _PATCH_MARKER, False):
        return lambda: None

    decompose_group_norm = _load_decompose_group_norm()

    def _wrapped_compile(
        self: Any,  # ruff: ignore[any-type]
        program: Any,  # ruff: ignore[any-type]
        path: Path,
    ) -> object:
        decompose_group_norm(program)
        return current_compile(self, program, path)

    setattr(_wrapped_compile, _PATCH_MARKER, True)
    ExecuTorchOpenVINOConfig.compile = _wrapped_compile  # type: ignore[method-assign]

    def _restore() -> None:
        if ExecuTorchOpenVINOConfig.compile is _wrapped_compile:
            ExecuTorchOpenVINOConfig.compile = current_compile  # type: ignore[method-assign]

    return _restore


@contextmanager
def _patched_executorch_openvino_compile() -> Iterator[None]:
    restore = _install_executorch_openvino_patch()
    try:
        yield
    finally:
        restore()


def export(
    argv: Sequence[str],
    *,
    openvino_enablement_dir: str | None = None,
) -> dict[str, str]:
    """Execute ``lerobot-export`` inside ``envs/export/`` and return the staged bundle path.

    Returns:
        Mapping with ``output_dir`` and ``checkpoint`` pointing to the exported bundle.
    """
    from lerobot.scripts import lerobot_export  # ruff: ignore[import-outside-top-level]
    from lerobot.utils import init_logging  # ruff: ignore[import-outside-top-level]

    init_logging()
    export_args = list(argv)
    previous_pythonpath = os.environ.get("PYTHONPATH")
    previous_check_device = os.environ.get(_CHECK_DEVICE_ENV)
    added_sys_path: str | None = None
    needs_et_ov_patch = _needs_executorch_openvino_patch(export_args)
    with tempfile.TemporaryDirectory(prefix="physicalai-lerobot-enablement-") as staging:
        staged_parent = _stage_openvino_enablement(Path(staging), openvino_enablement_dir)
        if needs_et_ov_patch:
            patch_package = _stage_executorch_openvino_patch(Path(staging))
            staged_parent = staged_parent or staging
            export_args.append(f"--backend.groupnorm_discover_packages_path={patch_package}")
        if staged_parent is not None:
            entries = [staged_parent, *([previous_pythonpath] if previous_pythonpath else [])]
            os.environ["PYTHONPATH"] = os.pathsep.join(entries)
            sys.path.insert(0, staged_parent)
            added_sys_path = staged_parent
            if _needs_openvino_plugin(export_args) and not _has_backend_plugin_arg(export_args):
                export_args.append(f"--backend.discover_packages_path={_ENABLEMENT_OV_PACKAGE}")
        ov_device = _requested_ov_device(export_args)
        if ov_device is not None:
            os.environ[_CHECK_DEVICE_ENV] = ov_device
        try:
            with _patched_executorch_openvino_compile() if needs_et_ov_patch else nullcontext():
                bundle_dir = lerobot_export.export(export_args)
        finally:
            if previous_check_device is None:
                os.environ.pop(_CHECK_DEVICE_ENV, None)
            else:
                os.environ[_CHECK_DEVICE_ENV] = previous_check_device
            if previous_pythonpath is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = previous_pythonpath
            if added_sys_path is not None and added_sys_path in sys.path:
                sys.path.remove(added_sys_path)
    return {"output_dir": str(bundle_dir), "checkpoint": str(bundle_dir)}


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
