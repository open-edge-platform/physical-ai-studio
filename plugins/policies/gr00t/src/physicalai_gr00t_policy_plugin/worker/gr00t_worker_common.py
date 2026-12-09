# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Worker-only helpers for GR00T's isolated training, export, and inference processes.

Runs inside GR00T's pinned Python 3.10/3.12 worker environments with only
standard-library imports at top level and zero ``physicalai`` imports. Heavy
libraries (``torch``, ``transformers``) are imported lazily inside the functions
that use them.
"""

from __future__ import annotations

import contextlib
import importlib
import math
import sys
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, MutableMapping

_AUTO_MODULES = (
    "transformers.models.auto.configuration_auto",
    "transformers.models.auto.auto_factory",
    "transformers.models.auto.tokenization_auto",
    "transformers.models.auto.processing_auto",
    "transformers.models.auto.image_processing_auto",
    "transformers.models.auto.feature_extraction_auto",
    "transformers.models.auto.video_processing_auto",
)


def guard_remote_code(*, allow: Callable[[str, str], Any] | None = None) -> None:
    """Block ``transformers`` remote-code execution unless explicitly resolved by *allow*.

    Fails closed: raises :class:`RuntimeError` if
    ``transformers.dynamic_module_utils.get_class_from_dynamic_module`` is missing
    or not callable so an upstream rename can never silently disable the guard.

    Args:
        allow: Optional resolver ``(class_reference, pretrained_model_name_or_path)``
            returning a trusted object, or ``None`` to refuse the request.

    Raises:
        RuntimeError: If ``transformers.dynamic_module_utils.get_class_from_dynamic_module``
            is absent or non-callable.
    """
    dynamic: Any = importlib.import_module("transformers.dynamic_module_utils")
    try:
        original = dynamic.get_class_from_dynamic_module
    except AttributeError as exc:
        msg = (
            "transformers.dynamic_module_utils.get_class_from_dynamic_module is missing; "
            "cannot enforce remote-code guard on this transformers version."
        )
        raise RuntimeError(msg) from exc
    if not callable(original):
        msg = (
            "transformers.dynamic_module_utils.get_class_from_dynamic_module is not callable; "
            "cannot enforce remote-code guard on this transformers version."
        )
        raise RuntimeError(msg)  # ruff: ignore[type-check-without-type-error]  # Fail-closed RuntimeError contract.

    for name in _AUTO_MODULES:
        try:
            importlib.import_module(name)  # nosemgrep  # Fixed Transformers auto-module names.
        except ImportError:
            continue

    def guarded(
        class_reference: str,
        pretrained_model_name_or_path: Any = None,  # ruff: ignore[any-type]  # Matches transformers signature.
        *_args: Any,  # ruff: ignore[any-type]
        **_kwargs: Any,  # ruff: ignore[any-type]
    ) -> Any:  # ruff: ignore[any-type]
        if allow is not None:
            path_arg = "" if pretrained_model_name_or_path is None else str(pretrained_model_name_or_path)
            resolved = allow(class_reference, path_arg)
            if resolved is not None:
                return resolved
        msg = f"Loading Python code ({class_reference!r}) from a model repository is disabled by Physical AI."
        raise RuntimeError(msg)

    dynamic.get_class_from_dynamic_module = guarded
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict):
            continue
        mod_name = str(namespace.get("__name__", ""))
        if mod_name != "transformers" and not mod_name.startswith("transformers."):
            continue
        if namespace.get("get_class_from_dynamic_module") is original:
            namespace["get_class_from_dynamic_module"] = guarded


def _finite_metrics(logs: Any) -> dict[str, float]:  # ruff: ignore[any-type]
    return {
        name: float(value)
        for name, value in (logs or {}).items()
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    }


def _check_cancel(
    ctx: Any,  # ruff: ignore[any-type]
    state: dict[str, Any] | None,
    control: Any,  # ruff: ignore[any-type]
    step: int | None,
) -> None:
    if ctx.cancelled.is_set():
        if state is not None:
            state["cancelled_step"] = step
        control.should_training_stop = True


def _make_progress_callback(
    callback_base: type,
    ctx: Any,  # ruff: ignore[any-type]
    state: dict[str, Any] | None,
) -> type:
    class _ProgressCallback(callback_base):  # type: ignore[misc,valid-type]
        def __init__(self) -> None:
            self.metrics: dict[str, float] = {}
            self.pending: tuple[int, int | None] | None = None
            self.last_emitted: int | None = None

        def flush(self) -> None:
            if self.pending is not None:
                step, total = self.pending
                ctx.progress(step, total, dict(self.metrics))
                self.last_emitted = step
                self.pending = None

        def on_log(
            self,
            args: Any,  # ruff: ignore[any-type]
            train_state: Any,  # ruff: ignore[any-type]
            control: Any,  # ruff: ignore[any-type]
            logs: Any = None,  # ruff: ignore[any-type]
            **kwargs: Any,  # ruff: ignore[any-type]
        ) -> Any:  # ruff: ignore[any-type]
            del args, kwargs
            self.metrics.update(_finite_metrics(logs))
            if self.pending is not None:
                self.flush()
            else:
                self._emit_direct_log(train_state)
            raw_step = getattr(train_state, "global_step", None)
            step = int(raw_step) if raw_step is not None else self.last_emitted
            _check_cancel(ctx, state, control, step)
            return control

        def _emit_direct_log(self, train_state: Any) -> None:  # ruff: ignore[any-type]
            raw_step = getattr(train_state, "global_step", None)
            step = int(raw_step) if raw_step is not None else 0
            if step <= 0 or step == self.last_emitted:
                return
            max_steps = getattr(train_state, "max_steps", None)
            total = int(max_steps) if max_steps else None
            ctx.progress(step, total, dict(self.metrics))
            self.last_emitted = step
            if state is not None:
                state["global_step"] = step

        def on_step_end(
            self,
            args: Any,  # ruff: ignore[any-type]
            train_state: Any,  # ruff: ignore[any-type]
            control: Any,  # ruff: ignore[any-type]
            **kwargs: Any,  # ruff: ignore[any-type]
        ) -> Any:  # ruff: ignore[any-type]
            del args, kwargs
            self.flush()
            step = int(train_state.global_step)
            if state is not None:
                state["global_step"] = step
            max_steps = getattr(train_state, "max_steps", None)
            self.pending = (step, int(max_steps) if max_steps else None)
            _check_cancel(ctx, state, control, step)
            return control

        def on_train_end(
            self,
            args: Any,  # ruff: ignore[any-type]
            train_state: Any,  # ruff: ignore[any-type]
            control: Any,  # ruff: ignore[any-type]
            **kwargs: Any,  # ruff: ignore[any-type]
        ) -> Any:  # ruff: ignore[any-type]
            del args, train_state, kwargs
            self.flush()
            return control

    return _ProgressCallback


def install_hf_progress(
    trainer_cls: type,
    ctx: Any,  # ruff: ignore[any-type]  # Isolate WorkerContext.
    *,
    callback_base: type | None = None,
    state: dict[str, Any] | None = None,
) -> type:
    """Wrap a Hugging Face ``Trainer`` class to emit ``ctx.progress`` and honor cancellation.

    Transformers invokes ``on_log`` after ``on_step_end`` for the same step, so a
    step's event is held until its metrics arrive (at ``on_log``, the next step,
    or ``on_train_end``). If ``on_log`` fires without a preceding ``on_step_end``,
    the logged step is emitted once as well.

    Args:
        trainer_cls: Base ``Trainer`` class (or subclass) to wrap.
        ctx: Worker execution context providing ``progress(...)`` and ``cancelled``.
        callback_base: Optional ``TrainerCallback`` base class; defaults to lazily
            importing ``transformers.TrainerCallback``.
        state: Optional mutable mapping updated with ``global_step`` and
            ``cancelled_step``.

    Returns:
        A ``trainer_cls`` subclass that installs the progress callback in ``__init__``.
    """
    if callback_base is None:
        from transformers import TrainerCallback

        callback_base = TrainerCallback

    callback_cls = _make_progress_callback(callback_base, ctx, state)

    class _ProgressTrainer(trainer_cls):  # type: ignore[misc,valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:  # ruff: ignore[any-type]
            super().__init__(*args, **kwargs)
            self.add_callback(callback_cls())

    return _ProgressTrainer


def single_gpu(environ: MutableMapping[str, str]) -> str | None:
    """Narrow ``CUDA_VISIBLE_DEVICES`` to the first visible GPU for single-GPU fine-tuning.

    Leaves *environ* unchanged when running under a distributed launcher
    (``WORLD_SIZE > 1``) or when ``CUDA_VISIBLE_DEVICES`` already exposes at
    most one device. Must run before CUDA initializes.

    Returns:
        The device now in ``CUDA_VISIBLE_DEVICES``, or ``None`` if *environ* was unchanged.
    """
    if int(environ.get("WORLD_SIZE", "1")) > 1:
        return None
    visible = environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        environ["CUDA_VISIBLE_DEVICES"] = "0"
        return "0"
    devices = [device.strip() for device in visible.split(",") if device.strip()]
    if len(devices) <= 1:
        return None
    environ["CUDA_VISIBLE_DEVICES"] = devices[0]
    return devices[0]


@contextlib.contextmanager
def seed_torch_rng(seed: int | None, *, cpu_randn_only: bool = False) -> Generator[None, None, None]:
    """Deterministically seed PyTorch random number generation for one block.

    Args:
        seed: Integer seed, or ``None`` for a no-op (never imports ``torch``).
        cpu_randn_only: When ``True``, patches ``torch.randn`` to draw float32 noise from
            a seeded CPU ``torch.Generator`` before casting to the requested device and dtype,
            keeping cross-backend noise identical. When ``False``, seeds ``torch.manual_seed``
            (and ``torch.cuda.manual_seed_all`` when CUDA is available).

    Yields:
        Control while seeding is active.
    """
    if seed is None:
        yield
        return

    import torch

    int_seed = int(seed)
    if not cpu_randn_only:
        torch.manual_seed(int_seed)
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(int_seed)
        yield
        return

    native_randn = torch.randn
    generator = torch.Generator(device="cpu").manual_seed(int_seed)

    def randn(*size: Any, **kwargs: Any) -> Any:  # ruff: ignore[any-type]  # Matches torch.randn.
        shape = kwargs.pop("size", None)
        if shape is None:
            shape = size[0] if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)) else size
        noise = native_randn(*tuple(shape), generator=generator, dtype=torch.float32)
        return noise.to(device=kwargs.get("device") or "cpu", dtype=kwargs.get("dtype") or torch.float32)

    with patch.object(torch, "randn", randn):
        yield


__all__ = [
    "guard_remote_code",
    "install_hf_progress",
    "seed_torch_rng",
    "single_gpu",
]
