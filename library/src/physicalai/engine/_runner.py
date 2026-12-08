# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Thin Studio engine job & CLI helpers built on ``physicalai.isolate.Worker``."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from packaging.version import InvalidVersion, Version
from physicalai.isolate import WorkerProtocolError

from physicalai import isolate

from ._environment import prepare, supported_versions
from ._types import Environment, Run, TrainHooks, TrainingCancelledError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from importlib.resources.abc import Traversable  # nosemgrep  # Python 3.10+ only.

_ALL_VISIBLE_DEVICES = frozenset({"auto", "cuda", "gpu"})


def run_job(
    env: Environment,
    entrypoint: str | os.PathLike[str] | Traversable,
    method: str = "train",
    /,
    *,
    handler: str | None = None,
    kwargs: Mapping[str, Any] | None = None,
    device: str | None = None,
    hooks: TrainHooks | None = None,
    accelerator: str = "auto",
    interpreter: str | Path | None = None,
    project: str | Path | None = None,
    expected_version: str | Version | None = None,
    extra_env: Mapping[str, str] | None = None,
) -> Any:  # ruff: ignore[any-type]  # Worker jobs return framework-defined structured values.
    """Run one handler method inside *env* through ``physicalai.isolate.Worker``.

    Handles version verification against ``uv.lock`` (and plugin version ranges for
    user-managed interpreters), forwards streaming ``progress`` events to *hooks*,
    maps cooperative cancellation to :class:`TrainingCancelledError`, and returns the
    handler's structured result directly (for training, export, or schema queries).

    Returns:
        The value returned by the worker callable.

    Raises:
        TrainingCancelledError: If *hooks* requested cancellation.
        RuntimeError: If the worker handler raised an exception.
    """
    variables = {**os.environ, **(extra_env or {})}
    if device is not None:
        variables["PHYSICALAI_WORKER_DEVICE"] = device
    target = _resolve_target(env, accelerator, interpreter, variables, project=project)

    supported = supported_versions(env)
    version_check = _version_predicate(supported) if supported is not None else None
    required = str(expected_version) if expected_version is not None else None
    framework = env.owner or env.name or "engine"
    last_step: int | None = None

    def on_event(name: str, data: dict[str, Any]) -> None:
        nonlocal last_step
        if name == "progress" and hooks is not None:
            step = int(data["step"])
            last_step = step
            hooks.on_step(step, data.get("total"), dict(data.get("metrics", {})))

    with isolate.Worker(
        target,
        entrypoint,
        handler=handler,
        package=env.package,
        expected_version=required,
        supported_versions=version_check,
        env=variables,
        capture_stderr=True,
        log_label=f"{framework} worker",
    ) as worker:
        try:
            return worker.call(
                method,
                on_event=on_event if hooks is not None else None,
                should_stop=hooks.should_stop if hooks is not None else None,
                **dict(kwargs or {}),
            )
        except isolate.WorkerCancelledError as exc:
            raise TrainingCancelledError(exc.step if exc.step is not None else last_step) from exc
        except isolate.WorkerError as exc:
            msg = f"{framework} worker raised {exc.error}: {exc.detail}"
            raise RuntimeError(msg) from exc


def run_worker(
    env: Environment,
    entrypoint: str | os.PathLike[str] | Traversable,
    method: str = "train",
    /,
    *,
    handler: str | None = None,
    kwargs: Mapping[str, Any] | None = None,
    device: str = "auto",
    hooks: TrainHooks | None = None,
    accelerator: str = "auto",
    interpreter: str | Path | None = None,
    project: str | Path | None = None,
    expected_version: str | Version | None = None,
    extra_env: Mapping[str, str] | None = None,
) -> Run:
    """Run a training worker method inside *env* and wrap its result into a :class:`Run`.

    Returns:
        A :class:`Run` holding the worker's native output and checkpoint paths.
    """
    result = run_job(
        env,
        entrypoint,
        method,
        handler=handler,
        kwargs=kwargs,
        device=device,
        hooks=hooks,
        accelerator=accelerator,
        interpreter=interpreter,
        project=project,
        expected_version=expected_version,
        extra_env=extra_env,
    )
    framework = env.owner or env.name or "engine"
    if not isinstance(result, dict):
        return Run(framework=framework, output_dir=None, checkpoint=None)
    return Run(
        framework=framework,
        output_dir=_optional_path(result, "output_dir"),
        checkpoint=_optional_path(result, "checkpoint"),
    )


def run_cli(
    env: Environment,
    command: Sequence[str],
    *,
    entrypoint: str | os.PathLike[str] | Traversable | None = None,
    handler: str | None = None,
    method: str = "train",
    kwargs: Mapping[str, Any] | None = None,
    accelerator: str = "auto",
    interpreter: str | Path | None = None,
    project: str | Path | None = None,
    extra_env: Mapping[str, str] | None = None,
) -> int:
    """Run a native command or worker handler with inherited terminal streams.

    Delegates to :func:`physicalai.isolate.run_command` or :func:`physicalai.isolate.run_handler`,
    handing the terminal foreground to the child so interactive prompts and Ctrl+C work cleanly.

    Returns:
        The native exit status.
    """
    variables = {**os.environ, **(extra_env or {})}
    target = _resolve_target(env, accelerator, interpreter, variables, project=project)
    if entrypoint is None:
        return isolate.run_command(target, command, env=variables)
    call_kwargs = dict(kwargs) if kwargs is not None else {"argv": list(command)}
    return isolate.run_handler(target, entrypoint, method, handler=handler, kwargs=call_kwargs, env=variables)


def visible_devices(device: str) -> dict[str, str]:
    """Return the ``CUDA_VISIBLE_DEVICES`` setting that exposes only *device* to a worker.

    ``cuda:N`` is an index into the caller's visible GPUs: with ``CUDA_VISIBLE_DEVICES=2,3``,
    ``cuda:1`` selects GPU 3.

    Returns:
        Environment overrides; empty for ``auto``, ``cuda`` and ``gpu``, which keep every visible GPU.

    Raises:
        ValueError: If *device* is not CUDA or the index is outside the caller's visible GPUs.
    """
    normalized = device.strip().lower()
    if normalized in _ALL_VISIBLE_DEVICES:
        return {}
    index = normalized.removeprefix("cuda:")
    if not normalized.startswith("cuda:") or not index.isdigit():
        msg = f"Device {device!r} is not a CUDA device; use cuda, cuda:N or auto."
        raise ValueError(msg)
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        return {"CUDA_VISIBLE_DEVICES": index}
    visible = [entry.strip() for entry in mask.split(",") if entry.strip()]
    if int(index) >= len(visible):
        msg = f"{device} is outside CUDA_VISIBLE_DEVICES={mask!r}, which exposes {len(visible)} device(s)."
        raise ValueError(msg)
    return {"CUDA_VISIBLE_DEVICES": visible[int(index)]}


def _resolve_target(
    env: Environment,
    accelerator: str,
    interpreter: str | Path | None,
    variables: Mapping[str, str],
    *,
    project: str | Path | None = None,
) -> isolate.PreparedEnvironment | isolate.ExternalInterpreter:
    if interpreter is None:
        return prepare(env, accelerator)
    candidate = Path(interpreter)
    if candidate.parent == Path() and not candidate.is_absolute():
        resolved = shutil.which(str(interpreter), path=variables.get("PATH"))
        if resolved is None:
            msg = f"Interpreter {interpreter!r} was not found on PATH."
            raise FileNotFoundError(msg)
        candidate = Path(resolved)
    return isolate.ExternalInterpreter(candidate, project=project)


def _version_predicate(supported: Any) -> Any:  # ruff: ignore[any-type]
    def check(raw_version: str) -> bool:
        try:
            return Version(raw_version) in supported
        except InvalidVersion:
            return False

    return check


def _optional_path(message: Mapping[str, Any], key: str) -> Path | None:
    value = message.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        msg = f"Worker result has an invalid {key!r} path."
        raise TypeError(msg)
    return Path(value)


__all__ = ["WorkerProtocolError", "run_cli", "run_job", "run_worker", "visible_devices"]
