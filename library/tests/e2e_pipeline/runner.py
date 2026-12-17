# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Single-pass suite execution over public Engine, Runtime, and gym APIs."""

from __future__ import annotations

import contextlib
import importlib.util
import logging
import math
import os
import random
import shutil
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import yaml

from ._isolation import check_tier3_isolation, child_process_ids
from .checks import (
    check_discovery,
    check_environment_integrity,
    check_export_verification,
    check_manifest,
    check_model_io,
    check_worker_teardown,
)
from .metrics import (
    build_sample_inputs,
    compute_paired_comparisons,
    format_benchmark_results,
    measure_latency,
)
from .report import CaseResult, CheckResult, QualityGateStatus, SuiteReport, redact_diagnostic
from .sources import resolve_source

if TYPE_CHECKING:
    from physicalai.engine import Engine
    from physicalai.inference.model import InferenceModel

    from .config import BenchmarkConfig, CaseConfig, SuiteConfig

logger = logging.getLogger(__name__)

# ruff: noqa: TRY003, EM101, EM102, TRY301  # This is the ordered, case-isolated execution boundary.


def _elapsed(start: float) -> float:
    value = time.perf_counter() - start
    return round(value, 3) if math.isfinite(value) and value >= 0 else 0.0


def _elapsed_ms(start: float) -> float:
    value = (time.perf_counter() - start) * 1000.0
    return value if math.isfinite(value) and value >= 0 else 0.0


def _failed(name: str, started: float, error: Exception, *, private_paths: Sequence[str] = ()) -> CheckResult:
    detail = redact_diagnostic(str(error), tuple(private_paths))
    summary = f"{name} failed: {type(error).__name__}"
    return CheckResult(
        name=name,
        status="failed",
        message=f"{summary}: {detail}" if detail else summary,
        duration_ms=_elapsed_ms(started),
    )


def _skipped(name: str, message: str, *, scope: Literal["execution", "quality"] = "execution") -> CheckResult:
    return CheckResult(name=name, status="skipped", message=message, scope=scope)


def _append_skips(checks: list[CheckResult], names: Sequence[str], reason: str) -> None:
    checks.extend(_skipped(name, reason) for name in names)


def select_cases(
    config: SuiteConfig,
    *,
    case_ids: Sequence[str] | None = None,
    engine_filter: str | None = None,
) -> tuple[CaseConfig, ...]:
    """Select cases in declaration order.

    Returns:
        Matching cases in suite declaration order.

    Raises:
        ValueError: If a filter matches no cases or requests an unknown case ID.
    """
    cases = [case for case in config.cases if engine_filter is None or case.engine == engine_filter]
    if engine_filter is not None and not cases:
        raise ValueError(f"Suite {config.name!r} contains no cases for engine {engine_filter!r}.")
    requested = set(case_ids or ())
    unknown = requested - {case.id for case in cases}
    if unknown:
        raise ValueError(f"Unknown suite case ID(s): {', '.join(sorted(unknown))}.")
    return tuple(case for case in cases if not requested or case.id in requested)


def _preflight(cases: Sequence[CaseConfig]) -> tuple[dict[str, type[Engine]], dict[str, str]]:
    """Check selected engines before resolving sources or starting workers.

    Returns:
        Engine classes cached by name and case-specific preflight failures.
    """
    from physicalai.engine import Engine  # noqa: PLC0415

    try:
        installed = set(Engine.names())
    except Exception as error:  # noqa: BLE001  # Discovery is a suite-level fail-closed boundary.
        reason = f"Engine preflight failed: {type(error).__name__}: {redact_diagnostic(str(error))}"
        return {}, {case.id: reason for case in cases}
    classes: dict[str, type[Engine]] = {}
    failures: dict[str, str] = {}
    for case in cases:
        if case.engine not in installed:
            failures[case.id] = f"Engine {case.engine!r} is not registered; source work was not started."
            continue
        try:
            if case.engine not in classes:
                classes[case.engine] = Engine.get(case.engine)
        except Exception as error:  # noqa: BLE001  # Broken entry points fail selected cases cleanly.
            failures[case.id] = f"Engine {case.engine!r} could not be loaded: {redact_diagnostic(str(error))}"
    return classes, failures


@contextmanager
def _workspace(path: str | Path | None) -> Iterator[Path]:
    """Create a temporary workspace or validate the requested directory.

    Yields:
        A resolved suite workspace.

    Raises:
        ValueError: If the requested workspace is a symlink or not a directory.
    """
    if path is None:
        with tempfile.TemporaryDirectory(prefix="physicalai-e2e-suite-") as temporary:
            yield Path(temporary).resolve()
        return
    candidate = Path(path).expanduser()
    if candidate.is_symlink():
        raise ValueError("Suite work_dir must not be a symbolic link.")
    candidate.mkdir(parents=True, exist_ok=True)
    resolved = candidate.resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError("Suite work_dir must be a directory.")
    yield resolved


def _workspace_child(root: Path, name: str) -> Path:
    child = root / name
    if child.is_symlink():
        raise ValueError(f"Workspace directory {name!r} must not be a symbolic link.")
    child.mkdir(parents=True, exist_ok=True)
    if not child.resolve(strict=True).is_relative_to(root.resolve(strict=True)):
        raise ValueError(f"Workspace directory {name!r} escapes its root.")
    return child


@contextmanager
def _libero_environment(root: Path) -> Iterator[None]:
    """Use a per-case LIBERO config and restore process environment.

    Raises:
        ImportError: If LIBERO is not installed.
    """
    old_env = {key: os.environ.get(key) for key in ("LIBERO_CONFIG_PATH", "MUJOCO_GL")}
    module = sys.modules.get("libero.libero")
    missing = object()
    old_path = getattr(module, "libero_config_path", missing) if module is not None else missing
    old_file = getattr(module, "config_file", missing) if module is not None else missing
    try:
        spec = importlib.util.find_spec("libero")
        if spec is None or spec.origin is None:
            raise ImportError("LIBERO is not installed; install the optional LIBERO dependencies.")
        package = Path(spec.origin).parent / "libero"
        config_dir = _workspace_child(root, "libero_config")
        dataset_dir = _workspace_child(root, "libero_datasets")
        config_file = config_dir / "config.yaml"
        config_file.write_text(
            yaml.safe_dump({
                "benchmark_root": str(package),
                "bddl_files": str(package / "bddl_files"),
                "init_states": str(package / "init_files"),
                "datasets": str(dataset_dir),
                "assets": str(package / "assets"),
            }),
            encoding="utf-8",
        )
        os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
        os.environ.setdefault("MUJOCO_GL", "egl")
        if module is not None:
            module.libero_config_path = str(config_dir)  # type: ignore[attr-defined]
            module.config_file = str(config_file)  # type: ignore[attr-defined]
        yield
    finally:
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if module is not None:
            if old_path is missing:
                with contextlib.suppress(AttributeError):
                    del module.libero_config_path
            else:
                module.libero_config_path = old_path  # type: ignore[attr-defined]
            if old_file is missing:
                with contextlib.suppress(AttributeError):
                    del module.config_file
            else:
                module.config_file = old_file  # type: ignore[attr-defined]


def _build_benchmark(config: BenchmarkConfig, root: Path) -> object:
    video_dir = _workspace_child(root, "videos") if config.record_mode != "none" else None
    if config.kind == "pusht":
        from physicalai.benchmark.gyms import PushTBenchmark  # noqa: PLC0415

        return PushTBenchmark(
            num_episodes=config.num_episodes,
            num_envs=1,
            seed=config.seed,
            max_steps=config.max_steps or 300,
            record_mode=config.record_mode,
            video_dir=video_dir,
            show_progress=False,
        )
    from physicalai.benchmark.gyms import LiberoBenchmark  # noqa: PLC0415

    return LiberoBenchmark(
        task_suite=config.task_suite or "libero_spatial",
        task_ids=list(config.task_ids) if config.task_ids is not None else None,
        num_episodes=config.num_episodes,
        max_steps=config.max_steps,
        seed=config.seed,
        observation_height=config.observation_height,
        observation_width=config.observation_width,
        record_mode=config.record_mode,
        video_dir=video_dir,
    )


def _benchmark(
    case: CaseConfig,
    model: InferenceModel,
    root: Path,
) -> tuple[object | None, dict[str, object] | None, float | None, CheckResult]:
    start = time.perf_counter()
    config = case.benchmark
    if config is None:
        return None, None, None, _skipped("benchmark", "No benchmark is configured.")
    owner: object | None = None
    try:
        case_dir = _workspace_child(_workspace_child(root, "cases"), case.id)
        random.seed(config.seed)
        numpy = sys.modules.get("numpy")
        seed_numpy = getattr(getattr(numpy, "random", None), "seed", None)
        if callable(seed_numpy):
            seed_numpy(config.seed)
        torch = sys.modules.get("torch")
        seed_torch = getattr(torch, "manual_seed", None)
        if callable(seed_torch):
            seed_torch(config.seed)
        if config.kind == "libero":
            with _libero_environment(case_dir):
                owner = _build_benchmark(config, case_dir)
                results = owner.evaluate(model, continue_on_error=False)  # type: ignore[attr-defined]
        else:
            owner = _build_benchmark(config, case_dir)
            results = owner.evaluate(model, continue_on_error=False)  # type: ignore[attr-defined]
        metadata = getattr(results, "metadata", {})
        if isinstance(metadata, Mapping) and metadata.get("failed_tasks"):
            raise RuntimeError(f"Benchmark tasks failed: {metadata['failed_tasks']}")
        payload, rate = format_benchmark_results(results, config)
        aggregate = payload.get("aggregate")
        result = CheckResult(
            name="benchmark",
            status="passed",
            message="Configured simulation benchmark completed.",
            duration_ms=_elapsed_ms(start),
            metrics=aggregate if isinstance(aggregate, dict) else {},
        )
    except Exception as error:  # noqa: BLE001  # Benchmark failures remain case-local.
        return owner, None, None, _failed("benchmark", start, error, private_paths=(str(root),))
    else:
        return owner, payload, rate, result


def _close_resources(model: object | None, benchmark: object | None) -> list[str]:
    errors: list[str] = []
    if model is not None:
        close = getattr(model, "close", None)
        if not callable(close):
            errors.append("model close failed: close() is unavailable")
        else:
            try:
                close()
            except Exception as error:  # noqa: BLE001  # Continue gym cleanup after model close fails.
                errors.append(f"model close failed: {redact_diagnostic(str(error))}")
    for gym in getattr(benchmark, "gyms", ()) if benchmark is not None else ():
        close = getattr(gym, "close", None)
        if callable(close):
            try:
                close()
            except Exception as error:  # noqa: BLE001  # Close all gyms and report failures.
                errors.append(f"gym close failed: {redact_diagnostic(str(error))}")
    return errors


def _sample(case: CaseConfig, model: InferenceModel) -> tuple[dict[str, object] | None, CheckResult]:
    start = time.perf_counter()
    prompt = next(
        (
            value
            for value in (case.latency.task_prompt, case.export_options.get("task"), case.model_kwargs.get("task"))
            if isinstance(value, str) and value.strip()
        ),
        None,
    )
    try:
        values = build_sample_inputs(getattr(model, "input_features", ()), task_prompt=prompt)
        result = CheckResult(
            name="sample_inputs",
            status="passed",
            message="Sample inputs were built from Runtime feature metadata.",
            duration_ms=_elapsed_ms(start),
            metrics={"input_count": len(values)},
        )
    except Exception as error:  # noqa: BLE001  # Invalid feature metadata becomes a check failure.
        return None, _failed("sample_inputs", start, error)
    else:
        return values, result


def _quality(case: CaseConfig, rate: float | None) -> tuple[QualityGateStatus, CheckResult]:
    if case.min_success_rate is None:
        return "not_configured", _skipped("quality_gate", "No success-rate floor is configured.", scope="quality")
    if rate is None:
        return "not_configured", _skipped("quality_gate", "Benchmark results are unavailable.", scope="quality")
    metrics: dict[str, object] = {"success_rate": rate, "min_success_rate": case.min_success_rate}
    status: Literal["passed", "failed"] = "passed" if rate >= case.min_success_rate else "failed"
    return status, CheckResult(
        name="quality_gate",
        status=status,
        message="Success rate met the configured floor."
        if status == "passed"
        else "Success rate fell below the configured floor.",
        metrics=metrics,
        scope="quality",
    )


def _post_load(  # noqa: PLR0914  # Carries shared values through ordered post-load operations.
    case: CaseConfig,
    model: InferenceModel,
    package: Path,
    workspace: Path,
    *,
    enabled: bool,
    skip_benchmark: bool,
    expected_chunk: int | None,
    checks: list[CheckResult],
) -> tuple[
    dict[str, object] | None,
    dict[str, object] | None,
    dict[str, object] | None,
    object | None,
    QualityGateStatus,
    dict[str, object],
]:
    metrics: dict[str, object] = {}
    checks.append(
        check_export_verification(
            package,
            required=case.checks.require_export_verification,
            verified_on_load=case.model_kwargs.get("verify") is True,
        )
        if enabled
        else _skipped("export_verification", "Disabled by case configuration or --skip-checks."),
    )
    sample: dict[str, object] | None = None
    needs_sample = case.latency.enabled or (enabled and (case.checks.check_model_io or case.checks.require_tier3))
    if needs_sample:
        sample, sample_check = _sample(case, model)
        checks.append(sample_check)
    else:
        checks.append(_skipped("sample_inputs", "No enabled step requires a sample."))
    raw_chunk = expected_chunk or getattr(model, "chunk_size", None)
    chunk = raw_chunk if isinstance(raw_chunk, int) and not isinstance(raw_chunk, bool) and raw_chunk > 0 else None
    if enabled and case.checks.check_model_io:
        check = (
            check_model_io(model, chunk, sample, deterministic_reset=case.checks.deterministic_reset)
            if sample is not None and chunk is not None
            else _failed("model_io", time.perf_counter(), ValueError("Model I/O inputs or chunk size are unavailable."))
        )
        checks.append(check)
    else:
        checks.append(_skipped("model_io", "Disabled by case configuration or --skip-checks."))
    if chunk is not None:
        metrics["chunk_size"] = chunk

    latency: dict[str, object] | None = None
    if case.latency.enabled:
        if sample is None:
            checks.append(_failed("latency", time.perf_counter(), ValueError("Latency sample is unavailable.")))
        else:
            start = time.perf_counter()
            try:
                model.reset()
                values = measure_latency(model, package, case.latency, sample)
                result = CheckResult(
                    name="latency",
                    status="passed",
                    message="Runtime latency completed once.",
                    duration_ms=_elapsed_ms(start),
                    metrics=values,
                )
                latency = values
                checks.append(result)
            except Exception as error:  # noqa: BLE001  # Latency failures remain case-local.
                checks.append(_failed("latency", start, error, private_paths=(str(package),)))
    else:
        checks.append(_skipped("latency", "Latency is disabled by case configuration."))

    gym = None
    benchmark: dict[str, object] | None = None
    rate = None
    if case.benchmark is None or skip_benchmark:
        checks.append(_skipped("benchmark", "No benchmark configured or skipped by request."))
    else:
        gym, benchmark, rate, result = _benchmark(case, model, workspace)
        checks.append(result)
    quality, gate = _quality(case, rate)
    checks.append(gate)
    metrics["benchmark_available"] = benchmark is not None
    return sample, latency, benchmark, gym, quality, metrics


def _tier3(
    case: CaseConfig,
    package: Path | None,
    model: InferenceModel | None,
    sample: dict[str, object] | None,
    expected_chunk: int | None,
    *,
    enabled: bool,
) -> CheckResult:
    if not enabled or not case.checks.enabled or not case.checks.require_tier3:
        return _skipped("tier3_isolation", "Tier-3 disabled or skipped by configuration.")
    if package is None or model is None or sample is None:
        return _skipped("tier3_isolation", "Tier-3 package, model, or sample is unavailable.")
    chunk = expected_chunk or getattr(model, "chunk_size", None)
    if not isinstance(chunk, int) or isinstance(chunk, bool) or chunk < 1:
        return _failed("tier3_isolation", time.perf_counter(), ValueError("No valid Tier-3 chunk size."))
    return check_tier3_isolation(
        package,
        case.policy,
        case.device,
        sample,
        chunk,
        model_kwargs=case.model_kwargs,
        timeout_s=case.checks.tier3_timeout_s,
    )


def _case_result(
    case: CaseConfig,
    revision: str,
    start: float,
    checks: list[CheckResult],
    quality: QualityGateStatus,
    device: str,
    latency: dict[str, object] | None,
    benchmark: dict[str, object] | None,
    metrics: dict[str, object],
) -> CaseResult:
    execution: Literal["passed", "failed"] = (
        "failed" if any(c.scope == "execution" and c.status == "failed" for c in checks) else "passed"
    )
    status: Literal["passed", "failed"] = "failed" if execution == "failed" or quality == "failed" else "passed"
    return CaseResult(
        id=case.id,
        engine=case.engine,
        policy=case.policy,
        backend=case.backend,
        device=device,
        requested_device=case.device,
        revision=revision,
        status=status,
        execution_status=execution,
        quality_gate_status=quality,
        failure_reason=next((c.message for c in checks if c.status == "failed"), None),
        caveats=case.caveats,
        duration_s=_elapsed(start),
        checks=tuple(checks),
        latency=latency,
        benchmark=benchmark,
        metrics=metrics,
    )


def _failed_case(case: CaseConfig, name: str, reason: str, start: float) -> CaseResult:
    check = CheckResult(name=name, status="failed", message=reason)
    return CaseResult(
        id=case.id,
        engine=case.engine,
        policy=case.policy,
        backend=case.backend,
        device=case.device,
        requested_device=case.device,
        revision="unknown",
        status="failed",
        execution_status="failed",
        failure_reason=check.message,
        caveats=case.caveats,
        duration_s=_elapsed(start),
        checks=(check,),
    )


def _static_checks(
    case: CaseConfig,
    engine_cls: type[Engine],
    *,
    enabled: bool,
    checks: list[CheckResult],
) -> None:
    if enabled and (case.checks.check_discovery or case.checks.check_torch_free_discovery):
        result = check_discovery(
            case.engine,
            case.policy,
            case.backend,
            torch_free=case.checks.check_torch_free_discovery,
        )
        if not case.checks.check_discovery:
            result = result.model_copy(update={"name": "torch_free_discovery"})
        checks.append(result)
        if case.checks.check_discovery and not case.checks.check_torch_free_discovery:
            checks.append(_skipped("torch_free_discovery", "Disabled by case configuration."))
    else:
        checks.extend((
            _skipped("discovery", "Disabled by case configuration or --skip-checks."),
            _skipped("torch_free_discovery", "Disabled by case configuration or --skip-checks."),
        ))
    checks.append(
        check_environment_integrity(engine_cls)
        if enabled and case.checks.check_environment
        else _skipped("environment_integrity", "Disabled by case configuration or --skip-checks."),
    )


def _close_checks(model: object | None, benchmark: object | None, errors: list[str]) -> list[CheckResult]:
    model_errors = [e for e in errors if e.startswith("model close failed")]
    gym_errors = [e for e in errors if e.startswith("gym close failed")]
    return [
        _skipped("model_close", "No Runtime model was loaded.")
        if model is None
        else CheckResult(
            name="model_close",
            status="failed" if model_errors else "passed",
            message="; ".join(model_errors) if model_errors else "Runtime model resources closed.",
        ),
        _skipped("gym_teardown", "No benchmark gym was constructed.")
        if benchmark is None
        else CheckResult(
            name="gym_teardown",
            status="failed" if gym_errors else "passed",
            message="; ".join(gym_errors) if gym_errors else "Benchmark gym resources closed.",
        ),
    ]


def _run_case(  # noqa: PLR0912, PLR0914, PLR0915  # This is the ordered single-pass case state machine.
    case: CaseConfig,
    *,
    engine: type[Engine],
    checkpoint: Path,
    revision: str,
    workspace: Path,
    skip_checks: bool,
    skip_benchmark: bool,
) -> CaseResult:
    start = time.perf_counter()
    checks: list[CheckResult] = []
    package = None
    model = None
    gym = None
    sample = latency = benchmark = None
    case_metrics: dict[str, object] = {}
    quality: QualityGateStatus = "not_configured"
    expected_chunk = case.expected_chunk_size
    enabled = case.checks.enabled and not skip_checks
    baseline = child_process_ids() if enabled and case.checks.check_worker_teardown else None
    try:
        _static_checks(case, engine, enabled=enabled, checks=checks)
        export_start = time.perf_counter()
        try:
            target = workspace / "exports" / case.id
            if target.parent.is_symlink() or target.is_symlink():
                raise ValueError("Export workspace contains a symlink.")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                shutil.rmtree(target)
            raw = engine.export(checkpoint, target, backend=case.backend, **dict(case.export_options))
            package = Path(raw).expanduser()
            if package.is_symlink() or not package.is_dir():
                raise ValueError("Engine.export() returned a non-directory package.")
            package = package.resolve(strict=True)
            checks.append(
                CheckResult(
                    name="export",
                    status="passed",
                    message="Export produced a package.",
                    duration_ms=_elapsed_ms(export_start),
                ),
            )
        except Exception as error:  # noqa: BLE001  # Export errors remain case-local.
            checks.append(_failed("export", export_start, error, private_paths=(str(checkpoint), str(workspace))))
        if package is None:
            _append_skips(
                checks,
                ("manifest", "export_verification", "load", "sample_inputs", "model_io", "latency", "benchmark"),
                "Export failed.",
            )
            quality, gate = _quality(case, None)
            checks.append(gate)
        else:
            if enabled and case.checks.check_manifest:
                manifest = check_manifest(package, case.policy, expected_chunk_size=expected_chunk)
                checks.append(manifest)
                if expected_chunk is None and manifest.status == "passed":
                    value = manifest.metrics.get("manifest_chunk_size")
                    expected_chunk = value if isinstance(value, int) and not isinstance(value, bool) else None
            else:
                checks.append(_skipped("manifest", "Disabled by case configuration or --skip-checks."))
            from physicalai.engine import Engine  # noqa: PLC0415

            load_start = time.perf_counter()
            try:
                model = Engine.load(package, policy_name=case.policy, device=case.device, **dict(case.model_kwargs))
                checks.append(
                    CheckResult(
                        name="load",
                        status="passed",
                        message="Runtime model loaded.",
                        duration_ms=_elapsed_ms(load_start),
                    ),
                )
            except Exception as error:  # noqa: BLE001  # Continue cleanup after load failure.
                checks.append(_failed("load", load_start, error, private_paths=(str(package), str(checkpoint))))
            if model is None:
                _append_skips(
                    checks,
                    ("export_verification", "sample_inputs", "model_io", "latency", "benchmark"),
                    "Runtime model failed to load.",
                )
                quality, gate = _quality(case, None)
                checks.append(gate)
            else:
                sample, latency, benchmark, gym, quality, case_metrics = _post_load(
                    case,
                    model,
                    package,
                    workspace,
                    enabled=enabled,
                    skip_benchmark=skip_benchmark,
                    expected_chunk=expected_chunk,
                    checks=checks,
                )
    except Exception as error:  # noqa: BLE001  # Isolate all unexpected errors to this case.
        checks.append(_failed("case_execution", start, error, private_paths=(str(checkpoint), str(workspace))))
    finally:
        before = child_process_ids() if baseline is not None else None
        errors = _close_resources(model, gym)
        checks.extend(_close_checks(model, gym, errors))
        after = child_process_ids() if baseline is not None else None
        active = None if before is None or after is None else before | after
        checks.append(
            check_worker_teardown(baseline, active)
            if baseline is not None
            else _skipped("worker_teardown", "Disabled by case configuration or --skip-checks."),
        )
    checks.append(_tier3(case, package, model, sample, expected_chunk, enabled=enabled))
    if not any(check.name == "quality_gate" for check in checks):
        quality, gate = _quality(case, None)
        checks.append(gate)
    runtime = getattr(model, "device", case.device) if model is not None else case.device
    device = runtime.strip() if isinstance(runtime, str) and runtime.strip() else case.device
    return _case_result(case, revision, start, checks, quality, device, latency, benchmark, case_metrics)


def _run_sources(
    config: SuiteConfig,
    names: Sequence[str],
    *,
    workspace: Path,
    base_dir: Path,
) -> tuple[dict[str, tuple[Path, str]], dict[str, str]]:
    resolved: dict[str, tuple[Path, str]] = {}
    errors: dict[str, str] = {}
    for name in names:
        try:
            resolved[name] = resolve_source(name, config.sources[name], work_root=workspace, base_dir=base_dir)
        except Exception as error:  # noqa: BLE001  # Failed source is a hard failure for every dependent case.
            errors[name] = redact_diagnostic(str(error))
            logger.warning("E2E source %s failed: %s", name, errors[name])
    return resolved, errors


def run_suite(
    config: SuiteConfig,
    *,
    base_dir: str | Path,
    work_dir: str | Path | None = None,
    output_path: str | Path | None = None,
    case_ids: Sequence[str] | None = None,
    engine_filter: str | None = None,
    skip_checks: bool = False,
    skip_benchmark: bool = False,
) -> SuiteReport:
    """Execute selected cases and aggregate their versioned results.

    Returns:
        Suite report with execution, quality-gate, and paired-comparison status.

    """
    start = time.perf_counter()
    selected = select_cases(config, case_ids=case_ids, engine_filter=engine_filter)
    engines, failures = _preflight(selected)
    source_names = list(dict.fromkeys(case.source for case in selected if case.id not in failures))
    base = Path(base_dir).expanduser().resolve(strict=True)
    with _workspace(work_dir) as workspace:
        sources, source_errors = _run_sources(config, source_names, workspace=workspace, base_dir=base)
        results: list[CaseResult] = []
        for case in selected:
            if case.id in failures:
                results.append(_failed_case(case, "engine_preflight", failures[case.id], start))
            elif case.source in source_errors:
                results.append(_failed_case(case, "source_resolution", source_errors[case.source], start))
            else:
                checkpoint, revision = sources[case.source]
                try:
                    result = _run_case(
                        case,
                        engine=engines[case.engine],
                        checkpoint=checkpoint,
                        revision=revision,
                        workspace=workspace,
                        skip_checks=skip_checks,
                        skip_benchmark=skip_benchmark,
                    )
                except Exception as error:  # noqa: BLE001  # Preserve suite progress after final report errors.
                    result = _failed_case(
                        case,
                        "case_execution",
                        f"{type(error).__name__}: {redact_diagnostic(str(error), (str(checkpoint), str(workspace)))}",
                        start,
                    )
                results.append(result)
    report = SuiteReport(
        suite_name=config.name,
        description=config.description,
        duration_s=_elapsed(start),
        cases=tuple(results),
        paired_comparisons=compute_paired_comparisons(selected, results),
        summary={
            "total_cases": len(results),
            "passed_cases": sum(c.status == "passed" for c in results),
            "failed_cases": sum(c.status == "failed" for c in results),
            "execution_failures": sum(c.execution_status == "failed" for c in results),
            "quality_gate_failures": sum(c.quality_gate_status == "failed" for c in results),
            "source_count": len(source_names),
            "selected_case_ids": [c.id for c in selected],
            "checks_skipped": skip_checks,
            "benchmark_skipped": skip_benchmark,
        },
    )
    if output_path is not None:
        report.write(output_path)
    return report


__all__ = ["run_suite", "select_cases"]
