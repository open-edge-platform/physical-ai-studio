# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Single-pass pytest-native execution for each declarative E2E case."""

from __future__ import annotations

import contextlib
import importlib.util
import os
import random
import shutil
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeVar

import yaml

from .checks import (
    check_discovery,
    check_environment_integrity,
    check_export_verification,
    check_manifest,
    check_model_io,
    check_tier3_isolation,
    check_worker_teardown,
    child_process_ids,
)
from .metrics import (
    CaseResult,
    CheckResult,
    QualityGateStatus,
    build_sample_inputs,
    format_benchmark_results,
    measure_latency,
    redact,
)

if TYPE_CHECKING:
    from physicalai.benchmark.gyms.benchmark import Benchmark
    from physicalai.engine import Engine
    from physicalai.inference.model import InferenceModel

    from .config import BenchmarkConfig, CaseConfig
    from .conftest import E2EOptions

_T = TypeVar("_T")


def _ms(start: float) -> float:
    return max(0.0, (time.perf_counter() - start) * 1000.0)


def _step(
    checks: list[CheckResult],
    name: str,
    fn: Callable[[], _T],
    *,
    private_paths: tuple[str, ...] = (),
    metrics_fn: Callable[[_T], dict[str, object]] | None = None,
) -> _T | None:
    """Run one pipeline step, recording timing and redacted failure into ``checks``."""
    t0 = time.perf_counter()
    try:
        value = fn()
    except Exception as err:  # noqa: BLE001  # Keep step failures case-local for unified reporting.
        detail = redact(str(err), private_paths)
        msg = f"{name} failed: {type(err).__name__}" + (f": {detail}" if detail else "")
        checks.append(CheckResult(name, "failed", msg, _ms(t0)))
        return None
    metrics = metrics_fn(value) if metrics_fn is not None else {}
    checks.append(CheckResult(name, "passed", f"{name} passed.", _ms(t0), metrics))
    return value


@contextlib.contextmanager
def _libero_env(case_dir: Path) -> Iterator[None]:
    """Point LIBERO at an isolated per-case config.yaml and restore env/module globals on exit."""
    spec = importlib.util.find_spec("libero")
    if spec is None or spec.origin is None:
        raise ImportError("LIBERO is not installed; install the optional LIBERO dependencies.")
    pkg = Path(spec.origin).parent / "libero"
    cfg_dir, ds_dir = case_dir / "libero_config", case_dir / "libero_datasets"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    ds_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = cfg_dir / "config.yaml"
    cfg_file.write_text(
        yaml.safe_dump({
            "benchmark_root": str(pkg),
            "bddl_files": str(pkg / "bddl_files"),
            "init_states": str(pkg / "init_files"),
            "datasets": str(ds_dir),
            "assets": str(pkg / "assets"),
        }),
        encoding="utf-8",
    )
    old_env = {k: os.environ.get(k) for k in ("LIBERO_CONFIG_PATH", "MUJOCO_GL")}
    mod, missing = sys.modules.get("libero.libero"), object()
    old_attrs: dict[str, object] = (
        {k: getattr(mod, k, missing) for k in ("libero_config_path", "config_file")} if mod else {}
    )
    os.environ["LIBERO_CONFIG_PATH"] = str(cfg_dir)
    os.environ.setdefault("MUJOCO_GL", "egl")
    if mod is not None:
        mod.libero_config_path, mod.config_file = str(cfg_dir), str(cfg_file)  # type: ignore[attr-defined]
    try:
        yield
    finally:
        for k, v in old_env.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        if mod is not None:
            for k, attr_val in old_attrs.items():
                if attr_val is missing:
                    with contextlib.suppress(AttributeError):
                        delattr(mod, k)
                else:
                    setattr(mod, k, attr_val)


def _export_package(engine_cls: type[Engine], case: CaseConfig, checkpoint: Path, work_dir: Path) -> Path:
    target = work_dir / "exports" / case.id
    if target.parent.is_symlink() or target.is_symlink():
        raise ValueError("Export workspace contains a symlink.")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        shutil.rmtree(target)
    raw = Path(engine_cls.export(checkpoint, target, backend=case.backend, **dict(case.export_options))).expanduser()
    if raw.is_symlink() or not raw.is_dir():
        raise ValueError("Engine.export() returned a non-directory or symlink package.")
    return raw.resolve(strict=True)


def _run_benchmark(
    case: CaseConfig,
    cfg: BenchmarkConfig,
    model: InferenceModel,
    work_dir: Path,
) -> tuple[Benchmark, dict[str, object], float]:
    case_dir = work_dir / "cases" / case.id
    case_dir.mkdir(parents=True, exist_ok=True)
    video_dir = case_dir / "videos" if cfg.record_mode != "none" else None
    if video_dir is not None:
        video_dir.mkdir(parents=True, exist_ok=True)
    random.seed(cfg.seed)
    for mod_name, attr in (("numpy.random", "seed"), ("torch", "manual_seed")):
        if callable(fn := getattr(sys.modules.get(mod_name), attr, None)):
            fn(cfg.seed)
    bench: Benchmark | None = None
    try:
        if cfg.kind == "pusht":
            from physicalai.benchmark.gyms import PushTBenchmark  # noqa: PLC0415

            bench = PushTBenchmark(
                num_episodes=cfg.num_episodes,
                num_envs=1,
                seed=cfg.seed,
                max_steps=cfg.effective_max_steps or 300,
                record_mode=cfg.record_mode,
                video_dir=video_dir,
                show_progress=False,
            )
            results = bench.evaluate(model, continue_on_error=False)
        else:
            from physicalai.benchmark.gyms import LiberoBenchmark  # noqa: PLC0415

            with _libero_env(case_dir):
                bench = LiberoBenchmark(
                    task_suite=cfg.task_suite or "libero_spatial",
                    task_ids=list(cfg.task_ids) if cfg.task_ids is not None else None,
                    num_episodes=cfg.num_episodes,
                    max_steps=cfg.max_steps,
                    seed=cfg.seed,
                    observation_height=cfg.observation_height,
                    observation_width=cfg.observation_width,
                    record_mode=cfg.record_mode,
                    video_dir=video_dir,
                )
                results = bench.evaluate(model, continue_on_error=False)
        if isinstance(results.metadata, Mapping) and results.metadata.get("failed_tasks"):
            raise RuntimeError(f"Benchmark tasks failed: {results.metadata['failed_tasks']}")
        payload, rate = format_benchmark_results(results, cfg)
    except Exception:
        for gym in getattr(bench, "gyms", ()) if bench is not None else ():
            if callable(close := getattr(gym, "close", None)):
                with contextlib.suppress(Exception):
                    close()
        raise
    return bench, payload, rate


def _close_all(
    model: InferenceModel | None,
    bench: Benchmark | None,
    baseline_pids: set[int] | None,
) -> list[CheckResult]:
    out: list[CheckResult] = []
    before = child_process_ids() if baseline_pids is not None else None
    if model is not None:
        _step(out, "model_close", model.close)
    if bench is not None:
        errs: list[str] = []
        for gym in getattr(bench, "gyms", ()):
            if callable(getattr(gym, "close", None)):
                try:
                    gym.close()
                except Exception as err:  # noqa: BLE001
                    errs.append(redact(str(err)))
        out.append(CheckResult("gym_teardown", "failed" if errs else "passed", "; ".join(errs) or "Gyms closed."))
    after = child_process_ids() if baseline_pids is not None else None
    if baseline_pids is not None:
        out.append(check_worker_teardown(baseline_pids, None if before is None or after is None else before | after))
    return out


def _execute_case(
    case: CaseConfig,
    *,
    work_dir: Path,
    get_engine: Callable[[str], type[Engine]],
    get_source: Callable[[str], tuple[Path, str]],
    options: E2EOptions,
) -> CaseResult:
    from physicalai.engine import Engine  # noqa: PLC0415

    started, checks = time.perf_counter(), list[CheckResult]()
    enabled = case.checks.enabled and not options.skip_checks
    revision = "unknown"
    package: Path | None = None
    model: InferenceModel | None = None
    bench: Benchmark | None = None
    sample: dict[str, object] | None = None
    latency: dict[str, object] | None = None
    benchmark_payload: dict[str, object] | None = None
    rate: float | None = None
    expected_chunk = case.expected_chunk_size
    case_metrics: dict[str, object] = {}

    engine_cls = _step(checks, "engine_preflight", lambda: get_engine(case.engine))
    resolved = _step(checks, "source_resolution", lambda: get_source(case.source)) if engine_cls is not None else None
    baseline_pids = (
        child_process_ids() if resolved is not None and enabled and case.checks.check_worker_teardown else None
    )

    try:
        if engine_cls is not None and resolved is not None:
            checkpoint, revision = resolved
            if enabled and (case.checks.check_discovery or case.checks.check_torch_free_discovery):
                checks.append(
                    check_discovery(
                        case.engine,
                        case.policy,
                        case.backend,
                        torch_free=case.checks.check_torch_free_discovery,
                    ),
                )
            if enabled and case.checks.check_environment:
                checks.append(check_environment_integrity(engine_cls))

            package = _step(
                checks,
                "export",
                lambda: _export_package(engine_cls, case, checkpoint, work_dir),
                private_paths=(str(checkpoint), str(work_dir)),
            )

        if package is not None:
            if enabled and case.checks.check_manifest:
                m_res = check_manifest(package, case.policy, expected_chunk_size=expected_chunk)
                checks.append(m_res)
                if (
                    expected_chunk is None
                    and m_res.status == "passed"
                    and isinstance(mc := m_res.metrics.get("manifest_chunk_size"), int)
                    and not isinstance(mc, bool)
                ):
                    expected_chunk = mc
            model = _step(
                checks,
                "load",
                lambda: Engine.load(package, policy_name=case.policy, device=case.device, **dict(case.model_kwargs)),
                private_paths=(str(package),),
            )

        if package is not None and model is not None:
            if enabled:
                checks.append(
                    check_export_verification(
                        package,
                        required=case.checks.require_export_verification,
                        verified_on_load=case.model_kwargs.get("verify") is True,
                    ),
                )
            prompt = next(
                (
                    v
                    for v in (case.latency.task_prompt, case.export_options.get("task"), case.model_kwargs.get("task"))
                    if isinstance(v, str) and v.strip()
                ),
                None,
            )
            if case.latency.enabled or (enabled and (case.checks.check_model_io or case.checks.require_tier3)):
                sample = _step(
                    checks,
                    "sample_inputs",
                    lambda: build_sample_inputs(getattr(model, "input_features", ()), task_prompt=prompt),
                    metrics_fn=lambda s: {"input_count": len(s)},
                )
            raw_chunk = expected_chunk or getattr(model, "chunk_size", None)
            chunk = (
                raw_chunk if isinstance(raw_chunk, int) and not isinstance(raw_chunk, bool) and raw_chunk > 0 else None
            )
            if chunk is not None:
                case_metrics["chunk_size"] = chunk
            if enabled and case.checks.check_model_io:
                checks.append(
                    check_model_io(model, chunk, sample, deterministic_reset=case.checks.deterministic_reset)
                    if sample is not None and chunk is not None
                    else CheckResult("model_io", "failed", "Model I/O inputs or chunk size unavailable."),
                )
            if case.latency.enabled:
                if sample is None:
                    checks.append(CheckResult("latency", "failed", "Latency sample unavailable."))
                else:
                    sample_ref = sample
                    model_ref = model
                    pkg_ref = package

                    def _run_lat() -> dict[str, object]:
                        model_ref.reset()
                        return measure_latency(model_ref, pkg_ref, case.latency, sample_ref)

                    latency = _step(checks, "latency", _run_lat, private_paths=(str(package),), metrics_fn=dict)
            if case.benchmark is not None and not options.skip_benchmark:
                bench_cfg = case.benchmark
                model_ref = model
                b_out = _step(
                    checks,
                    "benchmark",
                    lambda: _run_benchmark(case, bench_cfg, model_ref, work_dir),
                    private_paths=(str(work_dir),),
                    metrics_fn=lambda r: agg if isinstance(agg := r[1].get("aggregate"), dict) else {},
                )
                if b_out is not None:
                    bench, benchmark_payload, rate = b_out
    finally:
        if resolved is not None:
            checks.extend(_close_all(model, bench, baseline_pids))

    if enabled and case.checks.require_tier3 and package is not None and model is not None and sample is not None:
        chunk = expected_chunk or getattr(model, "chunk_size", None)
        checks.append(
            check_tier3_isolation(
                package,
                case.policy,
                case.device,
                sample,
                chunk,
                model_kwargs=case.model_kwargs,
                timeout_s=case.checks.tier3_timeout_s,
            )
            if isinstance(chunk, int) and not isinstance(chunk, bool) and chunk > 0
            else CheckResult("tier3_isolation", "failed", "No valid Tier-3 chunk size."),
        )

    if case.min_success_rate is not None and rate is not None:
        q_ok = rate >= case.min_success_rate
        q_check: Literal["passed", "failed"] = "passed" if q_ok else "failed"
        q_status: QualityGateStatus = q_check
        checks.append(
            CheckResult(
                "quality_gate",
                q_check,
                "Success rate met floor." if q_ok else "Success rate below floor.",
                metrics={"success_rate": rate, "min_success_rate": case.min_success_rate},
                scope="quality",
            ),
        )
    else:
        q_status = "not_configured"

    case_metrics["benchmark_available"] = benchmark_payload is not None
    exec_status: Literal["passed", "failed"] = (
        "failed" if any(c.scope == "execution" and c.status == "failed" for c in checks) else "passed"
    )
    overall: Literal["passed", "failed"] = "failed" if exec_status == "failed" or q_status == "failed" else "passed"
    runtime_dev = getattr(model, "device", case.device) if model is not None else case.device
    device = runtime_dev.strip() if isinstance(runtime_dev, str) and runtime_dev.strip() else case.device
    return CaseResult(
        id=case.id,
        engine=case.engine,
        policy=case.policy,
        backend=case.backend,
        device=device,
        requested_device=case.device,
        revision=revision,
        status=overall,
        execution_status=exec_status,
        quality_gate_status=q_status,
        failure_reason=next((c.message for c in checks if c.status == "failed"), None),
        caveats=case.caveats,
        duration_s=round(max(0.0, time.perf_counter() - started), 3),
        checks=tuple(checks),
        latency=latency,
        benchmark=benchmark_payload,
        metrics=case_metrics,
    )


def test_e2e_case(
    e2e_case: CaseConfig,
    e2e_work_dir: Path,
    e2e_engine_cache: Callable[[str], type[Engine]],
    e2e_source_cache: Callable[[str], tuple[Path, str]],
    e2e_options: E2EOptions,
    e2e_record: Callable[[CaseConfig, CaseResult], None],
    record_property: Callable[[str, object], None],
) -> None:
    """Run one declarative E2E case end-to-end and record structured telemetry."""
    result = _execute_case(
        e2e_case,
        work_dir=e2e_work_dir,
        get_engine=e2e_engine_cache,
        get_source=e2e_source_cache,
        options=e2e_options,
    )
    e2e_record(e2e_case, result)
    record_property("device", result.device)
    record_property("execution_status", result.execution_status)
    record_property("quality_gate_status", result.quality_gate_status)
    if result.latency and "median_iter_time" in result.latency:
        record_property("median_iter_time", result.latency["median_iter_time"])
    if result.benchmark and isinstance(agg := result.benchmark.get("aggregate"), dict):
        record_property("success_rate", agg.get("success_rate"))
    assert result.status == "passed", result.failure_reason or f"Case {e2e_case.id} failed."
