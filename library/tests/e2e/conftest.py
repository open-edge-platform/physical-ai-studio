# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pytest hooks and session fixtures for the declarative E2E validation suite."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from .config import CaseConfig, SuiteConfig
from .metrics import CaseResult, SuiteReport, compute_paired_comparisons, redact
from .sources import resolve_source

if TYPE_CHECKING:
    from collections.abc import Callable

    from physicalai.engine import Engine


@dataclass(frozen=True)
class E2EOptions:
    """Resolved CLI flags for an E2E pytest session."""

    skip_checks: bool
    skip_benchmark: bool


@dataclass
class _SessionState:
    suite: SuiteConfig
    base_dir: Path
    started: float = field(default_factory=time.perf_counter)
    cases: list[CaseConfig] = field(default_factory=list)
    results: list[CaseResult] = field(default_factory=list)
    report: SuiteReport | None = None
    report_path: Path | None = None


def _load_state(config: pytest.Config) -> _SessionState | None:
    if (state := getattr(config, "_e2e_state", None)) is not None:
        return state
    suite_path: Path | None = config.getoption("--e2e-suite")
    if suite_path is None:
        return None
    resolved = suite_path.expanduser()
    suite = SuiteConfig.from_yaml(resolved)
    if (episodes := config.getoption("--e2e-episodes")) is not None:
        if episodes < 1:
            raise pytest.UsageError("--e2e-episodes must be >= 1.")
        suite = suite.model_copy(
            update={
                "cases": tuple(
                    c.model_copy(update={"benchmark": c.benchmark.model_copy(update={"num_episodes": episodes})})
                    if c.benchmark is not None
                    else c
                    for c in suite.cases
                ),
            },
        )
    state = _SessionState(suite=suite, base_dir=resolved.absolute().parent.resolve(strict=True))
    config._e2e_state = state  # type: ignore[attr-defined]  # noqa: SLF001
    return state


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    """Collect ``test_suite.py`` only when ``--e2e-suite`` is passed (and skip offline contracts then)."""
    has_suite = config.getoption("--e2e-suite") is not None
    if collection_path.name == "test_suite.py" and not has_suite:
        return True
    if collection_path.name == "test_contracts.py" and has_suite:
        return not any("test_contracts.py" in str(arg) for arg in config.args)
    return None


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Parametrize ``test_e2e_case`` directly from ``--e2e-suite`` YAML."""
    if "e2e_case" not in metafunc.fixturenames or (state := _load_state(metafunc.config)) is None:
        return
    marks = [pytest.mark.e2e, pytest.mark.integration, pytest.mark.slow, pytest.mark.requires_download]
    metafunc.parametrize("e2e_case", [pytest.param(case, id=case.id, marks=marks) for case in state.suite.cases])


@pytest.fixture(scope="session")
def e2e_options(pytestconfig: pytest.Config) -> E2EOptions:
    """Return skip flags passed to pytest."""
    return E2EOptions(
        skip_checks=bool(pytestconfig.getoption("--e2e-skip-checks")),
        skip_benchmark=bool(pytestconfig.getoption("--e2e-skip-benchmark")),
    )


@pytest.fixture(scope="session")
def e2e_work_dir(pytestconfig: pytest.Config, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return validated ``--e2e-work-dir`` or a fresh session temp directory."""
    requested: Path | None = pytestconfig.getoption("--e2e-work-dir")
    if requested is None:
        return tmp_path_factory.mktemp("physicalai-e2e").resolve()
    candidate = requested.expanduser()
    if candidate.is_symlink():
        raise ValueError("--e2e-work-dir must not be a symbolic link.")
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate.resolve(strict=True)


@pytest.fixture(scope="session")
def e2e_engine_cache() -> Callable[[str], type[Engine]]:
    """Preflight and cache Engine classes once per session (fails before resolving sources)."""
    from physicalai.engine import Engine  # noqa: PLC0415

    classes: dict[str, type[Engine]] = {}
    installed: set[str] | None = None

    def _get(name: str) -> type[Engine]:
        nonlocal installed
        if name not in classes:
            installed = installed if installed is not None else set(Engine.names())
            if name not in installed:
                raise LookupError(f"Engine {name!r} is not registered; source work was not started.")
            classes[name] = Engine.get(name)
        return classes[name]

    return _get


@pytest.fixture(scope="session")
def e2e_source_cache(pytestconfig: pytest.Config, e2e_work_dir: Path) -> Callable[[str], tuple[Path, str]]:
    """Resolve each shared suite source once per session and cache failures."""
    state = _load_state(pytestconfig)
    cache: dict[str, tuple[Path, str] | RuntimeError] = {}

    def _resolve(name: str) -> tuple[Path, str]:
        if name in cache:
            entry = cache[name]
            if isinstance(entry, RuntimeError):
                raise entry
            return entry
        if state is None:
            raise RuntimeError("e2e_source_cache requires --e2e-suite.")
        try:
            cache[name] = resolve_source(
                name, state.suite.sources[name], work_root=e2e_work_dir, base_dir=state.base_dir
            )
        except Exception as error:
            failure = RuntimeError(f"Source {name!r} failed: {redact(str(error))}")
            cache[name] = failure
            raise failure from error
        return cache[name]  # type: ignore[return-value]

    return _resolve


@pytest.fixture(scope="session")
def e2e_record(pytestconfig: pytest.Config) -> Callable[[CaseConfig, CaseResult], None]:
    """Record one finished case for session-end paired comparisons and JSON reporting."""
    state = _load_state(pytestconfig)

    def _record(case: CaseConfig, result: CaseResult) -> None:
        if state is not None:
            state.cases.append(case)
            state.results.append(result)

    return _record


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:  # noqa: ARG001
    """Compute paired comparisons and write ``--e2e-report`` when configured."""
    state: _SessionState | None = getattr(session.config, "_e2e_state", None)
    if state is None or not state.results:
        return
    report = SuiteReport(
        suite_name=state.suite.name,
        description=state.suite.description,
        duration_s=round(max(0.0, time.perf_counter() - state.started), 3),
        cases=tuple(state.results),
        paired_comparisons=compute_paired_comparisons(state.cases, state.results),
        summary={
            "total_cases": len(state.results),
            "passed_cases": sum(c.status == "passed" for c in state.results),
            "failed_cases": sum(c.status == "failed" for c in state.results),
            "execution_failures": sum(c.execution_status == "failed" for c in state.results),
            "quality_gate_failures": sum(c.quality_gate_status == "failed" for c in state.results),
            "selected_case_ids": [c.id for c in state.cases],
            "checks_skipped": bool(session.config.getoption("--e2e-skip-checks")),
            "benchmark_skipped": bool(session.config.getoption("--e2e-skip-benchmark")),
        },
    )
    state.report = report
    if (output := session.config.getoption("--e2e-report")) is not None:
        state.report_path = report.write(output)


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter, exitstatus: int, config: pytest.Config) -> None:  # noqa: ARG001
    """Print a concise one-line E2E summary in pytest's footer."""
    state: _SessionState | None = getattr(config, "_e2e_state", None)
    if state is None or state.report is None:
        return
    r = state.report
    line = (
        f"E2E suite={r.suite_name} status={r.status} execution={r.execution_status} "
        f"quality={r.quality_gate_status} ({r.summary['passed_cases']}/{r.summary['total_cases']} passed, "
        f"{len(r.paired_comparisons)} paired)"
    )
    terminalreporter.write_line(f"{line} report={state.report_path}" if state.report_path else line)
