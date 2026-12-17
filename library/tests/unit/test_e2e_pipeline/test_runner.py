# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Single-pass runner, fail-closed preflight, facade, and CLI tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from physicalai.engine import Engine
from physicalai.inference.data.features import InferenceFeature, InferenceFeatureDtype, InferenceFeatureType

from tests.e2e_pipeline.config import (
    BenchmarkConfig,
    CaseConfig,
    ChecksConfig,
    LatencyConfig,
    LocalSourceConfig,
    SuiteConfig,
)
from tests.e2e_pipeline.report import CheckResult
from tests.e2e_pipeline.runner import run_suite
from tests.e2e_pipeline.suite import ValidationSuite


class _Model:
    def __init__(self, marker: str) -> None:
        self.marker = marker
        self.device = "cpu"
        self.chunk_size = 2
        self.input_features = [
            InferenceFeature(InferenceFeatureType.STATE, (3,), "state", InferenceFeatureDtype.FLOAT32)
        ]
        self.closed = False

    def reset(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def _suite(tmp_path: Path, *, backends: tuple[str, ...] = ("native", "openvino")) -> SuiteConfig:
    source_dir = tmp_path / "checkpoint"
    source_dir.mkdir(exist_ok=True)
    cases = tuple(
        CaseConfig(
            id=f"case-{backend}",
            engine="fake-engine",
            policy="tiny",
            source="shared-source",
            backend=backend,
            latency=LatencyConfig(warmup_iters=1, max_iters=1),
        )
        for backend in backends
    )
    return SuiteConfig(
        name="runner-test",
        sources={"shared-source": LocalSourceConfig(path="./checkpoint")},
        cases=cases,
    )


def _patch_engine(
    monkeypatch: pytest.MonkeyPatch,
    *,
    export_fail: set[str] | None = None,
    models: list[_Model] | None = None,
) -> list[str]:
    export_calls: list[str] = []
    failing = export_fail or set()

    class FakeEngine:
        @classmethod
        def export(cls, _source: object, output_dir: Path, *, backend: str, **_kwargs: object) -> Path:
            export_calls.append(output_dir.name)
            if output_dir.name in failing:
                raise RuntimeError(f"intentional export failure for {output_dir.name}")
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "artifact.bin").write_bytes(b"stub")
            return output_dir

    def load(package: Path, **_kwargs: object) -> _Model:
        model = _Model(package.name)
        if models is not None:
            models.append(model)
        return model

    monkeypatch.setattr(Engine, "names", classmethod(lambda cls: ["fake-engine"]))
    monkeypatch.setattr(Engine, "get", classmethod(lambda cls, _name: FakeEngine))
    monkeypatch.setattr(Engine, "load", staticmethod(load))
    return export_calls


def test_runner_single_pass_resolves_shared_source_once_and_closes_models(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import tests.e2e_pipeline.runner as runner

    models: list[_Model] = []
    exports = _patch_engine(monkeypatch, models=models)
    latency_calls: list[str] = []
    actual_resolve = runner.resolve_source
    source_calls: list[str] = []

    def count_source(name: str, *args: object, **kwargs: object) -> tuple[Path, str]:
        source_calls.append(name)
        return actual_resolve(name, *args, **kwargs)  # type: ignore[arg-type]

    def latency(model: _Model, _package: Path, _config: LatencyConfig, _sample: object) -> dict[str, object]:
        latency_calls.append(model.marker)
        return {"num_iters": 1, "median_iter_time": 0.001, "rss_scope": "host_process_only"}

    monkeypatch.setattr(runner, "resolve_source", count_source)
    monkeypatch.setattr("tests.e2e_pipeline.runner.measure_latency", latency)

    report = run_suite(
        _suite(tmp_path),
        base_dir=tmp_path,
        work_dir=tmp_path / "work",
        skip_checks=True,
        skip_benchmark=True,
    )

    assert report.passed
    assert exports == ["case-native", "case-openvino"]
    assert latency_calls == ["case-native", "case-openvino"]
    assert source_calls == ["shared-source"]
    assert len(models) == 2 and all(model.closed for model in models)
    assert all(case.status == "passed" for case in report.cases)
    assert all(case.latency is not None for case in report.cases)
    assert all(case.device == "cpu" for case in report.cases)
    assert all(case.requested_device == "auto" for case in report.cases)


def test_static_checks_share_one_discovery_call_for_both_probe_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    import tests.e2e_pipeline.runner as case_runner

    case = CaseConfig(
        id="combined-discovery",
        engine="fake-engine",
        policy="tiny",
        source="source",
        backend="native",
        checks=ChecksConfig(check_environment=False),
        latency={"enabled": False},
    )
    calls: list[bool] = []

    def discovery(_engine: str, _policy: str, _backend: str, *, torch_free: bool) -> CheckResult:
        calls.append(torch_free)
        return CheckResult(name="discovery", status="passed", message="mock", metrics={"torch_free": torch_free})

    monkeypatch.setattr(case_runner, "check_discovery", discovery)
    checks: list[CheckResult] = []
    case_runner._static_checks(case, object, enabled=True, checks=checks)  # type: ignore[arg-type]

    assert calls == [True]
    assert [check.name for check in checks] == ["discovery", "environment_integrity"]
    assert checks[0].metrics["torch_free"] is True


def test_runner_isolates_export_failure_and_continues_other_cases(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    models: list[_Model] = []
    _patch_engine(monkeypatch, export_fail={"case-native"}, models=models)
    monkeypatch.setattr(
        "tests.e2e_pipeline.runner.measure_latency",
        lambda *_args: {"num_iters": 1, "median_iter_time": 0.001},
    )

    report = run_suite(
        _suite(tmp_path),
        base_dir=tmp_path,
        work_dir=tmp_path / "work",
        skip_checks=True,
        skip_benchmark=True,
    )

    by_id = {case.id: case for case in report.cases}
    assert by_id["case-native"].status == "failed"
    assert "intentional export failure" in (by_id["case-native"].failure_reason or "")
    assert by_id["case-openvino"].status == "passed"


def test_runner_rejects_nonfinite_latency_without_poisoning_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import physicalai.benchmark.performance as performance

    _patch_engine(monkeypatch, models=[])

    class FakeLatency:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def run(self, model: _Model, _inputs: list[dict[str, Any]]) -> dict[str, float | int]:
            if model.marker == "case-native":
                return {"num_iters": 1, "median_iter_time": float("nan")}
            return {"num_iters": 1, "median_iter_time": 0.001}

    monkeypatch.setattr(performance, "InferenceLatencyBenchmark", FakeLatency)
    report = run_suite(
        _suite(tmp_path),
        base_dir=tmp_path,
        work_dir=tmp_path / "work",
        skip_checks=True,
        skip_benchmark=True,
    )
    by_id = {case.id: case for case in report.cases}

    assert by_id["case-native"].status == "failed"
    assert "finite" in str(by_id["case-native"].failure_reason).lower()
    assert by_id["case-openvino"].status == "passed"
    assert "NaN" not in report.to_json()
    assert "Infinity" not in report.to_json()


def test_quality_gate_failure_does_not_change_execution_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import tests.e2e_pipeline.runner as case_steps

    _patch_engine(monkeypatch)
    monkeypatch.setattr(
        case_steps,
        "_benchmark",
        lambda *_args, **_kwargs: (
            None,
            {"aggregate": {"success_rate": 40.0}},
            40.0,
            CheckResult(name="benchmark", status="passed", message="mock benchmark"),
        ),
    )
    base = _suite(tmp_path, backends=("native",))
    raw_case = base.cases[0]
    configured_case = CaseConfig(
        **{
            **raw_case.model_dump(),
            "benchmark": BenchmarkConfig(kind="pusht", num_episodes=1),
            "latency": {"enabled": False},
            "min_success_rate": 80.0,
        }
    )
    suite = SuiteConfig(name=base.name, sources=base.sources, cases=(configured_case,))

    report = run_suite(
        suite,
        base_dir=tmp_path,
        work_dir=tmp_path / "work",
        skip_checks=True,
    )

    case = report.cases[0]
    assert case.status == "failed"
    assert case.execution_status == "passed"
    assert case.quality_gate_status == "failed"
    assert report.execution_status == "passed"
    assert report.quality_gate_status == "failed"


def test_engine_preflight_fails_before_resolving_sources(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import tests.e2e_pipeline.runner as runner

    suite = _suite(tmp_path, backends=("native",))
    monkeypatch.setattr(Engine, "names", classmethod(lambda cls: []))
    monkeypatch.setattr(runner, "resolve_source", lambda *_args, **_kwargs: pytest.fail("must not resolve source"))

    report = run_suite(suite, base_dir=tmp_path, work_dir=tmp_path / "work")

    assert report.execution_status == "failed"
    assert "source work was not started" in (report.cases[0].failure_reason or "")


def test_validation_suite_preserves_yaml_parent_for_relative_local_sources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    suite_dir = tmp_path / "config"
    suite_dir.mkdir()
    (suite_dir / "checkpoint").mkdir()
    yaml_file = suite_dir / "suite.yaml"
    yaml_file.write_text(
        """
schema_version: 1
name: relative-base
sources: { model: { kind: local, path: ./checkpoint } }
cases: [{ id: local, engine: fake-engine, policy: tiny, source: model, backend: native, latency: { enabled: false } }]
""",
        encoding="utf-8",
    )
    _patch_engine(monkeypatch)
    monkeypatch.setattr(
        "tests.e2e_pipeline.runner.measure_latency",
        lambda *_args: {"num_iters": 1, "median_iter_time": 0.001},
    )
    suite = ValidationSuite.from_yaml(yaml_file)

    assert suite.base_dir == suite_dir.resolve()
    assert [case.id for case in suite.select_cases(case_ids=["local"])] == ["local"]
    with pytest.raises(ValueError, match="Unknown suite case"):
        suite.select_cases(case_ids=["missing"])
    report = suite.run(
        work_dir=tmp_path / "work",
        case_ids=["local"],
        skip_checks=True,
        skip_benchmark=True,
    )
    assert report.passed


def test_cli_main_dispatches_arguments_and_returns_report_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tests.e2e_pipeline import __main__ as cli
    from tests.e2e_pipeline.report import SuiteReport

    seen: dict[str, object] = {}

    class FakeSuite:
        @classmethod
        def from_yaml(cls, path: Path) -> FakeSuite:
            seen["suite"] = path
            return cls()

        def run(self, **kwargs: object) -> SuiteReport:
            seen.update(kwargs)
            return SuiteReport(
                suite_name="cli",
                summary={"passed_cases": 0, "total_cases": 0},
            )

    monkeypatch.setattr(cli, "ValidationSuite", FakeSuite)
    code = cli.main(
        [
            "--suite",
            str(tmp_path / "suite.yaml"),
            "--case",
            "one",
            "--case",
            "two",
            "--engine",
            "fake",
            "--work-dir",
            str(tmp_path / "work"),
            "--output",
            str(tmp_path / "report.json"),
            "--skip-checks",
            "--skip-benchmark",
        ]
    )
    output = capsys.readouterr().out

    assert code == 0
    assert "Suite status=passed" in output
    assert seen["case_ids"] == ["one", "two"]
    assert seen["engine_filter"] == "fake"
    assert seen["skip_checks"] is True
    assert seen["skip_benchmark"] is True


def test_validation_suite_run_writes_report_and_cli_module_help(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import subprocess
    import sys

    _patch_engine(monkeypatch)
    monkeypatch.setattr(
        "tests.e2e_pipeline.runner.measure_latency",
        lambda *_args: {"num_iters": 1, "median_iter_time": 0.001},
    )
    config = _suite(tmp_path, backends=("native",))
    suite = ValidationSuite(config, base_dir=tmp_path)
    output = tmp_path / "report.json"
    report = suite.run(
        work_dir=tmp_path / "work",
        output_path=output,
        skip_checks=True,
        skip_benchmark=True,
    )
    assert report.passed
    assert output.is_file()

    result = subprocess.run(
        [sys.executable, "-m", "tests.e2e_pipeline", "--help"],
        cwd=Path(__file__).resolve().parents[3],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "--suite" in result.stdout
    assert "--skip-checks" in result.stdout
