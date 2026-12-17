# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Latency inputs, Wilson estimates, paired metrics, and report safety tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from physicalai.inference.data.features import InferenceFeature, InferenceFeatureDtype, InferenceFeatureType

from tests.e2e_pipeline.config import BenchmarkConfig, CaseConfig
from tests.e2e_pipeline.metrics import (
    build_sample_inputs,
    compute_paired_comparisons,
    format_benchmark_results,
    wilson_interval_pct,
)
from tests.e2e_pipeline.report import CaseResult, CheckResult, SuiteReport, redact_diagnostic


def test_build_sample_inputs_uses_runtime_feature_metadata_and_prompt() -> None:
    features = [
        InferenceFeature(InferenceFeatureType.STATE, (3,), "state", InferenceFeatureDtype.FLOAT32),
        InferenceFeature(InferenceFeatureType.VISUAL, (3, 8, 8), "images.top", InferenceFeatureDtype.UINT8),
        InferenceFeature(InferenceFeatureType.LANGUAGE, (), "task", InferenceFeatureDtype.STRING),
    ]
    sample = build_sample_inputs(features, task_prompt="pick up the block")

    state = sample["state"]
    images = sample["images"]
    assert isinstance(state, np.ndarray)
    assert isinstance(images, dict)
    top = images["top"]
    assert isinstance(top, np.ndarray)
    assert state.shape == (1, 3)
    assert top.shape == (1, 3, 8, 8)
    assert sample["task"] == ["pick up the block"]
    assert state.dtype == np.float32
    assert top.dtype == np.uint8


def test_build_sample_inputs_requires_task_for_language_and_rejects_bad_dtype() -> None:
    language = InferenceFeature(InferenceFeatureType.LANGUAGE, (), "task", InferenceFeatureDtype.STRING)
    with pytest.raises(ValueError, match="task_prompt"):
        build_sample_inputs([language])

    class UnsupportedFeature:
        name = "unknown"
        shape = (2,)
        ftype = InferenceFeatureType.STATE
        dtype = "complex64"

    with pytest.raises(ValueError, match="Unsupported Runtime feature dtype"):
        build_sample_inputs([UnsupportedFeature()])  # type: ignore[list-item]


def test_latency_sample_copies_are_independent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import physicalai.benchmark.performance as performance

    from tests.e2e_pipeline.config import LatencyConfig
    from tests.e2e_pipeline.metrics import measure_latency

    seen: list[dict[str, object]] = []

    class FakeLatency:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def run(self, _model: object, samples: list[dict[str, object]]) -> dict[str, float | int]:
            seen.extend(samples)
            samples[0]["images"]["front"].fill(42)  # type: ignore[index,union-attr]
            return {"num_iters": 1, "median_iter_time": 0.01}

    monkeypatch.setattr(performance, "InferenceLatencyBenchmark", FakeLatency)
    package = tmp_path / "export"
    package.mkdir()
    model = SimpleNamespace()
    sample = {"images": {"front": np.zeros((1, 3, 4, 4), dtype=np.uint8)}}
    metrics = measure_latency(model, package, LatencyConfig(warmup_iters=1, max_iters=2), sample)  # type: ignore[arg-type]

    assert len(seen) == 3
    assert seen[1]["images"]["front"].sum() == 0  # type: ignore[index,union-attr]
    assert metrics["rss_scope"] == "host_process_only"
    assert metrics["artifact_size_mb"] == 0.0


def test_wilson_interval_handles_edge_counts_and_rejects_bad_counts() -> None:
    assert wilson_interval_pct(0, 0) == (0.0, 0.0)
    lower, upper = wilson_interval_pct(5, 10)
    assert lower < 50.0 < upper
    assert wilson_interval_pct(10, 10)[1] == 100.0
    with pytest.raises(ValueError, match="Invalid binomial counts"):
        wilson_interval_pct(11, 10)


def test_benchmark_result_format_is_finite_and_reports_wilson_ci() -> None:
    task = SimpleNamespace(
        task_id="pusht_0",
        task_name="PushT",
        n_episodes=2,
        success_rate=50.0,
        avg_reward=0.5,
        avg_episode_length=20.0,
        avg_fps=40.0,
        per_episode_data=[
            {"episode_idx": 0, "seed": 100, "success": True, "sum_reward": 1.0, "max_reward": 1.0, "episode_length": 20, "fps": 40.0},
            {"episode_idx": 1, "seed": 101, "success": False, "sum_reward": 0.0, "max_reward": 0.0, "episode_length": 20, "fps": 40.0},
        ],
    )
    payload, success_rate = format_benchmark_results(
        SimpleNamespace(task_results=[task]),
        BenchmarkConfig(kind="pusht", num_episodes=2, seed=100),
    )

    assert success_rate == 50.0
    assert payload["aggregate"]["n_episodes"] == 2  # type: ignore[index]
    assert payload["tasks"][0]["wilson_95_ci_pct"]  # type: ignore[index]

    task.avg_reward = float("inf")
    with pytest.raises(ValueError, match="finite"):
        format_benchmark_results(SimpleNamespace(task_results=[task]), BenchmarkConfig(kind="pusht", num_episodes=2))


def _case(case_id: str, backend: str, *, seed: int = 100) -> CaseConfig:
    return CaseConfig(
        id=case_id,
        engine="lerobot",
        policy="act",
        source="shared",
        backend=backend,
        benchmark=BenchmarkConfig(kind="pusht", num_episodes=2, seed=seed),
        latency={"enabled": False},
    )


def _case_result(case: CaseConfig, success: tuple[bool, bool]) -> CaseResult:
    assert case.benchmark is not None
    episodes = [
        {"episode_idx": index, "seed": case.benchmark.seed + index, "success": succeeded, "sum_reward": float(succeeded)}
        for index, succeeded in enumerate(success)
    ]
    rate = sum(success) * 50.0
    return CaseResult(
        id=case.id,
        engine=case.engine,
        policy=case.policy,
        backend=case.backend,
        device="CPU",
        revision="local",
        status="passed",
        execution_status="passed",
        benchmark={"tasks": [{"task_id": "pusht_0", "per_episode": episodes}]},
    )


def test_paired_comparisons_match_seeds_across_backends() -> None:
    native = _case("native", "native")
    ov = _case("ov", "openvino")
    comparisons = compute_paired_comparisons(
        [native, ov],
        [_case_result(native, (True, False)), _case_result(ov, (True, True))],
    )

    assert len(comparisons) == 1
    assert comparisons[0].matched_seeds == (100, 101)
    assert comparisons[0].candidate_success_rate == 100.0
    assert comparisons[0].sr_diff_pct == 50.0
    assert comparisons[0].candidate_only_succeeded == 1


def test_report_round_trip_finite_json_redaction_and_symlink_rejection(tmp_path: Path) -> None:
    report = SuiteReport(
        suite_name="safe-report",
        cases=(
            CaseResult(
                id="one",
                engine="lerobot",
                policy="act",
                backend="native",
                device="CPU",
                revision="local",
                status="failed",
                execution_status="failed",
                failure_reason=f"load failed at {tmp_path}/checkpoint HF_TOKEN=hf_{'x' * 40}",
                checks=(CheckResult(name="load", status="failed", message="failed /home/user/private"),),
            ),
        ),
    )
    payload = report.to_json()
    assert "HF_TOKEN=<redacted>" in payload
    assert str(tmp_path) not in payload
    assert "hf_x" not in payload
    assert SuiteReport.from_dict(json.loads(payload)) == report

    path = tmp_path / "report.json"
    report.write(path)
    assert SuiteReport.read(path) == report
    link = tmp_path / "report-link.json"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="symbolic link"):
        SuiteReport.read(link)


def test_report_rejects_nan_inf_and_status_mismatch(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="finite"):
        CheckResult(name="bad", status="passed", metrics={"latency": float("nan")})

    report = SuiteReport(suite_name="safe")
    payload = report.to_dict()
    payload["status"] = "failed"
    with pytest.raises(ValueError, match="statuses"):
        SuiteReport.from_dict(payload)

    bad_json = tmp_path / "nan.json"
    bad_json.write_text('{"schema_version": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="readable finite JSON"):
        SuiteReport.read(bad_json)


def test_redactor_removes_absolute_paths_and_tokens() -> None:
    message = redact_diagnostic("failed /mnt/private/checkpoint HF_TOKEN=secret-token")
    assert "/mnt/private" not in message
    assert "<path>" in message
    assert "secret-token" not in message
