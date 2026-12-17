# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Fast, offline contract tests for the E2E suite schema, checks, sources, metrics, and runner."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from physicalai.benchmark.gyms.results import BenchmarkResults, TaskResult
from physicalai.engine import BundledPatches, BundledProject, Engine, Environment, GitProject, SyncProfile
from physicalai.inference.data.features import InferenceFeature, InferenceFeatureDtype, InferenceFeatureType
from physicalai.inference.manifest import ComponentSpec, Manifest, ModelSpec, PolicySpec
from pydantic import ValidationError

from tests.e2e import checks as e2e_checks
from tests.e2e.config import BenchmarkConfig, CaseConfig, HubSourceConfig, LatencyConfig, LocalSourceConfig, SuiteConfig
from tests.e2e.conftest import E2EOptions
from tests.e2e.metrics import (
    CaseResult,
    CheckResult,
    SuiteReport,
    build_sample_inputs,
    compute_paired_comparisons,
    format_benchmark_results,
    measure_latency,
    redact,
    wilson_interval_pct,
)
from tests.e2e.sources import resolve_source
from tests.e2e.test_suite import _execute_case

_SHA = "a" * 40


def _suite_payload() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "name": "offline-suite",
        "sources": {"local_src": {"kind": "local", "path": "./ckpt"}},
        "cases": [{"id": "case_1", "policy": "act", "source": "local_src", "backend": "native"}],
    }


def _write_manifest(pkg: Path, *, action_shape: tuple[int, ...] = (8, 2), trimmer: int | None = None) -> None:
    pkg.mkdir(parents=True, exist_ok=True)
    posts = (
        [
            ComponentSpec(
                class_path="physicalai.inference.postprocessors.ActionChunkTrimmer",
                init_args={"n_action_steps": trimmer},
            )
        ]
        if trimmer is not None
        else []
    )
    Manifest(
        policy=PolicySpec(name="act"),
        model=ModelSpec(
            input_features=[
                ComponentSpec.from_class(
                    InferenceFeature,
                    ftype=InferenceFeatureType.STATE,
                    shape=(3,),
                    name="state",
                    dtype=InferenceFeatureDtype.FLOAT32,
                )
            ],
            output_features=[
                ComponentSpec.from_class(
                    InferenceFeature,
                    ftype=InferenceFeatureType.ACTION,
                    shape=action_shape,
                    name="action",
                    dtype=InferenceFeatureDtype.FLOAT32,
                )
            ],
            postprocessors=posts,
        ),
    ).save(pkg / "manifest.json")


def test_lerobot_tier_a_yaml_loads_all_12_pinned_cases() -> None:
    suite = SuiteConfig.from_yaml(Path(__file__).parent / "configs" / "lerobot_tier_a.yaml")
    by_id = {c.id: c for c in suite.cases}

    assert len(suite.cases) == 12
    assert {c.policy for c in suite.cases} == {"act", "diffusion", "smolvla", "pi05"}
    assert all(c.checks.require_tier3 for c in suite.cases if c.backend == "openvino")
    assert all(c.checks.require_export_verification for c in suite.cases if c.backend != "native")
    assert by_id["pi05_libero_openvino"].latency.max_duration_ms == 600_000
    assert by_id["pi05_libero_openvino"].checks.tier3_timeout_s == 600.0
    assert by_id["act_pusht_native"].benchmark is not None
    assert by_id["act_pusht_native"].benchmark.num_episodes == 50


@pytest.mark.parametrize("bad_id", [".", "..", "../escape", "a/b", "has.dot"])
def test_config_rejects_reserved_and_unsafe_ids(bad_id: str) -> None:
    payload = _suite_payload()
    payload["cases"][0]["id"] = bad_id
    with pytest.raises(ValidationError):
        SuiteConfig.model_validate(payload)

    payload = _suite_payload()
    payload["sources"] = {bad_id: {"kind": "local", "path": "./ckpt"}}
    payload["cases"][0]["source"] = bad_id
    with pytest.raises(ValidationError):
        SuiteConfig.model_validate(payload)


def test_config_validation_invariants_and_default_isolation(tmp_path: Path) -> None:
    # min_success_rate requires a benchmark
    payload = _suite_payload()
    payload["cases"][0]["min_success_rate"] = 50.0
    with pytest.raises(ValidationError, match="benchmark"):
        SuiteConfig.model_validate(payload)

    # Floating Hub revision rejected
    payload = _suite_payload()
    payload["sources"]["hub"] = {"kind": "hub", "repo_id": "org/model", "revision": "main"}
    payload["cases"][0]["source"] = "hub"
    with pytest.raises(ValidationError):
        SuiteConfig.model_validate(payload)

    # Non-finite values rejected
    payload = _suite_payload()
    payload["cases"][0]["export_options"] = {"x": float("inf")}
    with pytest.raises(ValidationError, match="finite"):
        SuiteConfig.model_validate(payload)

    # Defaults deep-copied without aliasing & benchmark defaults do not leak onto benchmark=None cases
    payload = _suite_payload()
    payload["defaults"] = {"model_kwargs": {"ov": {"threads": 2}}, "benchmark": {"seed": 7}}
    payload["cases"] = [
        {
            "id": "c1",
            "policy": "act",
            "source": "local_src",
            "backend": "native",
            "model_kwargs": {"ov": {"dev": "CPU"}},
        },
        {"id": "c2", "policy": "act", "source": "local_src", "backend": "native"},
    ]
    suite = SuiteConfig.model_validate(payload)
    assert suite.cases[0].benchmark is None
    assert suite.cases[0].model_kwargs == {"ov": {"threads": 2, "dev": "CPU"}}
    suite.cases[0].model_kwargs["ov"]["threads"] = 99  # type: ignore[index]
    assert suite.cases[1].model_kwargs["ov"]["threads"] == 2  # type: ignore[index]

    # Symlink YAML rejected
    real = tmp_path / "suite.yaml"
    real.write_text("schema_version: 1\nname: s\nsources: {}\ncases: []\n", encoding="utf-8")
    link = tmp_path / "link.yaml"
    link.symlink_to(real)
    with pytest.raises(ValueError, match="regular, non-symlink"):
        SuiteConfig.from_yaml(link)


def test_sources_local_overlap_escape_symlink_and_hub_allowlist(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import huggingface_hub

    base = tmp_path / "suite"
    src = base / "ckpt"
    src.mkdir(parents=True)
    (src / "config.json").write_text('{"chunk_size": 8}', encoding="utf-8")

    # Local directory staging + non-mutating overrides
    staged, rev = resolve_source(
        "local_src",
        LocalSourceConfig(path="./ckpt", config_overrides={"n_action_steps": 4}),
        work_root=tmp_path / "work",
        base_dir=base,
    )
    assert rev == "local"
    assert json.loads((staged / "config.json").read_text(encoding="utf-8")) == {"chunk_size": 8, "n_action_steps": 4}
    assert json.loads((src / "config.json").read_text(encoding="utf-8")) == {"chunk_size": 8}

    # Single regular .ckpt file supported
    ckpt_file = base / "policy.ckpt"
    ckpt_file.write_bytes(b"weights")
    staged_file, _ = resolve_source(
        "ckpt_file", LocalSourceConfig(path="policy.ckpt"), work_root=tmp_path / "work", base_dir=base
    )
    assert staged_file.is_file() and staged_file.read_bytes() == b"weights"

    # Rejects reserved source names, relative escapes, and overlapping source/staging paths
    for bad_name in (".", ".."):
        with pytest.raises(ValueError, match="Source name"):
            resolve_source(bad_name, LocalSourceConfig(path="./ckpt"), work_root=tmp_path / "work", base_dir=base)
    with pytest.raises(ValueError, match="escapes"):
        resolve_source("esc", LocalSourceConfig(path="../outside"), work_root=tmp_path / "work", base_dir=base)
    with pytest.raises(ValueError, match="overlaps"):
        resolve_source("overlap", LocalSourceConfig(path="."), work_root=base / "work", base_dir=base)

    # Pinned Hub allowlist + blob-only symlinks
    hub = tmp_path / "hub"
    repo = hub / "models--org--m"
    snap = repo / "snapshots" / _SHA
    (repo / "blobs").mkdir(parents=True)
    snap.mkdir(parents=True)
    blob = repo / "blobs" / "abc"
    blob.write_bytes(b"safe")
    (snap / "weights.safetensors").symlink_to(blob)
    (snap / "bad.pkl").write_bytes(b"skip")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **_kw: str(snap))
    hub_staged, hub_rev = resolve_source(
        "hub_src", HubSourceConfig(repo_id="org/m", revision=_SHA), work_root=tmp_path / "work", base_dir=base
    )
    assert hub_rev == f"org/m@{_SHA}"
    assert (hub_staged / "weights.safetensors").read_bytes() == b"safe"
    assert not (hub_staged / "bad.pkl").exists()


def test_checks_manifest_rank2_verification_env_and_tier3_stdin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Manifest: rank-2 + trimmer passes; rank-1 & rank-3 fail
    _write_manifest(tmp_path / "ok", action_shape=(8, 2), trimmer=4)
    assert e2e_checks.check_manifest(tmp_path / "ok", "act", expected_chunk_size=4).status == "passed"
    for bad_shape in ((8,), (1, 8, 2)):
        pkg = tmp_path / f"rank_{len(bad_shape)}"
        _write_manifest(pkg, action_shape=bad_shape)
        assert e2e_checks.check_manifest(pkg, "act").status == "failed"

    # Export verification: non-bundle with verify=True must NOT pass without a persisted verification block
    non_bundle = tmp_path / "non_bundle"
    non_bundle.mkdir()
    (non_bundle / "manifest.json").write_text(json.dumps({"model": {"artifacts": {}}}), encoding="utf-8")
    assert e2e_checks.check_export_verification(non_bundle, required=True, verified_on_load=True).status == "failed"

    # Bundle with test.safetensors + tolerance + verified_on_load passes
    bundle_pkg = tmp_path / "bundle_pkg"
    bdir = bundle_pkg / "act.lerobot-bundle"
    bdir.mkdir(parents=True)
    (bdir / "test.safetensors").write_bytes(b"vec")
    (bdir / "export.json").write_text(json.dumps({"tolerance": 1e-4}), encoding="utf-8")
    (bundle_pkg / "manifest.json").write_text(
        json.dumps({"model": {"artifacts": {"lerobot_bundle": "act.lerobot-bundle"}}}), encoding="utf-8"
    )
    assert e2e_checks.check_export_verification(bundle_pkg, required=True, verified_on_load=True).status == "passed"

    # Git & Bundled environment checks
    patch_dir = tmp_path / "patches"
    patch_dir.mkdir()
    (patch_dir / "p.patch").write_text("diff\n", encoding="utf-8")
    git_env = Environment(
        source=GitProject(
            "https://example.com/r.git", _SHA, patches=BundledPatches(patch_dir, files=("p.patch",), tree=_SHA)
        ),
        owner="fake",
    )
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "pyproject.toml").write_text('[project]\nname="x"\nversion="0.1.0"\n', encoding="utf-8")
    (proj / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    bun_env = Environment(source=BundledProject(proj), profiles={"cpu": SyncProfile()}, owner="fake")

    class FakeEnvEngine:
        @classmethod
        def environments(cls) -> tuple[Environment, ...]:
            return (git_env, bun_env)

    monkeypatch.setattr(e2e_checks.shutil, "which", lambda _n: "/usr/bin/uv")
    monkeypatch.setattr(e2e_checks.subprocess, "run", lambda *_a, **_kw: SimpleNamespace(returncode=0, stderr=""))
    assert e2e_checks.check_environment_integrity(FakeEnvEngine).status == "passed"  # type: ignore[arg-type]

    # Tier-3 sends large payload via stdin, not argv
    seen: dict[str, Any] = {}

    class FakeProc:
        pid = os.getpid()
        returncode = 0

        def communicate(self, *, input: bytes, timeout: float) -> tuple[None, None]:
            seen["stdin_len"] = len(input)
            return None, None

        def poll(self) -> int:
            return 0

    monkeypatch.setattr(e2e_checks.subprocess, "Popen", lambda cmd, **kw: (seen.update(cmd=cmd), FakeProc())[1])
    monkeypatch.setattr(e2e_checks, "_session_pids", lambda _sid: set())
    res = e2e_checks.check_tier3_isolation(
        bundle_pkg, "act", "CPU", {"images": {"top": np.zeros((128, 128, 3), dtype=np.uint8)}}, 2, model_kwargs={}
    )
    assert res.status == "passed"
    assert seen["stdin_len"] > 64 * 1024
    assert all(len(arg) < 64 * 1024 for arg in seen["cmd"])

    # Worker teardown ignores host Inductor helpers but fails on leaked workers
    monkeypatch.setattr(e2e_checks, "_proc_snapshot", lambda: {})
    monkeypatch.setattr(e2e_checks, "_is_host_helper", lambda pid: pid == 101)
    monkeypatch.setattr(e2e_checks, "_wait_exit", lambda pids, **_kw: pids)
    assert e2e_checks.check_worker_teardown({10}, {10, 101}).status == "passed"
    assert e2e_checks.check_worker_teardown({10}, {10, 101, 202}).status == "failed"


def test_metrics_wilson_pairing_settings_and_redaction(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import physicalai.benchmark.performance as perf

    # Sample inputs from InferenceFeature
    feats = [
        InferenceFeature(InferenceFeatureType.STATE, (3,), "state", InferenceFeatureDtype.FLOAT32),
        InferenceFeature(InferenceFeatureType.VISUAL, (3, 8, 8), "images.top", InferenceFeatureDtype.UINT8),
        InferenceFeature(InferenceFeatureType.LANGUAGE, (), "task", InferenceFeatureDtype.STRING),
    ]
    sample = build_sample_inputs(feats, task_prompt="pick block")
    assert sample["task"] == ["pick block"]
    assert isinstance(sample["images"], dict) and sample["images"]["top"].shape == (1, 3, 8, 8)  # type: ignore[index]

    # Independent latency copies
    seen_samples: list[dict[str, Any]] = []

    class FakeLat:
        def __init__(self, **_kw: object) -> None:
            pass

        def run(self, _m: object, samples: list[dict[str, Any]]) -> dict[str, float | int]:
            seen_samples.extend(samples)
            samples[0]["state"].fill(9.0)
            return {"num_iters": 1, "median_iter_time": 0.01}

    monkeypatch.setattr(perf, "InferenceLatencyBenchmark", FakeLat)
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    lat = measure_latency(
        SimpleNamespace(),
        pkg,
        LatencyConfig(warmup_iters=1, max_iters=2),
        {"state": np.zeros((1, 3), dtype=np.float32)},
    )  # type: ignore[arg-type]
    assert len(seen_samples) == 3 and seen_samples[1]["state"].sum() == 0.0 and lat["rss_scope"] == "host_process_only"

    # Wilson CI & benchmark formatting (rejects bad episode_length)
    lo, hi = wilson_interval_pct(5, 10)
    assert lo < 50.0 < hi
    task = TaskResult(
        task_id="t0",
        task_name="PushT",
        n_episodes=2,
        success_rate=50.0,
        avg_reward=0.5,
        avg_episode_length=10.0,
        avg_fps=30.0,
        per_episode_data=[
            {
                "episode_idx": 0,
                "seed": 100,
                "success": True,
                "sum_reward": 1.0,
                "max_reward": 1.0,
                "episode_length": 10,
                "fps": 30.0,
            },
            {
                "episode_idx": 1,
                "seed": 101,
                "success": False,
                "sum_reward": 0.0,
                "max_reward": 0.0,
                "episode_length": 10,
                "fps": 30.0,
            },
        ],
    )
    payload, sr = format_benchmark_results(
        BenchmarkResults(task_results=[task]), BenchmarkConfig(kind="pusht", num_episodes=2, seed=100)
    )
    assert sr == 50.0
    task.per_episode_data[0]["episode_length"] = True
    with pytest.raises(ValueError, match="episode_length"):
        format_benchmark_results(
            BenchmarkResults(task_results=[task]), BenchmarkConfig(kind="pusht", num_episodes=2, seed=100)
        )

    # Paired comparisons require identical max_steps & observation dims
    c_nat = CaseConfig(
        id="nat",
        policy="act",
        source="s",
        backend="native",
        benchmark=BenchmarkConfig(kind="pusht", num_episodes=1, max_steps=300, seed=100),
    )
    c_ov = CaseConfig(
        id="ov",
        policy="act",
        source="s",
        backend="openvino",
        benchmark=BenchmarkConfig(kind="pusht", num_episodes=1, max_steps=300, seed=100),
    )
    c_diff = CaseConfig(
        id="ov_short",
        policy="act",
        source="s",
        backend="openvino",
        benchmark=BenchmarkConfig(kind="pusht", num_episodes=1, max_steps=150, seed=100),
    )
    res = [
        CaseResult(
            id=c.id,
            engine="lerobot",
            policy="act",
            backend=c.backend,
            device="cpu",
            status="passed",
            execution_status="passed",
            benchmark={
                "tasks": [
                    {
                        "task_id": "t0",
                        "per_episode": [{"episode_idx": 0, "seed": 100, "success": True, "sum_reward": 1.0}],
                    }
                ]
            },
        )
        for c in (c_nat, c_ov, c_diff)
    ]
    pairs = compute_paired_comparisons([c_nat, c_ov, c_diff], res)
    assert len(pairs) == 1 and pairs[0].candidate_case_id == "ov"

    # Redaction + finite JSON report write
    msg = redact(f"failed at {tmp_path}/ckpt HF_TOKEN=hf_{'x' * 40}")
    assert str(tmp_path) not in msg and "hf_x" not in msg and "<redacted>" in msg
    out = SuiteReport(suite_name="ok", cases=(res[0],)).write(tmp_path / "report.json")
    assert json.loads(out.read_text(encoding="utf-8"))["schema_version"] == 1


def test_execute_case_rejects_bad_export_path_and_separates_quality_gate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import tests.e2e.test_suite as suite_mod

    # 1. Rejected export path (regular file, not dir) must NOT reach Engine.load
    load_called = False

    class BadExportEngine:
        @classmethod
        def export(cls, _src: object, out: Path, **_kw: object) -> Path:
            f = out.parent / "not_a_dir.bin"
            f.write_bytes(b"bad")
            return f

    def fail_load(*_a: object, **_kw: object) -> object:
        nonlocal load_called
        load_called = True
        return object()

    monkeypatch.setattr(Engine, "load", staticmethod(fail_load))
    case = CaseConfig(
        id="bad_export", engine="fake", policy="act", source="s", backend="native", latency=LatencyConfig(enabled=False)
    )
    res = _execute_case(
        case,
        work_dir=tmp_path / "w1",
        get_engine=lambda _n: BadExportEngine,
        get_source=lambda _s: (tmp_path, "local"),
        options=E2EOptions(skip_checks=True, skip_benchmark=True),
    )  # type: ignore[arg-type,return-value]
    assert res.status == "failed" and not load_called

    # 2. Quality gate failure keeps execution_status="passed"
    class GoodEngine:
        @classmethod
        def export(cls, _src: object, out: Path, **_kw: object) -> Path:
            out.mkdir(parents=True, exist_ok=True)
            return out

    class FakeModel:
        device = "cpu"
        chunk_size = 2
        closed = False

        def reset(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    model = FakeModel()
    monkeypatch.setattr(Engine, "load", staticmethod(lambda *_a, **_kw: model))
    monkeypatch.setattr(
        suite_mod,
        "_run_benchmark",
        lambda *_a, **_kw: (None, {"aggregate": {"success_rate": 40.0}}, 40.0),
    )
    gated = CaseConfig(
        id="gated",
        engine="fake",
        policy="act",
        source="s",
        backend="native",
        benchmark=BenchmarkConfig(kind="pusht", num_episodes=1),
        min_success_rate=80.0,
        latency=LatencyConfig(enabled=False),
    )
    res2 = _execute_case(
        gated,
        work_dir=tmp_path / "w2",
        get_engine=lambda _n: GoodEngine,
        get_source=lambda _s: (tmp_path, "local"),
        options=E2EOptions(skip_checks=True, skip_benchmark=False),
    )  # type: ignore[arg-type,return-value]
    assert (
        res2.execution_status == "passed"
        and res2.quality_gate_status == "failed"
        and res2.status == "failed"
        and model.closed
    )
