# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Modular engine, package, verification, and model I/O checks."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
from physicalai.engine import BundledPatches, BundledProject, Environment, GitProject, SyncProfile
from physicalai.inference.data.features import InferenceFeature, InferenceFeatureDtype, InferenceFeatureType
from physicalai.inference.manifest import ComponentSpec, Manifest, ModelSpec, PolicySpec

from tests.e2e_pipeline.checks import (
    check_discovery,
    check_environment_integrity,
    check_export_verification,
    check_manifest,
    check_model_io,
)


def _feature(ftype: InferenceFeatureType, shape: tuple[int, ...], name: str) -> ComponentSpec:
    return ComponentSpec.from_class(
        InferenceFeature,
        ftype=ftype,
        shape=shape,
        name=name,
        dtype=InferenceFeatureDtype.FLOAT32,
    )


def _write_manifest(
    package: Path,
    *,
    chunk: int = 8,
    trimmer: int | None = None,
    action_rank: int = 2,
) -> None:
    package.mkdir(parents=True, exist_ok=True)
    postprocessors = []
    if trimmer is not None:
        postprocessors.append(
            ComponentSpec(
                class_path="physicalai.inference.postprocessors.ActionChunkTrimmer",
                init_args={"n_action_steps": trimmer},
            )
        )
    manifest = Manifest(
        policy=PolicySpec(name="act"),
        model=ModelSpec(
            input_features=[_feature(InferenceFeatureType.STATE, (3,), "state")],
            output_features=[
                _feature(InferenceFeatureType.ACTION, (chunk, 2) if action_rank == 2 else (chunk,), "action")
            ],
            postprocessors=postprocessors,
        ),
    )
    manifest.save(package / "manifest.json")


class _FakeModel:
    def __init__(self) -> None:
        self.chunk_size = 2
        self._actions: list[np.ndarray] = []

    def reset(self) -> None:
        self._actions.clear()

    def predict_action_chunk(self, _sample: dict[str, object]) -> np.ndarray:
        actions = np.ones((2, 3), dtype=np.float32)
        self._actions = [row for row in actions]
        return actions

    def select_action(self, _sample: dict[str, object]) -> np.ndarray:
        if not self._actions:
            self._actions = [np.zeros(3, dtype=np.float32) for _ in range(self.chunk_size)]
        return self._actions.pop(0)


def test_discovery_checks_engine_policy_backend_and_fresh_torch_free_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from physicalai.engine import Engine

    class FakeEngine:
        @classmethod
        def policies(cls) -> list[str]:
            return ["act"]

        @classmethod
        def capabilities(cls, _policy: str) -> SimpleNamespace:
            return SimpleNamespace(export_formats=("native",))

    calls: list[list[str]] = []

    def fake_run(command: list[str], **_kwargs: object) -> SimpleNamespace:
        calls.append(command)
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(Engine, "names", classmethod(lambda cls: ["fake"]))
    monkeypatch.setattr(Engine, "get", classmethod(lambda cls, _name: FakeEngine))
    monkeypatch.setattr("tests.e2e_pipeline.checks.subprocess.run", fake_run)

    result = check_discovery("fake", "act", "native", torch_free=True)

    assert result.status == "passed"
    assert result.metrics["torch_free"] is True
    assert calls and calls[0][1:3] == ["-I", "-c"]


def test_discovery_rejects_missing_policy_and_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    from physicalai.engine import Engine

    class FakeEngine:
        @classmethod
        def policies(cls) -> list[str]:
            return ["act"]

        @classmethod
        def capabilities(cls, _policy: str) -> SimpleNamespace:
            return SimpleNamespace(export_formats=("native",))

    monkeypatch.setattr(Engine, "names", classmethod(lambda cls: ["fake"]))
    monkeypatch.setattr(Engine, "get", classmethod(lambda cls, _name: FakeEngine))
    assert check_discovery("fake", "missing", "native", torch_free=False).status == "failed"
    assert check_discovery("fake", "act", "openvino", torch_free=False).status == "failed"


def test_environment_without_isolated_workers_is_skipped() -> None:
    class FakeEngine:
        @classmethod
        def environments(cls) -> tuple[()]:
            return ()

    result = check_environment_integrity(FakeEngine)  # type: ignore[arg-type]
    assert result.status == "skipped"
    assert result.metrics["environments"] == 0


def test_bundled_environment_runs_uv_lock_check_without_cutoff(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname="e2e-check"\nversion="0.1.0"\n', encoding="utf-8")
    (root / "uv.lock").write_text("version = 1\nrevision = 3\n", encoding="utf-8")
    environment = Environment(
        source=BundledProject(root),
        profiles={"cpu": SyncProfile()},
        owner="fake",
    )

    class FakeEngine:
        @classmethod
        def environments(cls) -> tuple[Environment, ...]:
            return (environment,)

    calls: list[tuple[list[str], dict[str, str]]] = []

    def fake_run(command: list[str], *, env: dict[str, str], **_kwargs: object) -> SimpleNamespace:
        calls.append((command, env))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("tests.e2e_pipeline.checks.shutil.which", lambda _name: "/usr/bin/uv")
    monkeypatch.setattr("tests.e2e_pipeline.checks.subprocess.run", fake_run)
    monkeypatch.setenv("UV_EXCLUDE_NEWER", "7 days")

    result = check_environment_integrity(FakeEngine)  # type: ignore[arg-type]

    assert result.status == "passed"
    assert calls[0][0] == ["/usr/bin/uv", "lock", "--check"]
    assert "UV_EXCLUDE_NEWER" not in calls[0][1]


def test_git_environment_checks_commit_and_patch_sha_pins_without_checkout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    patch_dir = tmp_path / "patches"
    patch_dir.mkdir()
    (patch_dir / "fix.patch").write_text("diff --git a/a b/a\n", encoding="utf-8")
    patches = BundledPatches(patch_dir, files=("fix.patch",), tree="c" * 40)
    environment = Environment(
        source=GitProject("https://github.com/example/project.git", "a" * 40, patches=patches),
        owner="fake",
    )

    class FakeEngine:
        @classmethod
        def environments(cls) -> tuple[Environment, ...]:
            return (environment,)

    monkeypatch.setattr(
        "tests.e2e_pipeline.checks.subprocess.run",
        lambda *_args, **_kwargs: pytest.fail("Git integrity checks must not clone repositories."),
    )
    result = check_environment_integrity(FakeEngine)  # type: ignore[arg-type]

    assert result.status == "passed"
    git_detail = result.metrics["environments"][0]  # type: ignore[index]
    assert git_detail["revision"] == "a" * 40
    assert git_detail["patch_files"] == 1


def test_manifest_checks_action_rank_and_chunk_trimmer(tmp_path: Path) -> None:
    package = tmp_path / "package"
    _write_manifest(package, chunk=8, trimmer=4)

    result = check_manifest(package, "act", expected_chunk_size=4)

    assert result.status == "passed"
    assert result.metrics["action_shape"] == [8, 2]
    assert result.metrics["manifest_chunk_size"] == 4
    assert check_manifest(package, "act", expected_chunk_size=8).status == "failed"

    rank_one = tmp_path / "rank-one"
    _write_manifest(rank_one, action_rank=1)
    assert check_manifest(rank_one, "act").status == "failed"


def test_manifest_rejects_missing_input_features_and_symlinks(tmp_path: Path) -> None:
    package = tmp_path / "package"
    package.mkdir()
    manifest = Manifest(policy=PolicySpec(name="act"), model=ModelSpec())
    manifest.save(package / "manifest.json")
    assert check_manifest(package, "act").status == "failed"

    real = tmp_path / "real.json"
    real.write_text("{}", encoding="utf-8")
    (package / "manifest.json").unlink()
    (package / "manifest.json").symlink_to(real)
    assert check_manifest(package, "act").status == "failed"


def test_export_verification_checks_pass_fail_required_and_bundle_test_file(tmp_path: Path) -> None:
    package = tmp_path / "package"
    bundle = package / "act.lerobot-bundle"
    bundle.mkdir(parents=True)
    (bundle / "test.safetensors").write_bytes(b"test-vector")
    (bundle / "export.json").write_text(json.dumps({"tolerance": 0.01}), encoding="utf-8")
    (package / "manifest.json").write_text(
        json.dumps(
            {
                "model": {"artifacts": {"lerobot_bundle": "act.lerobot-bundle"}},
                "lerobot_bundle": {"tolerance": 0.01},
                "verification": {"passed": True, "max_error": 0.001, "tolerance": 0.01},
            }
        ),
        encoding="utf-8",
    )
    passing = check_export_verification(package, required=True)
    assert passing.status == "passed"
    assert passing.metrics["test_safetensors_present"] is True

    (package / "manifest.json").write_text(
        json.dumps({"verification": {"passed": False}, "model": {"artifacts": {}}}),
        encoding="utf-8",
    )
    assert check_export_verification(package).status == "failed"

    (package / "manifest.json").write_text(json.dumps({"model": {"artifacts": {}}}), encoding="utf-8")
    required = check_export_verification(package, required=True)
    assert required.status == "failed"
    assert "missing or unverified" in required.message


def test_export_verification_reads_package_json_block(tmp_path: Path) -> None:
    package = tmp_path / "package"
    package.mkdir()
    (package / "manifest.json").write_text(json.dumps({"model": {"artifacts": {}}}), encoding="utf-8")
    (package / "package.json").write_text(
        json.dumps({"export_verification": {"passed": True, "max_error": 0.001, "tolerance": 0.01}}),
        encoding="utf-8",
    )

    result = check_export_verification(package, required=True)

    assert result.status == "passed"
    assert result.metrics["verified"] is True


def test_export_verification_fails_above_tolerance_and_missing_test_vector(tmp_path: Path) -> None:
    package = tmp_path / "package"
    bundle = package / "tiny.lerobot-bundle"
    bundle.mkdir(parents=True)
    (bundle / "export.json").write_text(json.dumps({"tolerance": 0.01}), encoding="utf-8")
    (package / "manifest.json").write_text(
        json.dumps(
            {
                "model": {"artifacts": {"lerobot_bundle": "tiny.lerobot-bundle"}},
                "verification": {"passed": True, "max_error": 0.2, "tolerance": 0.01},
            }
        ),
        encoding="utf-8",
    )
    assert check_export_verification(package, required=True).status == "failed"


def test_worker_teardown_ignores_baseline_processes_and_reports_leaks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.e2e_pipeline import _isolation

    monkeypatch.setattr(_isolation, "_process_snapshot", lambda: {})
    monkeypatch.setattr(_isolation, "_wait_for_exit", lambda pids, **_kwargs: set())
    assert _isolation.check_worker_teardown({10, 11}, {10, 11}).status == "passed"

    monkeypatch.setattr(_isolation, "_wait_for_exit", lambda pids, **_kwargs: {12})
    failed = _isolation.check_worker_teardown({10, 11}, {10, 11, 12})
    assert failed.status == "failed"
    assert failed.metrics["remaining_workers"] == 1

    monkeypatch.setattr(_isolation, "_process_snapshot", lambda: None)
    assert _isolation.check_worker_teardown(set(), set()).status == "skipped"


def test_model_io_checks_queue_boundary_reset_and_nonfinite_values() -> None:
    sample = {"state": np.zeros((1, 3), dtype=np.float32)}
    model = _FakeModel()

    assert check_model_io(model, 2, sample, deterministic_reset=True).status == "passed"
    model.chunk_size = 3
    assert check_model_io(model, 2, sample).status == "failed"

    class BadModel(_FakeModel):
        def predict_action_chunk(self, _sample: dict[str, object]) -> np.ndarray:
            return np.full((2, 3), np.nan, dtype=np.float32)

    assert check_model_io(BadModel(), 2, sample).status == "failed"
