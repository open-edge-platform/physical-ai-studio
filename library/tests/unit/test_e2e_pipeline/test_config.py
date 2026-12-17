# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Configuration validation and immutable-default tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from tests.e2e_pipeline.config import SuiteConfig

_COMMIT = "a" * 40


def _payload() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "name": "unit-suite",
        "sources": {"local_source": {"kind": "local", "path": "./model"}},
        "cases": [{"id": "case-1", "policy": "act", "source": "local_source", "backend": "native"}],
    }


def test_pinned_sources_and_defaults_load_from_yaml(tmp_path: Path) -> None:
    payload = _payload()
    payload["sources"] = {
        "hub": {"kind": "hub", "repo_id": "org/model", "revision": _COMMIT},
        "train": {
            "kind": "train",
            "engine": "lerobot",
            "policy": "act",
            "dataset_repo_id": "org/dataset",
            "dataset_revision": _COMMIT,
            "device": "cpu",
        },
    }
    payload["cases"] = [{"id": "case-1", "policy": "act", "source": "hub", "backend": "native"}]
    path = tmp_path / "suite.yaml"
    import yaml

    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    suite = SuiteConfig.from_yaml(path)

    assert suite.schema_version == 1
    assert suite.cases[0].checks.enabled is True
    assert suite.cases[0].checks.check_discovery is True
    assert suite.cases[0].checks.check_torch_free_discovery is True
    assert suite.cases[0].benchmark is None
    assert suite.cases[0].latency.enabled is True


def test_lerobot_tier_a_config_has_all_pinned_cases_and_required_checks() -> None:
    path = Path(__file__).resolve().parents[2] / "e2e_pipeline" / "configs" / "lerobot_tier_a.yaml"
    suite = SuiteConfig.from_yaml(path)

    assert len(suite.cases) == 12
    assert {case.policy for case in suite.cases} == {"act", "diffusion", "smolvla", "pi05"}
    assert all(case.checks.enabled for case in suite.cases)
    assert all(case.checks.check_discovery for case in suite.cases)
    assert all(case.checks.check_torch_free_discovery for case in suite.cases)
    assert all(case.checks.check_environment for case in suite.cases)
    assert all(case.checks.check_manifest for case in suite.cases)
    assert all(case.checks.check_model_io for case in suite.cases)
    assert all(case.checks.check_worker_teardown for case in suite.cases)
    assert all(case.checks.deterministic_reset for case in suite.cases if case.policy == "act")
    assert all(
        case.checks.require_tier3
        for case in suite.cases
        if case.backend == "openvino"
    )
    assert all(
        case.checks.require_export_verification
        for case in suite.cases
        if case.backend == "openvino" or case.backend == "executorch_openvino"
    )
    assert suite.defaults.latency == {
        "enabled": True,
        "warmup_iters": 1,
        "max_iters": 5,
        "max_duration_ms": 180000,
    }
    by_id = {case.id: case for case in suite.cases}
    for case_id in (
        "smolvla_libero_openvino",
        "smolvla_libero_executorch_openvino",
        "pi05_libero_openvino",
        "pi05_libero_executorch_openvino",
    ):
        assert by_id[case_id].latency.max_iters == 3
    assert by_id["pi05_libero_openvino"].latency.max_duration_ms == 600000
    assert by_id["pi05_libero_executorch_openvino"].latency.max_duration_ms == 600000
    assert by_id["smolvla_libero_openvino"].checks.tier3_timeout_s == 300.0
    assert by_id["pi05_libero_openvino"].checks.tier3_timeout_s == 600.0
    assert by_id["smolvla_libero_openvino"].benchmark is not None


def test_config_rejects_bad_pins_ids_devices_and_unknown_sources() -> None:
    payload = _payload()
    payload["sources"] = {"hub": {"kind": "hub", "repo_id": "org/model", "revision": "main"}}
    payload["cases"][0]["source"] = "hub"
    with pytest.raises(ValidationError, match="40-character lowercase commit SHA"):
        SuiteConfig.model_validate(payload)

    payload = _payload()
    payload["cases"][0]["id"] = "../escape"
    with pytest.raises(ValidationError, match="Case id"):
        SuiteConfig.model_validate(payload)

    payload = _payload()
    payload["cases"][0]["device"] = "   "
    with pytest.raises(ValidationError, match="device must not be empty"):
        SuiteConfig.model_validate(payload)

    payload = _payload()
    payload["cases"][0]["source"] = "missing"
    with pytest.raises(ValidationError, match="unknown source"):
        SuiteConfig.model_validate(payload)


def test_config_rejects_nonfinite_nested_json_values() -> None:
    payload = _payload()
    payload["cases"][0]["export_options"] = {"gain": float("inf")}
    with pytest.raises(ValidationError, match="finite"):
        SuiteConfig.model_validate(payload)


def test_optional_benchmark_does_not_inherit_partial_suite_benchmark_defaults() -> None:
    payload = _payload()
    payload["defaults"] = {"benchmark": {"seed": 42, "record_mode": "none"}}
    suite = SuiteConfig.model_validate(payload)
    assert suite.cases[0].benchmark is None


def test_config_merges_nested_defaults_without_aliasing() -> None:
    payload = _payload()
    payload["defaults"] = {
        "model_kwargs": {"ov_config": {"precision": "f32", "threads": 2}},
        "checks": {"check_environment": False},
    }
    payload["cases"] = [
        {"id": "case-1", "policy": "act", "source": "local_source", "backend": "native", "model_kwargs": {"ov_config": {"device": "CPU"}}},
        {"id": "case-2", "policy": "act", "source": "local_source", "backend": "native"},
    ]
    suite = SuiteConfig.model_validate(payload)
    first, second = suite.cases

    assert first.model_kwargs == {"ov_config": {"precision": "f32", "threads": 2, "device": "CPU"}}
    assert second.model_kwargs == {"ov_config": {"precision": "f32", "threads": 2}}
    assert first.checks.check_environment is False
    assert second.checks.check_environment is False

    first.model_kwargs["ov_config"]["threads"] = 8  # type: ignore[index]
    assert second.model_kwargs["ov_config"]["threads"] == 2  # type: ignore[index]
    assert payload["defaults"]["model_kwargs"]["ov_config"]["threads"] == 2


def test_yaml_file_and_report_paths_reject_symlinks(tmp_path: Path) -> None:
    yaml_file = tmp_path / "suite.yaml"
    yaml_file.write_text("schema_version: 1\nname: suite\nsources: {}\ncases: []\n", encoding="utf-8")
    link = tmp_path / "suite-link.yaml"
    link.symlink_to(yaml_file)
    with pytest.raises(ValueError, match="symbolic link"):
        SuiteConfig.from_yaml(link)


def test_config_rejects_yaml_non_mapping_and_bad_benchmark(tmp_path: Path) -> None:
    path = tmp_path / "scalar.yaml"
    path.write_text("hello\n", encoding="utf-8")
    with pytest.raises(TypeError, match="root must be a mapping"):
        SuiteConfig.from_yaml(path)

    payload = _payload()
    payload["cases"][0]["benchmark"] = {"kind": "libero"}
    with pytest.raises(ValidationError, match="task_suite"):
        SuiteConfig.model_validate(payload)
