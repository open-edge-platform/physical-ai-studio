# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for isolate-only GR00T environment declarations, matching, and import boundaries."""

from __future__ import annotations

import ast
import re
import subprocess  # ruff: ignore[suspicious-subprocess-import]  # Runs a fixed local import-isolation probe.
import sys
from pathlib import Path

import pytest
from physicalai.isolate import Environment, GitProject, SyncProfile

from physicalai_gr00t_policy_plugin import envs
from physicalai_gr00t_policy_plugin.engine import (
    NATIVE as ENGINE_NATIVE,
)
from physicalai_gr00t_policy_plugin.engine import (
    OPENVINO as ENGINE_OPENVINO,
)
from physicalai_gr00t_policy_plugin.engine import (
    OPENVINO_ENABLEMENT,
    Gr00tEngine,
)

_SHA1 = re.compile(r"[0-9a-f]{40}")
_PKG_ROOT = Path(__file__).parents[1] / "src" / "physicalai_gr00t_policy_plugin"


def test_environment_declarations_are_isolate_environments() -> None:
    series = envs.ROBOTICS_AI_SUITE_OPENVINO
    assert series.revision == "2960959ae6cc6d45150316ed6612f686c2d915b7"
    assert series.tree == "d657bcb89b8937495b8c849d7cfb8c9f3d1e5601"
    assert [patch.name for patch in series.files] == sorted(patch.name for patch in series.files)
    assert len(series.files) == 8
    assert series.url(series.files[0]) == (
        "https://raw.githubusercontent.com/open-edge-platform/robotics-ai-suite/"
        "2960959ae6cc6d45150316ed6612f686c2d915b7/src/pipelines/gr00t-n1d7-ov/patches/"
        "0001-Add-OpenVINO-model-convert-inference-code.patch"
    )

    native, openvino = envs.NATIVE, envs.OPENVINO
    assert isinstance(native, Environment)
    assert isinstance(openvino, Environment)
    assert isinstance(native.source, GitProject)
    assert isinstance(openvino.source, GitProject)
    assert native.source.revision == openvino.source.revision == "3df8b3825d67f755e69141446f4315f281b9b7e6"
    assert native.source.layers == ()
    assert openvino.source.layers == (series,)
    assert (native.name, native.owner, native.package, native.distribution) == (
        "default",
        "gr00t",
        "gr00t",
        envs.DISTRIBUTION,
    )
    assert (native.profile, native.accelerators, native.key() == openvino.key()) == (
        SyncProfile(python="3.10"),
        ("cuda",),
        False,
    )
    assert (openvino.name, openvino.owner, openvino.package, openvino.distribution) == (
        "robotics-ai-suite-openvino",
        "gr00t",
        "gr00t",
        envs.DISTRIBUTION,
    )
    assert (openvino.profile, openvino.accelerators) == (SyncProfile(python="3.12"), ("cpu",))
    assert {"native": native, "openvino": openvino} == envs.PACKAGE_ENVIRONMENTS
    assert _SHA1.fullmatch(native.source.revision)


def test_engine_reuses_runtime_isolate_environments_directly() -> None:
    assert ENGINE_NATIVE is envs.NATIVE
    assert ENGINE_OPENVINO is envs.OPENVINO
    assert Gr00tEngine.environments() == (envs.NATIVE, envs.OPENVINO)
    assert Gr00tEngine.environment("robotics-ai-suite-openvino") is envs.OPENVINO
    assert OPENVINO_ENABLEMENT.env is envs.OPENVINO


def test_provenance_records_isolate_environment_key_and_source_pins() -> None:
    record = envs.provenance(envs.OPENVINO)
    assert record["name"] == "robotics-ai-suite-openvino"
    assert record["key"] == envs.OPENVINO.key()
    assert record["framework"] == "gr00t"
    assert record["source"]["patches"][0]["kind"] == "published"
    assert record["source"]["patches"][0]["tree"] == "d657bcb89b8937495b8c849d7cfb8c9f3d1e5601"


@pytest.mark.parametrize(
    "env",
    [envs.NATIVE, envs.OPENVINO],
    ids=["default", "openvino"],
)
def test_match_package_environment_accepts_canonical_keys(env: Environment) -> None:
    canonical = envs.match_package_environment(envs.provenance(env))
    assert canonical == env.for_accelerator()
    assert canonical.profiles is None


@pytest.mark.parametrize(
    "bad_record",
    [
        {"name": "default", "key": "0" * 64},
        {"name": "unknown", "key": envs.NATIVE.key()},
        {"name": "default"},
        {},
    ],
)
def test_match_package_environment_rejects_mismatched_or_malformed_records(bad_record: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="different environment"):
        envs.match_package_environment(bad_record)


def test_no_host_module_imports_worker() -> None:
    """Host modules under the plugin package must never import ``worker``."""
    offenders: list[str] = []
    for path in sorted(_PKG_ROOT.rglob("*.py")):
        if "worker" in path.relative_to(_PKG_ROOT).parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                offenders.extend(
                    f"{path.relative_to(_PKG_ROOT)}: import {alias.name}"
                    for alias in node.names
                    if "worker" in alias.name.split(".")
                )
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                names = [alias.name for alias in node.names]
                if "worker" in module.split(".") or "worker" in names:
                    offenders.append(f"{path.relative_to(_PKG_ROOT)}: from {module} import {', '.join(names)}")
    assert not offenders, offenders


def test_runtime_and_envs_import_boundaries() -> None:
    """Verify ``runtime:register``, ``runtime``, ``descriptor``, and ``envs`` import boundaries."""
    package_source = _PKG_ROOT.parent
    code = f"""
import builtins
import sys

sys.path.insert(0, {str(package_source)!r})
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name == "physicalai.engine" or name.startswith("physicalai.engine."):
        raise AssertionError(f"Runtime/envs imported forbidden module: {{name}}")
    if name == "torch" or name.startswith("torch."):
        raise AssertionError(f"Runtime/envs imported forbidden module: {{name}}")
    if name == "physicalai_gr00t_policy_plugin.worker" or name.startswith("physicalai_gr00t_policy_plugin.worker."):
        raise AssertionError(f"Host imported plugin worker module: {{name}}")
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import

from physicalai.inference.adapters.registry import RuntimeAdapterRegistry
import physicalai_gr00t_policy_plugin.runtime as gr00t_runtime

reg = RuntimeAdapterRegistry()
gr00t_runtime.register(reg)
assert "gr00t" in reg
assert reg.extensions_of("gr00t") == (".gr00t",)
# register() must stay lazy: no adapter, envs, isolate, engine, torch, or worker loaded yet.
for forbidden in (
    "physicalai_gr00t_policy_plugin.runtime.adapter",
    "physicalai_gr00t_policy_plugin.envs",
    "physicalai_gr00t_policy_plugin.worker",
    "physicalai.isolate",
    "physicalai.engine",
    "torch",
):
    assert not any(m == forbidden or m.startswith(forbidden + ".") for m in sys.modules), forbidden

# descriptor stays pure Runtime (zero isolate, zero engine).
import physicalai_gr00t_policy_plugin.runtime.descriptor
assert not any(m == "physicalai.isolate" or m.startswith("physicalai.isolate.") for m in sys.modules)

# envs + adapter import without physicalai.engine, torch, or plugin worker.
import physicalai_gr00t_policy_plugin.envs
import physicalai_gr00t_policy_plugin.runtime.adapter
assert not any(m == "physicalai.engine" or m.startswith("physicalai.engine.") for m in sys.modules)
assert not any(m == "torch" or m.startswith("torch.") for m in sys.modules)
assert not any(
    m == "physicalai_gr00t_policy_plugin.worker" or m.startswith("physicalai_gr00t_policy_plugin.worker.")
    for m in sys.modules
)
"""
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]  # Runs a fixed local import probe.
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        shell=False,
        text=True,
    )

    assert result.returncode == 0, result.stderr
