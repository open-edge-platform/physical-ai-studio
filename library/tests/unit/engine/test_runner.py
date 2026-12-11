# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Device masking for engine workers; the protocol itself is covered by tests/regression."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from physicalai.engine import BundledProject, Environment, SyncProfile, run_cli, run_job, visible_devices


def test_visible_devices_index_the_callers_visible_gpus(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert visible_devices("cuda:1") == {"CUDA_VISIBLE_DEVICES": "1"}
    assert visible_devices("auto") == {}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2, 3")
    assert visible_devices("cuda:1") == {"CUDA_VISIBLE_DEVICES": "3"}
    with pytest.raises(ValueError, match="outside"):
        visible_devices("cuda:2")
    with pytest.raises(ValueError, match="not a CUDA device"):
        visible_devices("xpu:0")


@pytest.mark.skipif(os.name != "posix", reason="POSIX executable symlink lookup")
def test_run_job_and_run_cli_resolve_bare_interpreter_against_merged_path(tmp_path: Path) -> None:
    custom_bin = tmp_path / "custom-bin"
    custom_bin.mkdir()
    custom_python = custom_bin / "custom-engine-python"
    custom_python.symlink_to(sys.executable)

    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text('[project]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8")
    (project / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    env = Environment(source=BundledProject(project), profile=SyncProfile(), name="default", owner="demo")

    worker = tmp_path / "worker.py"
    worker.write_text(
        "def inspect(ctx) -> dict[str, str]:\n"
        "    return {'project': str(ctx.project)}\n",
        encoding="utf-8",
    )
    merged_path = f"{custom_bin}{os.pathsep}{os.environ.get('PATH', '')}"

    result = run_job(
        env,
        worker,
        "inspect",
        interpreter="custom-engine-python",
        project=project,
        extra_env={"PATH": merged_path},
    )
    assert result == {"project": str(project.resolve())}

    exit_code = run_cli(
        env,
        ["python", "-c", "raise SystemExit(0)"],
        interpreter="custom-engine-python",
        project=project,
        extra_env={"PATH": merged_path},
    )
    assert exit_code == 0
