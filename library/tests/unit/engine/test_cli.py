# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native training and engine-management CLI tests.

``physicalai train`` against a real engine is covered by ``tests/regression/test_plugin.py``.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest
from physicalai import isolate
from uv import find_uv_bin

from physicalai.cli import engine as engine_cli
from physicalai.cli import train as train_cli
from physicalai.engine import BundledProject, Engine, Environment, SyncProfile


def test_train_parser_keeps_native_device_arguments_opaque() -> None:
    cfg = train_cli.build_parser().parse_args(
        [
            "--interpreter",
            "/opt/lerobot/bin/python",
            "lerobot",
            "--help",
            "--policy.device=cuda",
            "--accelerator",
            "native-value",
        ],
    )

    assert cfg.framework == "lerobot"
    assert cfg.interpreter == Path("/opt/lerobot/bin/python")
    assert not hasattr(cfg, "accelerator")
    assert cfg.args == ["--help", "--policy.device=cuda", "--accelerator", "native-value"]


def test_train_rejects_engines_that_only_package_models(monkeypatch: pytest.MonkeyPatch) -> None:
    class _ExportOnly(Engine):
        framework = "export-only"

    monkeypatch.setattr(Engine, "get", classmethod(lambda cls, name: _ExportOnly))
    parser = train_cli.build_parser()

    with pytest.raises(ValueError, match="does not train"):
        train_cli.run(parser, parser.parse_args(["export-only", "--help"]))


def test_engine_prepare_selects_a_policy_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    base = Environment(
        source=BundledProject(tmp_path),
        profiles={"cpu": SyncProfile()},
        name="default",
        owner="demo",
        distribution="d",
        package="p",
    )
    smol = Environment(
        source=BundledProject(tmp_path / "smol"),
        profiles={"cpu": SyncProfile()},
        name="smol",
        owner="demo",
        distribution="d",
        package="p",
    )

    class _Demo(Engine):
        framework = "demo"
        env = base
        policy_envs = {"smolvla": smol}  # noqa: RUF012

        @classmethod
        def policies(cls) -> list[str]:
            return ["act", "smolvla"]

    calls: list[Environment] = []

    def prepare(env: Environment, accelerator: str, *, offline: bool) -> isolate.PreparedEnvironment:
        del accelerator, offline
        calls.append(env)
        return isolate.PreparedEnvironment(path=tmp_path, key="0" * 64, profile=SyncProfile())

    monkeypatch.setattr(Engine, "get", classmethod(lambda cls, name: _Demo))
    monkeypatch.setattr(engine_cli, "prepare", prepare)
    parser = engine_cli.build_parser()

    assert engine_cli.run(parser, parser.parse_args(["prepare", "demo", "--policy", "smolvla"])) == 0
    assert engine_cli.run(parser, parser.parse_args(["prepare", "demo", "--policy", "act"])) == 0
    assert calls == [smol, base]
    with pytest.raises(ValueError, match="either --enablement or --policy"):
        engine_cli.run(parser, parser.parse_args(["prepare", "demo", "--policy", "smolvla", "--enablement", "x"]))
    with pytest.raises(ValueError, match=r"demo has no policy 'smol_vla'; choose one of: act, smolvla"):
        engine_cli.run(parser, parser.parse_args(["prepare", "demo", "--policy", "smol_vla"]))
    assert calls == [smol, base]


_PYTHON = f"{sys.version_info.major}.{sys.version_info.minor}"


def _empty_worker_project(root: Path, name: str) -> Path:
    """Write a dependency-free locked uv project that prepares offline in well under a second."""
    project = root / name
    project.mkdir(parents=True)
    (project / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\nversion = "0.1.0"\nrequires-python = ">={_PYTHON}"\n',
        encoding="utf-8",
    )
    (project / "uv.lock").write_text(
        f'version = 1\nrevision = 3\nrequires-python = ">={_PYTHON}"\n\n'
        f'[[package]]\nname = "{name}"\nversion = "0.1.0"\nsource = {{ virtual = "." }}\n',
        encoding="utf-8",
    )
    return project


def _cpu_engine(framework: str, project: Path) -> type[Engine]:
    env = Environment(
        source=BundledProject(project),
        profiles={"cpu": SyncProfile(python=_PYTHON)},
        name="default",
        owner=framework,
        distribution=f"{framework}-plugin",
        package=project.name,
    )
    return type(f"_{framework.title()}Engine", (Engine,), {"framework": framework, "env": env})


def test_engine_prepare_list_and_prune_manage_real_worker_environments(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Characterize the user-facing environment lifecycle end to end, through the CLI only.

    Environments are prepared for real (offline, no dependencies) into a temporary cache, so this
    test does not depend on how Engine records or finds them and must keep passing when that
    bookkeeping moves into physicalai.isolate.
    """
    cache = tmp_path / "cache"
    monkeypatch.delenv("PHYSICALAI_ENGINE_CACHE", raising=False)
    monkeypatch.setenv("PHYSICALAI_ISOLATE_CACHE", str(cache))
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    # CI sets UV_EXCLUDE_NEWER; the hand-written lockfiles record no exclude-newer, so `--locked` would reject them.
    monkeypatch.delenv("UV_EXCLUDE_NEWER", raising=False)
    engines = {
        "demo": _cpu_engine("demo", _empty_worker_project(tmp_path / "v1", "demo-worker")),
        "gone": _cpu_engine("gone", _empty_worker_project(tmp_path / "v1", "gone-worker")),
    }

    def get(cls: type[Engine], name: str) -> type[Engine]:
        del cls
        if name not in engines:
            msg = f"No engine named {name!r}."
            raise ValueError(msg)
        return engines[name]

    monkeypatch.setattr(Engine, "get", classmethod(get))
    parser = engine_cli.build_parser()

    def cli(*arguments: str) -> list[str]:
        assert engine_cli.run(parser, parser.parse_args(list(arguments))) == 0
        return capsys.readouterr().out.splitlines()

    assert cli("list") == ["No prepared worker environments."]
    prepared = {}
    for framework in engines:
        (line,) = cli("prepare", framework, "--accelerator", "cpu", "--offline")
        prefix = f"Prepared {framework} default worker environment: "
        assert line.startswith(prefix)
        python = Path(line.removeprefix(prefix))
        assert python.is_file()
        assert python.is_relative_to(cache.resolve())
        prepared[framework] = python.parents[2]
    assert prepared["demo"] != prepared["gone"]

    # Runtime shares the cache; Engine must neither list nor prune environments it did not prepare,
    # even when Runtime recorded an env.owner label of its own.
    runtime_only = isolate.prepare(
        isolate.Environment(
            isolate.BundledProject(_empty_worker_project(tmp_path, "runtime-only")),
            isolate.SyncProfile(python=_PYTHON),
            owner="runtime-app",
            name="inference",
        ),
        provider=isolate.UvProvider(uv=find_uv_bin()),
        offline=True,
    )
    assert runtime_only.owner == "runtime-app"
    assert runtime_only.path.is_relative_to(cache.resolve())

    rows = [line.split("\t") for line in cli("list")]
    assert [row[:3] for row in rows] == [["demo", "default", "cpu"], ["gone", "default", "cpu"]]
    for row, framework in zip(rows, ("demo", "gone"), strict=True):
        assert row[3] == engines[framework].env.key("cpu")[:12]
        assert re.fullmatch(r"\d+\.\d (B|KiB|MiB|GiB)", row[4])
        assert Path(row[5]) == prepared[framework]

    assert cli("prune") == ["No stale worker environments."]

    # The demo plugin moves to a new lock and the gone plugin is uninstalled: both are now stale.
    engines["demo"] = _cpu_engine("demo", _empty_worker_project(tmp_path / "v2", "demo-worker-v2"))
    del engines["gone"]
    assert sorted(cli("prune")) == sorted(
        f"Removed stale worker environment: {prepared[framework]}" for framework in ("demo", "gone")
    )
    assert not prepared["demo"].exists()
    assert not prepared["gone"].exists()
    assert runtime_only.python.is_file()
    assert cli("list") == ["No prepared worker environments."]
    assert cli("prune") == ["No stale worker environments."]


def test_engine_list_and_prune_handle_legacy_labels_and_renamed_environments(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Legacy engine.* labels remain manageable and renamed environments survive prune by canonical key."""
    from physicalai.engine import prune_prepared

    cache = tmp_path / "cache"
    monkeypatch.setenv("PHYSICALAI_ISOLATE_CACHE", str(cache))
    monkeypatch.setenv("UV_PYTHON_DOWNLOADS", "never")
    monkeypatch.delenv("UV_EXCLUDE_NEWER", raising=False)

    project = _empty_worker_project(tmp_path, "shared-worker")
    legacy_prepared = isolate.prepare(
        isolate.Environment(BundledProject(project), SyncProfile(python=_PYTHON)),
        provider=isolate.UvProvider(uv=find_uv_bin()),
        offline=True,
        labels={"engine.framework": "legacy", "engine.name": "default", "engine.accelerator": "cpu"},
    )
    assert legacy_prepared.owner is None

    parser = engine_cli.build_parser()
    assert engine_cli.run(parser, parser.parse_args(["list"])) == 0
    rows = [line.split("\t") for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 1
    assert rows[0][:3] == ["legacy", "default", "cpu"]
    assert Path(rows[0][5]) == legacy_prepared.path

    # Renaming the declared environment keeps the same canonical key and must preserve the cache entry.
    renamed = Environment(
        source=BundledProject(project),
        profiles={"cpu": SyncProfile(python=_PYTHON)},
        name="train",
        owner="renamed-engine",
    )
    assert renamed.key("cpu") == legacy_prepared.key
    assert prune_prepared([renamed]) == []
    assert legacy_prepared.python.is_file()

    # Once no current environment declares that canonical key, prune cleans up the legacy entry.
    assert prune_prepared([]) == [legacy_prepared.path]
    assert not legacy_prepared.path.exists()
