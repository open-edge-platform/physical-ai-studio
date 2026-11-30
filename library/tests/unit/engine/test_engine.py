# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Public Engine API and entry-point discovery tests."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import pytest

from physicalai.engine import Enablement, Engine, Run, TrainHooks, TrainingEngine, WorkerEnv


class _EntryPoint:
    def __init__(self, name: str, engine_class: type[Engine]) -> None:
        self.name = name
        self._engine_class = engine_class
        self.loaded = False

    def load(self) -> type[Engine]:
        self.loaded = True
        return self._engine_class


class _FakeEngine(TrainingEngine):
    framework: ClassVar[str] = "fake"
    env = None
    training_accelerators = ("cpu",)
    stock_export_formats = ("native",)
    enablements: ClassVar[tuple[Enablement, ...]] = (
        Enablement(
            name="upstream-xpu",
            provides={"tiny": {"train": ("xpu",), "export": ("onnx",)}},
            upstream="pytorch-xpu@2.11.0",
        ),
    )
    calls: ClassVar[list[tuple[str, object]]] = []

    def __init__(self, *, value: str = "default") -> None:
        self.value = value

    @classmethod
    def cli(
        cls,
        argv: Sequence[str],
        *,
        interpreter: str | Path | None = None,
    ) -> int:
        cls.calls.append(("cli", (list(argv), interpreter)))
        return 7

    @classmethod
    def run(
        cls,
        settings: Mapping[str, Any],
        *,
        dataset: Path,
        output_dir: Path,
        device: str,
        hooks: TrainHooks | None = None,
        interpreter: str | Path | None = None,
    ) -> Run:
        cls.calls.append(("run", (settings, dataset, output_dir, device, hooks, interpreter)))
        return Run(framework=cls.framework, output_dir=output_dir, checkpoint=None)

    @classmethod
    def export(
        cls,
        source: Run | str | Path,
        output_path: str | Path,
        backend: str | None = None,
    ) -> Path:
        cls.calls.append(("export", (source, output_path, backend)))
        return Path(output_path)

    @classmethod
    def policies(cls) -> list[str]:
        return ["tiny"]

    @classmethod
    def config_schema(cls, policy: str) -> dict[str, Any]:
        return {"title": policy, "type": "object"}

def test_engine_discovery_lists_entry_points_without_importing_classes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from physicalai.engine import _registry

    entry = _EntryPoint("fake", _FakeEngine)
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda *, group: [entry])
    monkeypatch.setattr(_registry, "_entry_points", lambda: [entry])

    assert Engine.names() == ["fake"]
    assert not entry.loaded


def test_engine_get_and_create_return_the_framework_specific_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from physicalai.engine import _registry

    entry = _EntryPoint("fake", _FakeEngine)
    monkeypatch.setattr(_registry, "_entry_points", lambda: [entry])

    assert Engine.get("fake") is _FakeEngine
    engine = Engine.create("fake", value="configured")
    assert isinstance(engine, _FakeEngine)
    assert engine.value == "configured"


def test_engine_rejects_duplicate_names_and_entry_point_mismatches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from physicalai.engine import _registry

    duplicate_entries = [_EntryPoint("fake", _FakeEngine), _EntryPoint("fake", _FakeEngine)]
    monkeypatch.setattr(_registry, "_entry_points", lambda: duplicate_entries)
    with pytest.raises(ValueError, match="Duplicate engine"):
        Engine.names()

    mismatched = _EntryPoint("not-fake", _FakeEngine)
    monkeypatch.setattr(_registry, "_entry_points", lambda: [mismatched])
    with pytest.raises(ValueError, match="framework.*does not match"):
        Engine.get("not-fake")


def test_engine_import_and_listing_do_not_load_framework_dependencies() -> None:
    code = (
        "import sys; from physicalai.engine import Engine; Engine.names(); "
        "heavy = ('torch', 'lerobot', 'lightning', 'physicalai.inference'); "
        "assert not [name for name in sys.modules if any(name == item or name.startswith(item + '.') for item in heavy)]"
    )
    result = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)

    assert result.returncode == 0, result.stderr


def test_unknown_engine_error_lists_available_entry_points(monkeypatch: pytest.MonkeyPatch) -> None:
    from physicalai.engine import _registry

    monkeypatch.setattr(_registry, "_entry_points", lambda: [_EntryPoint("fake", _FakeEngine)])

    with pytest.raises(ValueError, match="Unknown engine 'missing'.*fake"):
        Engine.get("missing")


def test_engine_capabilities_combine_stock_and_validated_enablements(monkeypatch: pytest.MonkeyPatch) -> None:
    from physicalai.engine import _registry

    monkeypatch.setattr(_registry, "_entry_points", lambda: [_EntryPoint("fake", _FakeEngine)])

    capabilities = Engine.get("fake").capabilities("tiny")

    assert capabilities.training_accelerators == ("cpu", "xpu")
    assert capabilities.export_formats == ("native", "onnx")
    assert capabilities.enablements == ("upstream-xpu",)


def test_run_and_cli_are_framework_class_apis(monkeypatch: pytest.MonkeyPatch) -> None:
    from physicalai.engine import _registry

    monkeypatch.setattr(_registry, "_entry_points", lambda: [_EntryPoint("fake", _FakeEngine)])
    _FakeEngine.calls.clear()
    run = Engine.get("fake").run(
        {"policy": {"type": "tiny"}},
        dataset=Path("dataset"),
        output_dir=Path("output"),
        device="cpu",
    )

    assert run.framework == "fake"
    assert Engine.get("fake").cli(["--native", "flag"]) == 7
    assert _FakeEngine.calls == [
        ("run", ({"policy": {"type": "tiny"}}, Path("dataset"), Path("output"), "cpu", None, None)),
        ("cli", (["--native", "flag"], None)),
    ]


class _ExportOnlyEngine(Engine):
    """A repository plugin that packages models but does not train."""

    framework: ClassVar[str] = "export-only"
    stock_export_formats = ("native",)
    enablements: ClassVar[tuple[Enablement, ...]] = (
        Enablement(name="openvino", provides={"tiny": {"export": ("openvino",), "train": ("xpu",)}}),
    )

    @classmethod
    def export(cls, source: Run | str | Path, output_path: str | Path, backend: str | None = None) -> Path:
        del source, backend
        return Path(output_path)

    @classmethod
    def policies(cls) -> list[str]:
        return ["tiny"]


def test_engines_without_training_need_no_training_methods_and_report_none() -> None:
    capabilities = _ExportOnlyEngine.capabilities("tiny")

    assert not issubclass(_ExportOnlyEngine, TrainingEngine)
    assert capabilities.training_accelerators == ()
    assert capabilities.export_formats == ("native", "openvino")
    assert capabilities.enablements == ("openvino",)


def test_wildcard_enablement_provides_applies_to_all_engine_policies() -> None:
    class _WildcardEngine(_ExportOnlyEngine):
        enablements: ClassVar[tuple[Enablement, ...]] = (
            Enablement(name="openvino", provides={"*": {"export": ("openvino",)}}),
            Enablement(
                name="hybrid",
                provides={"*": {"export": ("executorch_openvino",)}, "other": {"export": ("onnx",)}},
            ),
        )

        @classmethod
        def policies(cls) -> list[str]:
            return ["tiny", "other"]

    tiny_caps = _WildcardEngine.capabilities("tiny")
    assert tiny_caps.export_formats == ("executorch_openvino", "native", "openvino")
    assert tiny_caps.enablements == ("hybrid", "openvino")

    other_caps = _WildcardEngine.capabilities("other")
    assert other_caps.export_formats == ("executorch_openvino", "native", "onnx", "openvino")
    assert other_caps.enablements == ("hybrid", "openvino")


def test_enablements_can_declare_their_own_environments(tmp_path: Path) -> None:
    def make_env(name: str) -> WorkerEnv:
        return WorkerEnv(
            framework="fake", name=name, project=tmp_path, worker=tmp_path / "w.py", distribution="d", package="p"
        )

    class _WithEnvironments(_ExportOnlyEngine):
        framework: ClassVar[str] = "fake"
        env = make_env("default")
        enablements: ClassVar[tuple[Enablement, ...]] = (
            Enablement(name="openvino", env=make_env("openvino")),
            Enablement(name="metadata-only"),
        )

    assert [item.name for item in _WithEnvironments.environments()] == ["default", "openvino"]
    assert _WithEnvironments.environment().name == "default"
    assert _WithEnvironments.environment("openvino").name == "openvino"
    with pytest.raises(ValueError, match="no enablement environment 'metadata-only'"):
        _WithEnvironments.environment("metadata-only")

    class _Duplicate(_WithEnvironments):
        enablements: ClassVar[tuple[Enablement, ...]] = (Enablement(name="openvino", env=make_env("default")),)

    with pytest.raises(ValueError, match="duplicate environment names"):
        _Duplicate.environments()


def test_enablements_sharing_one_environment_are_listed_once(tmp_path: Path) -> None:
    shared_export = _policy_env(tmp_path, "export", accelerators=("cpu",))

    class _SharedExport(_ExportOnlyEngine):
        framework: ClassVar[str] = "fake"
        env = _policy_env(tmp_path, "default")
        enablements: ClassVar[tuple[Enablement, ...]] = (
            Enablement(name="openvino", provides={"*": {"export": ("openvino",)}}, env=shared_export),
            Enablement(name="executorch-openvino", provides={"*": {"export": ("executorch_openvino",)}}, env=shared_export),
        )

    assert _SharedExport.environments() == (_SharedExport.env, shared_export)
    assert _SharedExport.environment("openvino") is shared_export
    assert _SharedExport.environment("executorch-openvino") is shared_export

    class _DistinctSameName(_ExportOnlyEngine):
        framework: ClassVar[str] = "fake"
        env = _policy_env(tmp_path, "default")
        enablements: ClassVar[tuple[Enablement, ...]] = (
            Enablement(name="a", env=_policy_env(tmp_path / "a", "export")),
            Enablement(name="b", env=_policy_env(tmp_path / "b", "export")),
        )

    with pytest.raises(ValueError, match="duplicate environment names"):
        _DistinctSameName.environments()


def _policy_env(tmp_path: Path, name: str, accelerators: tuple[str, ...] = ("cpu", "cu128", "xpu")) -> WorkerEnv:
    return WorkerEnv(
        framework="fake",
        name=name,
        project=tmp_path / name,
        worker=tmp_path / "w.py",
        distribution="d",
        package="p",
        accelerators=accelerators,
    )


def test_policies_select_their_own_environment_and_others_use_the_engines(tmp_path: Path) -> None:
    shared = _policy_env(tmp_path, "pi")

    class _PerPolicy(_FakeEngine):
        env = _policy_env(tmp_path, "default")
        policy_envs: ClassVar[Mapping[str, WorkerEnv]] = {"pi0": shared, "pi05": shared, "smol": _policy_env(tmp_path, "smol")}

    assert _PerPolicy.environment_for_policy("pi05") is shared
    assert _PerPolicy.environment_for_policy("smol").name == "smol"
    assert _PerPolicy.environment_for_policy("act").name == "default"
    assert _PerPolicy.environment_for_policy(None).name == "default"
    assert [env.name for env in _PerPolicy.environments()] == ["default", "pi", "smol"]


def test_policy_environment_equal_to_the_engines_is_listed_once(tmp_path: Path) -> None:
    default = _policy_env(tmp_path, "default")

    class _MappedToDefault(_FakeEngine):
        env = default
        policy_envs: ClassVar[Mapping[str, WorkerEnv]] = {"tiny": default}

    assert _MappedToDefault.environments() == (default,)


def test_different_policy_environments_with_one_name_are_rejected(tmp_path: Path) -> None:
    class _Clash(_FakeEngine):
        env = _policy_env(tmp_path, "default")
        policy_envs: ClassVar[Mapping[str, WorkerEnv]] = {"a": _policy_env(tmp_path, "shared"), "b": _policy_env(tmp_path / "other", "shared")}

    with pytest.raises(ValueError, match="duplicate environment names"):
        _Clash.environments()


def test_policy_without_any_environment_is_reported(tmp_path: Path) -> None:
    class _OnlyPolicyEnv(_FakeEngine):
        env = None
        policy_envs: ClassVar[Mapping[str, WorkerEnv]] = {"smol": _policy_env(tmp_path, "smol")}

    assert _OnlyPolicyEnv.environment_for_policy("smol").name == "smol"
    with pytest.raises(ValueError, match="does not use a managed worker environment"):
        _OnlyPolicyEnv.environment_for_policy("tiny")


def test_capabilities_report_the_policys_own_environment_accelerators(tmp_path: Path) -> None:
    class _PerPolicy(_FakeEngine):
        env = _policy_env(tmp_path, "default", accelerators=("cpu",))
        policy_envs: ClassVar[Mapping[str, WorkerEnv]] = {"tiny": _policy_env(tmp_path, "tiny", accelerators=("cu128",))}

    assert _PerPolicy.capabilities("tiny").training_accelerators == ("cpu", "cu128", "xpu")
