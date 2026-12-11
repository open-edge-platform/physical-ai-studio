# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Accelerator selection, version sources, and canonical isolate keys.

Preparing, listing and pruning real environments is covered by ``test_cli.py`` and ``tests/regression``.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import Mock

import pytest
from physicalai import isolate
from physicalai.isolate import _accelerator as isolate_accelerator

from physicalai.engine import BundledProject, Environment, ProjectSource, SyncProfile, _environment


def _env_spec(project: Path, *, owner: str = "demo") -> Environment:
    project.mkdir(parents=True, exist_ok=True)
    (project / "pyproject.toml").write_text("[project]\nname='demo-worker'\n", encoding="utf-8")
    (project / "uv.lock").write_text(
        'version = 1\n\n[[package]]\nname = "lerobot"\nversion = "0.6.1"\n',
        encoding="utf-8",
    )
    return Environment(
        source=BundledProject(project),
        profiles={
            "cpu": SyncProfile(extras=("cpu",)),
            "cuda": SyncProfile(extras=("cuda",)),
            "xpu": SyncProfile(extras=("xpu",)),
        },
        name="default",
        owner=owner,
        distribution="demo-plugin",
        package="lerobot",
    )


def test_for_accelerator_maps_python_and_accelerator_extras(tmp_path: Path) -> None:
    env = _generated_env(
        tmp_path,
        profiles={"cpu": SyncProfile(python="3.12"), "cu128": SyncProfile(python="3.12", extras=("cuda",))},
    )

    environment = env.for_accelerator("cuda")

    assert isinstance(environment, isolate.Environment)
    assert environment.source is env.source
    assert environment.profile == isolate.SyncProfile(python="3.12", extras=("cuda",))


def test_each_environment_chooses_the_extra_for_its_cuda_profile(tmp_path: Path) -> None:
    assert _environment.resolve_accelerator("cu128") == "cuda"
    assert _environment.resolve_accelerator("cu132") == "cuda"
    assert _environment.resolve_accelerator("cu132", allowed=("cpu", "cu128")) == "cuda"

    mapped = _generated_env(
        tmp_path / "mapped",
        profiles={"cpu": SyncProfile(python="3.12", extras=("cpu",)), "cuda": SyncProfile(python="3.12", extras=("cu132",))},
    )
    assert mapped.for_accelerator("cuda").profile.extras == ("cu132",)
    assert mapped.for_accelerator("cu128").profile.extras == ("cu132",)


def test_accelerator_auto_prefers_xpu_then_cuda_then_cpu_independent_of_host_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(isolate_accelerator, "_torch_accelerators", lambda: {"xpu": False, "cuda": False})
    monkeypatch.setattr(isolate_accelerator, "_hardware_accelerators", lambda: {"cuda"})
    assert _environment.resolve_accelerator("auto") == "cuda"

    monkeypatch.setattr(isolate_accelerator, "_hardware_accelerators", lambda: {"xpu", "cuda"})
    assert _environment.resolve_accelerator("auto") == "xpu"

    monkeypatch.setattr(isolate_accelerator, "_torch_accelerators", lambda: {"xpu": False, "cuda": True})
    monkeypatch.setattr(isolate_accelerator, "_hardware_accelerators", lambda: {"xpu"})
    assert _environment.resolve_accelerator("auto") == "cuda"

    monkeypatch.setattr(isolate_accelerator, "_torch_accelerators", lambda: {"xpu": False, "cuda": False})
    monkeypatch.setattr(isolate_accelerator, "_hardware_accelerators", lambda: set())
    assert _environment.resolve_accelerator("auto") == "cpu"

    with pytest.raises(ValueError, match="Unsupported accelerator"):
        _environment.resolve_accelerator("mps")

    monkeypatch.setattr(isolate_accelerator, "_hardware_accelerators", lambda: {"cuda"})
    assert _environment.resolve_accelerator("cpu") == "cpu"
    assert _environment.resolve_accelerator("auto", allowed=("cpu",)) == "cpu"
    with pytest.raises(ValueError, match="Detected CUDA hardware.*supports"):
        _environment.resolve_accelerator("auto", allowed=("cpu", "xpu"))
    with pytest.raises(ValueError, match="not supported"):
        _environment.resolve_accelerator("xpu", allowed=("cpu",))


def test_hardware_detection_reads_pci_vendor_and_display_class(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def add_device(name: str, *, vendor: str, class_code: str) -> None:
        device = tmp_path / name
        device.mkdir()
        (device / "vendor").write_text(vendor, encoding="ascii")
        (device / "class").write_text(class_code, encoding="ascii")

    add_device("nvidia", vendor="0x10de", class_code="0x030000")
    add_device("intel-display", vendor="0x8086", class_code="0x038000")
    add_device("intel-audio", vendor="0x8086", class_code="0x040000")
    add_device("amd-display", vendor="0x1002", class_code="0x030000")
    monkeypatch.setattr(isolate_accelerator, "_command_reports_gpu", Mock(return_value=False))

    assert isolate_accelerator._hardware_accelerators(tmp_path) == ("cuda", "xpu")


def test_environment_version_spec_supports_torch_free_plugins_without_host_deps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname='demo-worker'\n", encoding="utf-8")
    (project / "uv.lock").write_text('version = 1\n\n[[package]]\nname = "demo"\nversion = "0.7.0"\n', encoding="utf-8")
    env = Environment(
        source=BundledProject(project),
        profiles={"cpu": SyncProfile(extras=("cpu",))},
        name="default",
        owner="demo",
        package="demo",
        version_spec=">=0.7,<0.8",
        distribution="demo-plugin",
    )
    # Host plugin wheel declares no framework dep; version_spec still validates user interpreters.
    monkeypatch.setattr(_environment.metadata, "requires", lambda distribution: ["physicalai>=0.4.1"])

    supported = _environment.supported_versions(env)
    assert supported is not None
    assert supported.contains("0.7.0")
    assert not supported.contains("0.8.0")


def test_worker_lock_and_plugin_metadata_are_the_version_sources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    env = _env_spec(tmp_path / "project")
    monkeypatch.setattr(
        _environment.metadata,
        "requires",
        lambda distribution: ["lerobot[dataset]>=0.6.1,<0.7"],
    )

    assert env.package == "lerobot"
    assert str(_environment.locked_version(env)) == "0.6.1"
    supported = _environment.supported_versions(env)
    assert supported is not None
    assert supported.contains("0.6.1")
    assert not supported.contains("0.7.0")


def test_supported_versions_reads_consistent_extra_ranges_for_lightweight_base_plugins(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    env = _env_spec(tmp_path / "project")
    monkeypatch.setattr(
        _environment.metadata,
        "requires",
        lambda distribution: [
            "openvino>=2025.0",
            'lerobot[dataset]>=0.7,<0.8; extra == "native"',
            'lerobot[training]>=0.7,<0.8; extra == "train"',
        ],
    )
    supported = _environment.supported_versions(env)
    assert supported is not None
    assert supported.contains("0.7.0")
    assert not supported.contains("0.8.0")

    monkeypatch.setattr(
        _environment.metadata,
        "requires",
        lambda distribution: [
            'lerobot[dataset]>=0.7,<0.8; extra == "native"',
            'lerobot[training]>=0.6,<0.7; extra == "train"',
        ],
    )
    with pytest.raises(LookupError, match="consistent"):
        _environment.supported_versions(env)


@pytest.mark.skipif(os.name != "posix", reason="creating symbolic links may need privileges on Windows")
def test_bundled_worker_lock_must_be_a_regular_file(tmp_path: Path) -> None:
    env = _env_spec(tmp_path / "project")
    lock = tmp_path / "project" / "uv.lock"
    real_lock = tmp_path / "elsewhere.lock"
    lock.rename(real_lock)
    lock.symlink_to(real_lock)

    with pytest.raises(ValueError, match="cannot be a symbolic link"):
        _environment.locked_version(env)

    lock.unlink()
    with pytest.raises(FileNotFoundError, match="no uv.lock"):
        _environment.locked_version(env)


def test_environment_keys_are_canonical_isolate_keys(tmp_path: Path) -> None:
    """Multi-profile Environment uses the same canonical isolate key as a concrete Environment."""
    env = _env_spec(tmp_path / "project")

    assert {accelerator: env.key(accelerator) for accelerator in ("cpu", "cuda", "xpu")} == {
        "cpu": "66857cfe1ed66a1904e0c8977a5261c3f05885444ff35f5ac780c4ab4bdaff47",
        "cuda": "f27a1f30d1e0fb19607614b68dd828a570ad22a9b941017c387eebc1c6d18e43",
        "xpu": "9c4e643abadf5e651179f0843b64b76fec36c6b50e83139c16adacae291e86fd",
    }
    for accelerator in ("cpu", "cuda", "xpu"):
        assert env.key(accelerator) == env.for_accelerator(accelerator).key()


def test_plugins_for_git_pinned_frameworks_declare_no_version_range(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(_environment.metadata, "requires", lambda distribution: ["physicalai~=0.3.0"])

    assert _environment.supported_versions(_generated_env(tmp_path)) is None


class _GeneratedProject(ProjectSource):
    """A source whose lock exists only after materialization, like a Git checkout."""

    def __init__(self, revision: str) -> None:
        self.revision = revision

    def identity(self) -> dict[str, object]:
        return {"kind": "generated", "revision": self.revision}

    def materialize(self, destination: Path, *, offline: bool = False) -> None:
        del offline
        destination.mkdir(parents=True)
        (destination / "pyproject.toml").write_text("[project]\nname='gr00t'\n", encoding="utf-8")
        (destination / "uv.lock").write_text(
            'version = 1\n\n[[package]]\nname = "gr00t"\nversion = "0.1.0"\n',
            encoding="utf-8",
        )


def _generated_env(tmp_path: Path, **overrides: object) -> Environment:
    del tmp_path
    values: dict[str, object] = {
        "source": _GeneratedProject("a" * 40),
        "profiles": {"cpu": SyncProfile(python="3.12")},
        "name": "openvino",
        "owner": "gr00t",
        "distribution": "demo-plugin",
        "package": "gr00t",
    }
    values.update(overrides)
    return Environment(**values)  # type: ignore[arg-type]
