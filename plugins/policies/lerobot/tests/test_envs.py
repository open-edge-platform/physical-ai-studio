# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Installed entry-point, worker lock, and Runtime adapter contracts."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from importlib import resources
from importlib.metadata import distribution, entry_points, metadata

from packaging.requirements import Requirement
from physicalai.engine._environment import locked_version, supported_versions

from physicalai_lerobot_policy_plugin import envs as lerobot_envs
from physicalai_lerobot_policy_plugin.engine import LeRobotEngine

_PLUGIN_DISTRIBUTION = "physicalai-lerobot-policy-plugin"


def test_lerobot_plugin_owns_engine_and_runtime_adapter_entrypoints() -> None:
    engine_entries = [
        entry
        for entry in entry_points(group="physicalai.engines")
        if entry.name == "lerobot" and entry.dist is not None and entry.dist.name == _PLUGIN_DISTRIBUTION
    ]
    adapter_entries = [
        entry
        for entry in entry_points(group="physicalai.inference.adapters")
        if entry.name == "lerobot" and entry.dist is not None and entry.dist.name == _PLUGIN_DISTRIBUTION
    ]

    assert len(engine_entries) == 1
    assert engine_entries[0].value == "physicalai_lerobot_policy_plugin.engine:LeRobotEngine"
    assert len(adapter_entries) == 1
    assert adapter_entries[0].value == "physicalai_lerobot_policy_plugin.runtime:register"
    package = resources.files("physicalai_lerobot_policy_plugin")
    assert (package / "envs" / "train" / "pyproject.toml").is_file()
    assert (package / "envs" / "train" / "uv.lock").is_file()
    assert (package / "envs" / "export" / "pyproject.toml").is_file()
    assert (package / "envs" / "export" / "uv.lock").is_file()
    assert lerobot_envs.TRAIN_WORKER.is_file()
    assert lerobot_envs.EXPORT_WORKER.is_file()
    assert lerobot_envs.BUNDLE_WORKER.is_file()


def test_worker_lock_is_inside_the_range_declared_by_plugin_metadata() -> None:
    assert locked_version(LeRobotEngine.env) in supported_versions(LeRobotEngine.env)
    export_env = LeRobotEngine.environment("openvino")
    assert locked_version(export_env) in supported_versions(export_env)


def test_worker_project_has_only_locked_framework_dependencies() -> None:
    project = resources.files("physicalai_lerobot_policy_plugin") / "envs" / "train"
    pyproject = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    lock_text = (project / "uv.lock").read_text(encoding="utf-8")
    lock = tomllib.loads(lock_text)
    project_dependencies = {
        item.split("[", maxsplit=1)[0].split(">", maxsplit=1)[0] for item in pyproject["project"]["dependencies"]
    }
    lock_packages = {package["name"] for package in lock["package"]}

    assert {"cpu", "cu132", "xpu"} <= set(pyproject["project"]["optional-dependencies"])
    assert "physicalai" not in project_dependencies
    assert "physicalai-train" not in project_dependencies
    assert "physicalai" not in lock_packages
    assert "physicalai-train" not in lock_packages
    assert "https://download.pytorch.org/whl/cpu" in lock_text
    assert "https://download.pytorch.org/whl/cu132" in lock_text
    assert "https://download.pytorch.org/whl/xpu" in lock_text


def test_unified_worker_project_locks_all_policy_family_dependencies() -> None:
    """LeRobot 0.7 shares one non-conflicting dependency pin set across policy families."""
    env = LeRobotEngine.environment_for_policy("pi05")
    project = resources.files("physicalai_lerobot_policy_plugin") / "envs" / "train"
    lock_packages = {
        package["name"] for package in tomllib.loads((project / "uv.lock").read_text(encoding="utf-8"))["package"]
    }

    assert env == LeRobotEngine.env
    assert env.name == "train"
    assert env.for_accelerator("cuda").profile.extras == ("cu132",)
    assert env.for_accelerator("cpu").profile.extras == ("cpu",)
    assert locked_version(env) in supported_versions(env)
    assert {"num2words", "scipy", "peft", "timm", "qwen-vl-utils", "dm-tree"} <= lock_packages


def test_envs_train_declares_every_lerobot_policy_extra() -> None:
    """Guard against LeRobot upgrades adding a new policy extra missing from envs/train/pyproject.toml."""
    project = resources.files("physicalai_lerobot_policy_plugin") / "envs" / "train"
    pyproject = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    lerobot_req = next(
        Requirement(item) for item in pyproject["project"]["dependencies"] if Requirement(item).name == "lerobot"
    )
    declared_extras = {extra.replace("_", "-").lower() for extra in lerobot_req.extras}
    available_extras = {
        extra.replace("_", "-").lower() for extra in (metadata("lerobot").get_all("Provides-Extra") or [])
    }

    # Policies grouped under a family extra rather than a 1:1 policy-named extra.
    family_extra = {
        "cosmos3_edge": "cosmos3",
        "cosmos3_nano": "cosmos3",
        "pi0": "pi",
        "pi05": "pi",
        "pi0_fast": "pi",
        "wall_x": "wallx",
    }
    expected_extras = {
        candidate
        for policy in LeRobotEngine.policies()
        if (candidate := family_extra.get(policy, policy).replace("_", "-").lower()) in available_extras
    }
    missing = sorted(expected_extras - declared_extras)
    assert not missing, f"envs/train/pyproject.toml is missing LeRobot policy extra(s): {missing}"


def test_runtime_registration_import_does_not_load_the_training_engine() -> None:
    code = (
        "import sys; import physicalai_lerobot_policy_plugin.runtime; "
        "assert not any(name == 'physicalai.engine' or name.startswith('physicalai.engine.') for name in sys.modules); "
        "assert 'lerobot' not in sys.modules and 'torch' not in sys.modules"
    )
    result = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)

    assert result.returncode == 0, result.stderr


def test_library_lerobot_extra_installs_plugin_train_extra() -> None:
    train = distribution("physicalai-train")
    requirements = [Requirement(requirement) for requirement in train.requires or []]
    plugin_requirement = next(
        (
            requirement
            for requirement in requirements
            if requirement.name == _PLUGIN_DISTRIBUTION
            and requirement.marker is not None
            and requirement.marker.evaluate({"extra": "lerobot"})
        ),
        None,
    )

    assert plugin_requirement is not None
    assert "train" in plugin_requirement.extras
    assert plugin_requirement.marker is not None
    assert not plugin_requirement.marker.evaluate({"extra": "cpu"})

    plugin = distribution(_PLUGIN_DISTRIBUTION)
    plugin_requirements = [Requirement(requirement) for requirement in plugin.requires or []]

    # Base install stays lightweight for Tier 3 OpenVINO inference: no torch/lerobot/diffusers/physicalai-train.
    base_names = {
        requirement.name
        for requirement in plugin_requirements
        if requirement.marker is None or requirement.marker.evaluate({"extra": ""})
    }
    assert {"physicalai", "numpy", "openvino", "safetensors"} <= base_names
    assert not ({"lerobot", "torch", "diffusers", "physicalai-train"} & base_names)

    # [native] extra enables in-process PyTorch .lerobot loading without physicalai-train.
    native_names = {
        requirement.name
        for requirement in plugin_requirements
        if requirement.marker is not None and requirement.marker.evaluate({"extra": "native"})
    }
    assert {"lerobot", "diffusers"} <= native_names
    assert "physicalai-train" not in native_names

    engine_dependency = next(
        requirement for requirement in plugin_requirements if requirement.name == "physicalai-train"
    )
    assert engine_dependency.marker is not None
    assert engine_dependency.marker.evaluate({"extra": "train"})

    lerobot_training = next(
        requirement
        for requirement in plugin_requirements
        if requirement.name == "lerobot" and "training" in requirement.extras
    )
    assert lerobot_training.marker is not None
    assert lerobot_training.marker.evaluate({"extra": "train"})
