# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Runtime-isolate environment declarations and provenance helpers for GR00T.

This package is safe to import on Runtime-only hosts. It declares
``physicalai.isolate.Environment`` values directly without importing
``physicalai.engine``, ``physicalai-train``, or ``physicalai.inference``.
"""

from __future__ import annotations

from importlib import resources  # nosemgrep  # Python 3.10+ only.
from typing import TYPE_CHECKING, Any

from physicalai.isolate import (
    BundledProject,
    Environment,
    GitProject,
    PatchFile,
    PublishedPatches,
    SyncProfile,
    environment_record,
    require_environment,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

FRAMEWORK = "gr00t"
DISTRIBUTION = "physicalai-gr00t-policy-plugin"
PROJECT_ENV = "PHYSICALAI_WORKER_PROJECT"
_PACKAGE = resources.files("physicalai_gr00t_policy_plugin")
WORKER_DIR = _PACKAGE / "worker"

UPSTREAM = GitProject(
    repository="https://github.com/NVIDIA/Isaac-GR00T.git",
    revision="3df8b3825d67f755e69141446f4315f281b9b7e6",
)

ROBOTICS_AI_SUITE_OPENVINO = PublishedPatches(
    repository="https://github.com/open-edge-platform/robotics-ai-suite.git",
    revision="2960959ae6cc6d45150316ed6612f686c2d915b7",
    directory="src/pipelines/gr00t-n1d7-ov/patches",
    files=(
        PatchFile(
            "0001-Add-OpenVINO-model-convert-inference-code.patch",
            "2e7d6355b948926a965ee30df1bc2d7623a51233547d90e8eea16a967188ed2d",
        ),
        PatchFile(
            "0002-Add-lazy-set-static-shape.patch",
            "da7c5266e69362ec4f81bfcf995babfbbeb7f8ff3005fc002d7974137dc86fa0",
        ),
        PatchFile(
            "0003-Add-static-LLM-seq_len-padding-via-llm-lang-tokens.patch",
            "2d47606257fff4214825a8daf82056170c6111dc80f51f674b6c1310eba880e6",
        ),
        PatchFile(
            "0004-Enable-gr00t-n1.7-sonic-pipeline-on-ov.patch",
            "8ea2712b3c3235582a1c491fe81dfda4bd8c4a67be0c37b405f75049e077e912",
        ),
        PatchFile(
            "0005-Refresh-OpenVINO-export-and-inference-READMEs.patch",
            "e91d474388ae3a8ceb815c1f777952dceecb45e862edd77ab578ed08714d9a3d",
        ),
        PatchFile(
            "0006-Enable-3-camera-in-embodiment-tag-UNITREE_G1_SONIC.patch",
            "703fccdef8504b1fe3885b90051fa022e208e2decf97a3a210135d5e37d3e6a3",
        ),
        PatchFile(
            "0007-Address-Bandit-findings.patch",
            "b867bb2e27bfc569457f192b73c79f613f79e4fdf20a3da6bbece41524488227",
        ),
        PatchFile(
            "0008-single-OV-server-path-honor-llm_static_seq_len-paddi.patch",
            "ceb5527f9f558260dccf8617339d24b0e45d4543b228da183e1ec93de489cb09",
        ),
    ),
    tree="d657bcb89b8937495b8c849d7cfb8c9f3d1e5601",
    license="Apache-2.0",
)

NATIVE = Environment(
    source=UPSTREAM,
    profiles={"cu128": SyncProfile(python="3.10")},
    name="default",
    owner=FRAMEWORK,
    package="gr00t",
    distribution=DISTRIBUTION,
)

OPENVINO = Environment(
    source=GitProject(UPSTREAM.repository, UPSTREAM.revision, patches=ROBOTICS_AI_SUITE_OPENVINO),
    profiles={"cpu": SyncProfile(python="3.12")},
    name="robotics-ai-suite-openvino",
    owner=FRAMEWORK,
    package="gr00t",
    distribution=DISTRIBUTION,
)

# Apart from OPENVINO, whose key packages record: adding NNCF there would lock out existing packages.
NNCF = Environment(
    source=BundledProject(resources.files(__package__) / "nncf"),
    profiles={"cpu": SyncProfile(python="3.12")},
    name="nncf",
    owner=FRAMEWORK,
    package="nncf",
    distribution=DISTRIBUTION,
)

ENVIRONMENTS: dict[str, Environment] = {
    NATIVE.name or "default": NATIVE,
    OPENVINO.name or "robotics-ai-suite-openvino": OPENVINO,
}


def provenance(env: Environment) -> dict[str, Any]:
    """Describe an environment for package and run records.

    Returns:
        Environment name, canonical isolate key, framework, and source provenance.
    """
    return environment_record(env, include_source=True)


def match_package_environment(record: Mapping[str, Any]) -> Environment:
    """Resolve a package's saved environment record to a concrete GR00T environment.

    Returns:
        The matching concrete single-profile :class:`~physicalai.isolate.Environment`.

    Raises:
        ValueError: If *record* does not match any installed GR00T environment.
    """
    try:
        return require_environment(record, ENVIRONMENTS.values())
    except (TypeError, ValueError) as exc:
        msg = (
            "This GR00T package was built in a different environment than the installed plugin provides; "
            "install the plugin version that produced it."
        )
        raise ValueError(msg) from exc
