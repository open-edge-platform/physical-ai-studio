# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pinned per-policy worker declarations, importable without physicalai-train or StarVLA.

Each StarVLA framework (``framework.name`` in its training YAML) trains and runs in a locked
worker project under ``envs/<name>/``, chosen by the framework and the backbone type StarVLA loads
for ``framework.qwenvl.base_vlm``. Frameworks with the same dependencies share an
:class:`~physicalai.isolate.Environment`; one that needs different dependencies gets its own, so
they never share a resolution. A framework and backbone without an entry here are not supported.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from importlib import resources  # nosemgrep  # Python 3.10+ only.
from typing import TYPE_CHECKING

from physicalai.isolate import BundledProject, Environment, SyncProfile

from physicalai_starvla_policy_plugin.models import (
    BACKBONES,
    DEFAULT_BACKBONE,
    OPENVINO_EXPORT_POLICIES,
    WORLD_MODEL_FRAMEWORKS,
    WORLD_MODELS,
    dispatched_backbone,
    dispatched_world_model,
)

if TYPE_CHECKING:
    from importlib.resources.abc import Traversable  # nosemgrep  # Python 3.10+ only.
    from pathlib import Path

FRAMEWORK = "starvla"
PACKAGE = resources.files("physicalai_starvla_policy_plugin")
WORKER_DIR = PACKAGE / "worker"
PYTHON = "3.11"
ACCELERATOR = "cu132"
DISTRIBUTION = "physicalai-starvla-policy-plugin"


def _bundled_env(name: str) -> Environment:
    return Environment(
        source=BundledProject(PACKAGE / "envs" / name),
        profiles={ACCELERATOR: SyncProfile(python=PYTHON, extras=(ACCELERATOR,))},
        name=name,
        owner=FRAMEWORK,
        package="starvla",
        distribution=DISTRIBUTION,
    )


QWENGR00T_ENV = _bundled_env("qwengr00t")
QWENGR00T_OPENVINO_ENV = _bundled_env("qwengr00t-openvino")


@dataclass(frozen=True)
class PolicyEnvironment:
    """One StarVLA framework's locked worker environment and the pins its packages record.

    ``revision`` and ``version`` mirror the project's ``pyproject.toml`` and ``uv.lock``;
    ``test_duplicated_pins_agree`` keeps them in sync.
    """

    policy: str
    env: Environment
    revision: str
    version: str
    backbone: str = DEFAULT_BACKBONE

    @property
    def name(self) -> str:
        """Environment name matching the bundled project folder."""
        return self.env.name or "default"

    @property
    def project(self) -> Traversable:
        """Bundled uv project (``pyproject.toml`` + ``uv.lock``) for this framework."""
        return PACKAGE / "envs" / self.name

    def provenance(self) -> dict[str, str]:
        """Return the pins required to interpret this framework's Runtime packages."""
        return {
            "revision": self.revision,
            "lock_sha256": hashlib.sha256((self.project / "uv.lock").read_bytes()).hexdigest(),
        }


QWENGR00T = PolicyEnvironment(
    policy="QwenGR00T",
    env=QWENGR00T_ENV,
    revision="13d8ad43eb4128554c57227507055ecf9c3a62a2",
    version="1.0.1",
)
# QwenPI, QwenOFT and QwenFast ship in the same pinned StarVLA wheel and need nothing more, so they share
# QwenGR00T's locked environment; the engine lists a shared environment once.
QWENPI = PolicyEnvironment(
    policy="QwenPI",
    env=QWENGR00T_ENV,
    revision=QWENGR00T.revision,
    version=QWENGR00T.version,
)
QWENOFT = PolicyEnvironment(
    policy="QwenOFT",
    env=QWENGR00T_ENV,
    revision=QWENGR00T.revision,
    version=QWENGR00T.version,
)
QWENFAST = PolicyEnvironment(
    policy="QwenFast",
    env=QWENGR00T_ENV,
    revision=QWENGR00T.revision,
    version=QWENGR00T.version,
)
VLM_ENVIRONMENTS: dict[str, PolicyEnvironment] = {spec.policy: spec for spec in (QWENGR00T, QWENPI, QWENOFT, QWENFAST)}
# World-model frameworks build on a diffusers world model instead of a VLM; the pinned wheel runs them
# with the same dependencies, so they share QwenGR00T's environment too.
WORLD_MODEL_ENVIRONMENTS: dict[str, dict[str, PolicyEnvironment]] = {
    kind: {
        policy: PolicyEnvironment(policy, QWENGR00T_ENV, QWENGR00T.revision, QWENGR00T.version, backbone=kind)
        for policy, built_for in WORLD_MODEL_FRAMEWORKS.items()
        if built_for == kind
    }
    for kind in WORLD_MODELS
}
# Every framework's own environment, on the backbone type it is built for by default.
POLICY_ENVIRONMENTS: dict[str, PolicyEnvironment] = {
    **VLM_ENVIRONMENTS,
    **{policy: spec for specs in WORLD_MODEL_ENVIRONMENTS.values() for policy, spec in specs.items()},
}

# Qwen3.5 backbones train and run in the same environment (its transformers 5 loads both). QwenFast is
# not declared: it needs a Qwen3.5 backbone with StarVLA's action tokens ("-Action"), which StarVLA
# does not publish.
QWEN35_BACKBONE = "qwen3_5"
QWEN35_ENVIRONMENTS: dict[str, PolicyEnvironment] = {
    policy: PolicyEnvironment(policy, QWENGR00T_ENV, QWENGR00T.revision, QWENGR00T.version, backbone=QWEN35_BACKBONE)
    for policy in OPENVINO_EXPORT_POLICIES
}
QWENGR00T_QWEN35 = QWEN35_ENVIRONMENTS["QwenGR00T"]
BACKBONE_ENVIRONMENTS: dict[str, dict[str, PolicyEnvironment]] = {
    DEFAULT_BACKBONE: VLM_ENVIRONMENTS,
    QWEN35_BACKBONE: QWEN35_ENVIRONMENTS,
    **WORLD_MODEL_ENVIRONMENTS,
}
# Display names of the backbone types, for messages.
BACKBONE_NAMES = {**BACKBONES, **{kind: folder for kind, (folder, _pipeline) in WORLD_MODELS.items()}}

# Conversion only: the training project plus OpenVINO and NNCF, with every shared package at the
# same locked version. Kept separate so adding the converter never changes training pins.
QWENGR00T_OPENVINO = PolicyEnvironment(
    policy="QwenGR00T",
    env=QWENGR00T_OPENVINO_ENV,
    revision=QWENGR00T.revision,
    version=QWENGR00T.version,
)
# QwenPI and QwenOFT train in QwenGR00T's environment, so they convert in its OpenVINO one too.
OPENVINO_EXPORT_ENVIRONMENTS: dict[str, PolicyEnvironment] = {
    QWENGR00T_OPENVINO.policy: QWENGR00T_OPENVINO,
    **{
        policy: PolicyEnvironment(
            policy,
            QWENGR00T_OPENVINO_ENV,
            QWENGR00T_OPENVINO.revision,
            QWENGR00T_OPENVINO.version,
        )
        for policy in OPENVINO_EXPORT_POLICIES
        if policy != QWENGR00T_OPENVINO.policy
    },
}


def for_policy(policy: str | None, backbone: str | None = None) -> PolicyEnvironment:
    """Return the worker environment for a StarVLA framework on a backbone type.

    Without a backbone type, the framework's own default is used. With ``policy=None`` (e.g.
    ``--help`` without a config), the environment every framework shares is used.

    Returns:
        The framework's environment declaration.

    Raises:
        ValueError: If the framework has no environment for the backbone, or ``None`` is ambiguous.
    """
    if backbone is None:
        backbone = POLICY_ENVIRONMENTS[policy].backbone if policy in POLICY_ENVIRONMENTS else DEFAULT_BACKBONE
    if backbone not in BACKBONE_ENVIRONMENTS:
        msg = f"StarVLA backbone type {backbone!r} is not supported; supported: {', '.join(BACKBONE_ENVIRONMENTS)}."
        raise ValueError(msg)
    environments = BACKBONE_ENVIRONMENTS[backbone]
    if policy is None and len({spec.name for spec in environments.values()}) == 1:
        return next(iter(environments.values()))
    if policy in environments:
        return environments[policy]
    if policy in POLICY_ENVIRONMENTS:
        supported = ", ".join(sorted(environments))
        name = BACKBONE_NAMES[backbone]
        msg = f"StarVLA framework {policy!r} has no {name} environment; {name} supports: {supported}."
        raise ValueError(msg)
    supported = ", ".join(sorted(POLICY_ENVIRONMENTS))
    msg = f"StarVLA framework {policy!r} has no worker environment; supported: {supported}."
    raise ValueError(msg)


def backbone_for(policy: str | None, path: str | Path | None) -> str:
    """Return the backbone type StarVLA loads for a framework's backbone path.

    World-model frameworks take ``framework.world_model.base_wm``, the others
    ``framework.qwenvl.base_vlm``. A path StarVLA would load as another model gets the framework's
    default type; the training worker then refuses it.

    Returns:
        A key of ``BACKBONE_ENVIRONMENTS``.
    """
    if policy in WORLD_MODEL_FRAMEWORKS:
        kind = dispatched_world_model(str(path)) if path else None
        return kind if kind in BACKBONE_ENVIRONMENTS else WORLD_MODEL_FRAMEWORKS[policy]
    return backbone_for_path(path)


def backbone_for_path(base_vlm: str | Path | None) -> str:
    """Return the backbone type StarVLA loads for ``framework.qwenvl.base_vlm``, as its VLM dispatch does.

    Paths StarVLA dispatches to another VLM get the default type; the worker then refuses them.

    Returns:
        A key of ``BACKBONE_ENVIRONMENTS``.
    """
    kind = dispatched_backbone(str(base_vlm)) if base_vlm else None
    return kind if kind in BACKBONE_ENVIRONMENTS else DEFAULT_BACKBONE


def for_openvino_export(policy: str) -> PolicyEnvironment:
    """Return the OpenVINO conversion environment for a StarVLA framework.

    Returns:
        The framework's export environment declaration.

    Raises:
        ValueError: If the framework has no OpenVINO export.
    """
    if policy in OPENVINO_EXPORT_ENVIRONMENTS:
        return OPENVINO_EXPORT_ENVIRONMENTS[policy]
    supported = ", ".join(sorted(OPENVINO_EXPORT_ENVIRONMENTS))
    msg = f"StarVLA framework {policy!r} has no OpenVINO export; supported: {supported}."
    raise ValueError(msg)
