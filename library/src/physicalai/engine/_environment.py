# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Engine cache queries, pruning, and PEP 440 version helpers built on ``physicalai.isolate``."""

from __future__ import annotations

import re
from importlib import metadata
from typing import TYPE_CHECKING

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version
from physicalai.isolate import Environment, PreparedEnvironment, resolve_accelerator

from physicalai import isolate

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path


def locked_version(env: Environment, project: Path | None = None) -> Version:
    """Read the exact primary package version from ``uv.lock``.

    Returns:
        The exact locked package version.
    """
    return Version(env.locked_version(project))


def supported_versions(env: Environment) -> SpecifierSet | None:
    """Read the package version range declared for *env*, if any.

    Prefers an explicit :attr:`~physicalai.isolate.Environment.version_spec` so
    torch-free plugins without host framework dependencies can still declare
    supported user-interpreter ranges. Falls back to the plugin distribution's
    unmarked requirement on :attr:`~physicalai.isolate.Environment.package`, or
    a single consistent version range declared across optional extras.

    Returns:
        The declared specifier, or ``None`` when neither source declares one.

    Raises:
        LookupError: If the plugin declares conflicting or duplicate requirements on the package.
    """
    if env.version_spec is not None:
        return SpecifierSet(env.version_spec)
    if env.package is None or env.distribution is None:
        return None
    package_name = _normalize_distribution_name(env.package)
    base_requirements: list[SpecifierSet] = []
    extra_specifiers: set[str] = set()
    for raw_requirement in metadata.requires(env.distribution) or []:
        requirement = Requirement(raw_requirement)
        if _normalize_distribution_name(requirement.name) != package_name:
            continue
        if requirement.marker is None or requirement.marker.evaluate({"extra": ""}):
            base_requirements.append(requirement.specifier)
        elif str(requirement.specifier):
            extra_specifiers.add(str(requirement.specifier))

    if base_requirements:
        if len(base_requirements) != 1:
            msg = (
                f"Expected one unmarked {env.package!r} requirement in distribution "
                f"{env.distribution!r}, found {len(base_requirements)}."
            )
            raise LookupError(msg)
        return SpecifierSet(str(base_requirements[0]))

    if not extra_specifiers:
        return None
    if len(extra_specifiers) != 1:
        msg = (
            f"Expected one consistent {env.package!r} version range across extras in distribution "
            f"{env.distribution!r}, found {sorted(extra_specifiers)}."
        )
        raise LookupError(msg)
    return SpecifierSet(next(iter(extra_specifiers)))


_ENGINE_MANAGER_LABEL = "engine.managed_by"
_ENGINE_MANAGER_VALUE = "physicalai.engine"
_LEGACY_FRAMEWORK_LABEL = "engine.framework"
_LEGACY_NAME_LABEL = "engine.name"
_LEGACY_ACCELERATOR_LABEL = "engine.accelerator"


def _is_engine_managed(environment: PreparedEnvironment) -> bool:
    return (
        environment.labels.get(_ENGINE_MANAGER_LABEL) == _ENGINE_MANAGER_VALUE
        or _LEGACY_FRAMEWORK_LABEL in environment.labels
    )


def environment_identity(environment: PreparedEnvironment) -> tuple[str, str, str]:
    """Return ``(owner, name, accelerator)`` reading current or legacy engine cache labels.

    Returns:
        Tuple of ``(owner, name, accelerator)`` strings for display and sorting.
    """
    owner = environment.owner or environment.labels.get(_LEGACY_FRAMEWORK_LABEL) or ""
    name = environment.name or environment.labels.get(_LEGACY_NAME_LABEL) or "default"
    accelerator = environment.accelerator or environment.labels.get(_LEGACY_ACCELERATOR_LABEL) or "default"
    return (owner, name, accelerator)


def prepare(env: Environment, accelerator: str = "auto", *, offline: bool = False) -> PreparedEnvironment:
    """Prepare or reuse the cached ``physicalai.isolate`` environment for *env*.

    Records a Studio-management label so :func:`list_prepared` and :func:`prune`
    only manage environments provisioned by Studio engines without touching
    environments prepared by Runtime-only applications.

    Returns:
        The prepared environment.
    """
    return env.prepare(
        accelerator,
        offline=offline,
        labels={_ENGINE_MANAGER_LABEL: _ENGINE_MANAGER_VALUE},
    )


def list_prepared() -> list[PreparedEnvironment]:
    """List Studio engine-managed environments in the isolate cache.

    Recognizes both current ``engine.managed_by`` entries and legacy
    ``engine.framework`` entries created before the isolate unification.
    Environments prepared by Runtime-only applications are left untouched.

    Returns:
        Prepared environments sorted by owner, name, accelerator, and path.
    """
    managed = [environment for environment in isolate.list_prepared() if _is_engine_managed(environment)]
    return sorted(
        managed,
        key=lambda item: (*environment_identity(item), str(item.path)),
    )


def prune_prepared(current: Iterable[Environment]) -> list[Path]:
    """Remove Studio-managed cached environments whose canonical key is no longer declared.

    Matches by canonical ``Environment.key()`` across *current* so renaming an
    environment or retiring an enablement alias does not delete a still-current
    cache entry. Environments not managed by Studio are left untouched.

    Args:
        current: Every environment declared by installed engines and their enablements.

    Returns:
        Paths of removed worker environments.
    """
    valid_keys: set[str] = set()
    for env in current:
        if env.accelerators:
            valid_keys.update(env.key(accel) for accel in env.accelerators)
        else:
            valid_keys.add(env.key())

    removed = []
    for environment in list_prepared():
        if environment.key not in valid_keys:
            isolate.remove_prepared(environment)
            removed.append(environment.path)
    return sorted(removed)


def prune() -> list[Path]:
    """Prune Studio-managed cached environments that installed engines no longer declare.

    Returns:
        Paths of removed worker environments.
    """
    from . import Engine  # ruff: ignore[import-outside-top-level]  # Avoid import cycle during package init.

    frameworks = {owner for environment in list_prepared() if (owner := environment_identity(environment)[0])}
    frameworks.update(Engine.names())
    current: list[Environment] = []
    for owner in frameworks:
        try:
            current.extend(Engine.get(owner).environments())
        except ValueError:
            continue
    return prune_prepared(current)


def _normalize_distribution_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


__all__ = [
    "PreparedEnvironment",
    "list_prepared",
    "locked_version",
    "prepare",
    "prune",
    "prune_prepared",
    "resolve_accelerator",
    "supported_versions",
]
