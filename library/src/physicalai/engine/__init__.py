# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Framework-neutral APIs for framework and model-repository engines.

Engine classes are discovered lazily from the ``physicalai.engines`` entry
point group. Every engine packages models for Runtime; :class:`TrainingEngine`
subclasses also train. Isolated environments are declared as Runtime
:class:`~physicalai.isolate.Environment` values (built from a bundled project or
a pinned Git checkout with optional patch series). Importing this module does
not import Lightning, LeRobot, PyTorch, or Runtime inference adapters.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Literal, overload

from physicalai.isolate import (
    BundledPatches,
    BundledProject,
    Environment,
    GitProject,
    PatchFile,
    PatchSeries,
    PreparedEnvironment,
    ProjectSource,
    PublishedPatches,
    SyncProfile,
    resolve_accelerator,
)

from . import _registry
from ._environment import (
    list_prepared,
    locked_version,
    prepare,
    prune,
    prune_prepared,
    supported_versions,
)
from ._packaging import copy_files, staged_package
from ._runner import WorkerProtocolError, run_cli, run_job, run_worker, visible_devices
from ._types import Capabilities, Enablement, Run, TrainHooks, TrainingCancelledError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Any

    from physicalai.inference.model import InferenceModel

    from physicalai.train.trainer import Trainer


class Engine(ABC):
    """Common contract for one framework or model repository.

    Every engine packages models for Runtime and reports what it provides.
    Engines that also train subclass :class:`TrainingEngine`. Capabilities that
    need different framework code, such as a patched export path, are declared
    as :class:`Enablement` entries, each optionally with its own
    :class:`~physicalai.isolate.Environment`.

    Policies whose dependencies differ from the engine's default environment map
    to their own :class:`~physicalai.isolate.Environment` in ``policy_envs``.
    Several policies may share one environment; every other policy uses ``env``.
    """

    framework: ClassVar[str]
    env: ClassVar[Environment | None] = None
    policy_envs: ClassVar[Mapping[str, Environment]] = MappingProxyType({})
    enablements: ClassVar[tuple[Enablement, ...]] = ()
    stock_export_formats: ClassVar[tuple[str, ...]] = ()

    @classmethod
    @abstractmethod
    def export(
        cls,
        source: Run | str | Path,
        output_path: str | Path,
        backend: str | None = None,
        **options: Any,  # ruff: ignore[any-type]  # Export options are framework-specific.
    ) -> Path:
        """Package a native checkpoint for Runtime inference."""

    @classmethod
    @abstractmethod
    def policies(cls) -> list[str]:
        """List policy identifiers this engine provides."""

    @classmethod
    def checkpoint_path(cls, source: Run | str | Path) -> Path:
        """Resolve a run of this engine, or a path, to an existing checkpoint path.

        Engines check the checkpoint's own files, such as a native ``config.json``, themselves.

        Returns:
            The absolute checkpoint path, with symbolic links resolved.

        Raises:
            ValueError: If the run belongs to another framework or has no checkpoint.
        """
        if isinstance(source, Run):
            if source.framework != cls.framework or source.checkpoint is None:
                msg = f"Export needs a {cls.framework} run with a checkpoint."
                raise ValueError(msg)
            source = source.checkpoint
        return Path(source).expanduser().resolve(strict=True)

    @classmethod
    def environments(cls) -> tuple[Environment, ...]:
        """Return the engine's own, per-policy, and enablement environments.

        An environment shared by several policies or enablements, or equal to the engine's own,
        is listed once.

        Returns:
            Declared environments.

        Raises:
            ValueError: If two distinct environments share a name.
        """
        declared: list[Environment] = [cls.env] if cls.env is not None else []
        for env in cls.policy_envs.values():
            if env not in declared:
                declared.append(env)
        for enablement in cls.enablements:
            if enablement.env is not None and enablement.env not in declared:
                declared.append(enablement.env)
        names = [env.name or "default" for env in declared]
        if len(names) != len(set(names)):
            msg = f"Engine {cls.framework!r} declares duplicate environment names: {names}."
            raise ValueError(msg)
        return tuple(declared)

    @classmethod
    def environment_for_policy(cls, policy: str | None) -> Environment:
        """Return the environment that trains *policy*.

        Like :meth:`environment`, this raises ``ValueError`` when neither the policy nor the
        engine declares an environment.

        Args:
            policy: Native policy type, or ``None`` when it is not known.

        Returns:
            The policy's own environment when declared, otherwise the engine's.
        """
        if policy is not None and policy in cls.policy_envs:
            return cls.policy_envs[policy]
        return cls.environment()

    @classmethod
    def environment(cls, name: str | None = None) -> Environment:
        """Return the engine's environment, or the environment of enablement *name*.

        Returns:
            The selected environment.

        Raises:
            ValueError: If the engine or enablement declares no such environment.
        """
        if name is None:
            if cls.env is None:
                msg = f"Engine {cls.framework!r} does not use a managed worker environment."
                raise ValueError(msg)
            return cls.env
        for enablement in cls.enablements:
            if enablement.name == name and enablement.env is not None:
                return enablement.env
        available = ", ".join(enablement.name for enablement in cls.enablements if enablement.env is not None)
        msg = f"Engine {cls.framework!r} has no enablement environment {name!r}. Available: {available or '<none>'}."
        raise ValueError(msg)

    @classmethod
    def capabilities(cls, policy: str) -> Capabilities:
        """Return stock and validated enablement capabilities for *policy*.

        Training accelerators are reported only by :class:`TrainingEngine` subclasses.
        An enablement entry keyed by ``"*"`` applies to every policy of the engine.

        Raises:
            ValueError: If *policy* is not provided by this engine.
        """
        if policy not in cls.policies():
            msg = f"Unknown {cls.framework} policy {policy!r}."
            raise ValueError(msg)

        trains = issubclass(cls, TrainingEngine)
        accelerators: set[str] = set()
        if trains:
            accelerators.update(getattr(cls, "training_accelerators", ()))
            policy_env = cls.policy_envs.get(policy, cls.env)
            if policy_env is not None:
                accelerators.update(policy_env.accelerators)
        export_formats = set(cls.stock_export_formats)
        active_enablements: list[str] = []
        for enablement in cls.enablements:
            provides = enablement.provides.get(policy) or enablement.provides.get("*")
            if provides is None:
                continue
            if trains:
                accelerators.update(provides.get("train", ()))
            export_formats.update(provides.get("export", ()))
            active_enablements.append(enablement.name)
        return Capabilities(
            training_accelerators=tuple(sorted(accelerators)),
            export_formats=tuple(sorted(export_formats)),
            enablements=tuple(sorted(active_enablements)),
        )

    @overload
    @classmethod
    def create(
        cls,
        name: Literal["physicalai"],
        /,
        **options: Any,  # ruff: ignore[any-type]  # Engine constructor options are framework-specific.
    ) -> Trainer: ...

    @overload
    @classmethod
    def create(
        cls,
        name: str,
        /,
        **options: Any,  # ruff: ignore[any-type]  # Engine constructor options are framework-specific.
    ) -> Engine: ...

    @classmethod
    def create(cls, name: str, /, **options: Any) -> Engine:
        """Instantiate the engine registered as *name*.

        Returns:
            An instance of the selected engine. Prefer its concrete class for static option checking.
        """
        engine_class = cls.get(name)
        return engine_class(**options)

    @overload
    @classmethod
    def get(cls, name: Literal["physicalai"], /) -> type[Trainer]: ...

    @overload
    @classmethod
    def get(cls, name: str, /) -> type[Engine]: ...

    @classmethod
    def get(cls, name: str, /) -> type[Engine]:
        """Return the engine class registered as *name*.

        Returns:
            The class registered under *name*.
        """
        return _registry.get_engine(name, Engine)

    @classmethod
    def names(cls) -> list[str]:
        """List installed engine identifiers without importing engine modules.

        Returns:
            Installed engine identifiers in sorted order.
        """
        return _registry.names()

    @staticmethod
    def load(package: str | Path, **kwargs: Any) -> InferenceModel:  # ruff: ignore[any-type]  # Runtime accepts adapter options.
        """Load a Runtime policy package through the Runtime API.

        Returns:
            The initialized Runtime inference model.
        """
        from physicalai.inference.model import InferenceModel as RuntimeInferenceModel  # ruff: ignore[import-outside-top-level]

        return RuntimeInferenceModel(package, **kwargs)


class TrainingEngine(Engine):
    """An engine that also trains through its framework's native recipe.

    Subclasses whose ``physicalai train <framework>`` command is a straight passthrough to one
    native executable set ``native_cli`` (for example ``"lerobot-train"``) and inherit :meth:`cli`.
    """

    training_accelerators: ClassVar[tuple[str, ...]] = ()
    native_cli: ClassVar[str | None] = None

    @classmethod
    def cli(
        cls,
        argv: Sequence[str],
        *,
        interpreter: str | Path | None = None,
    ) -> int:
        """Run the framework's native training CLI and return its exit code.

        The default implementation runs ``native_cli`` in the engine's environment with inherited
        streams; override it when the command line needs translation or validation.

        Returns:
            The native command's exit status.

        Raises:
            NotImplementedError: If the subclass neither sets ``native_cli`` nor overrides :meth:`cli`.
        """
        if cls.native_cli is None:
            msg = f"Engine {cls.framework!r} must define native_cli or override cli()."
            raise NotImplementedError(msg)
        return run_cli(cls.environment(), [cls.native_cli, *argv], interpreter=interpreter)

    def train(
        self,
        config: Any,  # ruff: ignore[any-type]  # Native framework config object or argv.
        hooks: TrainHooks | None = None,
    ) -> Run:
        """Train using a framework-native configuration object or argument list.

        Raises:
            NotImplementedError: If the engine exposes only :meth:`run` / :meth:`cli`.
        """
        del config, hooks
        msg = f"Engine {self.framework!r} does not implement native train(); use run() or cli()."
        raise NotImplementedError(msg)

    @classmethod
    @abstractmethod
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
        """Run a headless training job from native settings and standard inputs."""

    @classmethod
    @abstractmethod
    def config_schema(cls, policy: str) -> dict[str, Any]:
        """Return the native training config schema for *policy*."""


__all__ = [
    "BundledPatches",
    "BundledProject",
    "Capabilities",
    "Enablement",
    "Engine",
    "Environment",
    "GitProject",
    "PatchFile",
    "PatchSeries",
    "PreparedEnvironment",
    "ProjectSource",
    "PublishedPatches",
    "Run",
    "SyncProfile",
    "TrainHooks",
    "TrainingCancelledError",
    "TrainingEngine",
    "WorkerProtocolError",
    "copy_files",
    "list_prepared",
    "locked_version",
    "prepare",
    "prune",
    "prune_prepared",
    "resolve_accelerator",
    "run_cli",
    "run_job",
    "run_worker",
    "staged_package",
    "supported_versions",
    "visible_devices",
]
