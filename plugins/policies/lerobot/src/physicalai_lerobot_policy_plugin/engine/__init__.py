# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native LeRobot engine, isolated from the Studio host environment."""

from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from physicalai.engine import (
    Enablement,
    Environment,
    Run,
    TrainHooks,
    TrainingEngine,
    run_cli,
    run_worker,
)
from physicalai_lerobot_policy_plugin.envs import TRAIN_ENV, WORKER_FILE
from physicalai_lerobot_policy_plugin.validation import require_supported_policy

from .cli import (
    cli_options,
    dataclass_json_schema,
    device_from_cli,
    flatten_settings,
    host_lerobot_version,
    native_value,
    resolve_worker_device,
    settings_device,
    settings_to_flags,
)

if TYPE_CHECKING:
    from lerobot.configs.train import TrainPipelineConfig

# LeRobot trains `reward_model` instead of `policy` when one is set; the worker also checks this.
_REWARD_MODEL_UNSUPPORTED = "LeRobot reward-model training is not supported; set only `policy` options."


class LeRobotEngine(TrainingEngine):
    """Run LeRobot's own trainer in a version-locked worker environment.

    LeRobot 0.7 unifies all compatible policy extras under one dependency pin set, so
    every policy shares one locked ``envs/train/`` environment (per accelerator).
    """

    framework: ClassVar[str] = "lerobot"
    env: ClassVar[Environment] = TRAIN_ENV
    stock_export_formats: ClassVar[tuple[str, ...]] = ("native",)
    native_cli: ClassVar[str | None] = "lerobot-train"
    enablements: ClassVar[tuple[Enablement, ...]] = ()

    def __init__(self, *, interpreter: str | Path | None = None) -> None:
        """Create a LeRobot engine with a managed or explicitly supplied interpreter."""
        self._interpreter = Path(interpreter).expanduser() if interpreter is not None else None

    def train(self, config: TrainPipelineConfig, hooks: TrainHooks | None = None) -> Run:
        """Serialize a LeRobot config and execute LeRobot's native training CLI.

        The host and worker must use the same LeRobot version when exchanging a
        native config object. Call :meth:`cli` with native flags or a config file
        when that version cannot be matched.

        Returns:
            Native run output and checkpoint paths.

        Raises:
            FileNotFoundError: If config serialization does not write ``train_config.json``.
            TypeError: If *config* is not a native serializable LeRobot config.
            ValueError: If *config* trains a reward model or invalid policy, or the native
                device is unsupported by the worker environment.
        """
        save_pretrained = getattr(config, "save_pretrained", None)
        if not callable(save_pretrained):
            msg = "LeRobotEngine.train() requires a native TrainPipelineConfig with save_pretrained()."
            raise TypeError(msg)
        if getattr(config, "reward_model", None) is not None:
            raise ValueError(_REWARD_MODEL_UNSUPPORTED)

        policy = getattr(config, "policy", None)
        require_supported_policy(getattr(policy, "type", None))
        expected_version = host_lerobot_version(TRAIN_ENV)
        device, worker_accelerator = resolve_worker_device(
            getattr(policy, "device", None),
            allowed=TRAIN_ENV.accelerators,
        )
        with tempfile.TemporaryDirectory(prefix="physicalai-lerobot-config-") as temporary:
            config_dir = Path(temporary)
            save_pretrained(config_dir)
            config_path = config_dir / "train_config.json"
            if not config_path.is_file():
                msg = "LeRobot TrainPipelineConfig.save_pretrained() did not write train_config.json."
                raise FileNotFoundError(msg)
            return run_worker(
                TRAIN_ENV,
                WORKER_FILE,
                kwargs={"argv": [f"--config_path={config_path}"]},
                device=device,
                hooks=hooks,
                accelerator=worker_accelerator,
                interpreter=self._interpreter,
                expected_version=expected_version,
            )

    @classmethod
    def cli(
        cls,
        argv: Sequence[str],
        *,
        interpreter: str | Path | None = None,
    ) -> int:
        """Run ``lerobot-train`` with inherited standard streams and its exact exit code.

        In a managed environment the command runs through ``worker.py``, which validates the
        resolved policy identifier and rejects reward models once LeRobot parses its CLI and
        config files. A user-managed *interpreter* runs ``lerobot-train`` as given.

        Returns:
            The native command's exit status.

        Raises:
            ValueError: If the command line sets a reward model, an invalid policy identifier,
                or a device with no matching worker profile.
        """
        if interpreter is not None:
            return super().cli(argv, interpreter=interpreter)
        if any(argument.startswith("--reward_model.") for argument in argv):
            raise ValueError(_REWARD_MODEL_UNSUPPORTED)
        options = cli_options(argv)
        if "--policy.type" in options:
            require_supported_policy(options["--policy.type"])
        _, accelerator = resolve_worker_device(device_from_cli(options), allowed=TRAIN_ENV.accelerators)
        return run_cli(TRAIN_ENV, argv, entrypoint=WORKER_FILE, accelerator=accelerator)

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
        """Run headless training with Studio-owned dataset/output/device overrides.

        Returns:
            Native run output and checkpoint paths.

        Raises:
            ValueError: If the settings set a reward model, an invalid policy identifier, or
                an unsupported device.
        """
        flattened: dict[str, object] = {}
        flatten_settings(settings, "", flattened)
        if any(
            value is not None and (name == "reward_model" or name.startswith("reward_model."))
            for name, value in flattened.items()
        ):
            raise ValueError(_REWARD_MODEL_UNSUPPORTED)
        if "policy.type" in flattened:
            require_supported_policy(flattened["policy.type"])
        configured_device = settings_device(flattened)
        requested_device = (
            configured_device if device.strip().lower() == "auto" and configured_device is not None else device
        )
        resolved_device, accelerator = resolve_worker_device(requested_device, allowed=TRAIN_ENV.accelerators)
        flattened.update(
            {
                "dataset.repo_id": "local",
                "dataset.root": str(dataset),
                "output_dir": str(output_dir),
                "policy.device": resolved_device,
            },
        )
        flags = [f"--{name}={native_value(value)}" for name, value in flattened.items()]
        return run_worker(
            TRAIN_ENV,
            WORKER_FILE,
            kwargs={"argv": flags},
            device=resolved_device,
            hooks=hooks,
            accelerator=accelerator,
            interpreter=interpreter,
        )

    @classmethod
    def export(
        cls,
        source: Run | str | Path,
        output_path: str | Path,
        backend: str | None = "native",
        **options: object,
    ) -> Path:
        """Package a native LeRobot checkpoint for Physical AI Runtime inference.

        Args:
            source: Trained ``Run`` or local checkpoint directory.
            output_path: Destination directory for the Runtime package (must not exist yet).
            backend: Target export backend (``"native"``).
            **options: Reserved for future export backends; rejected for ``"native"``.

        Returns:
            The completed Runtime package directory.

        Raises:
            ValueError: If *backend* is not ``"native"``, unsupported options are passed,
                or the checkpoint policy type/processors are invalid.
        """
        selected_backend = "native" if backend is None else backend
        if selected_backend != "native":
            msg = f"{cls.framework} supports only native export, got {backend!r}."
            raise ValueError(msg)
        if options:
            msg = f"{cls.framework} native export does not accept extra options: {', '.join(sorted(options))}."
            raise ValueError(msg)
        from .packaging import package_lerobot_checkpoint  # ruff: ignore[import-outside-top-level]

        return package_lerobot_checkpoint(source, Path(output_path))

    @classmethod
    def policies(cls) -> list[str]:
        """List the LeRobot policy types this plugin supports.

        Returns:
            Supported policy identifiers that LeRobot's installed config registry provides.
        """
        import_module("lerobot.policies")
        from lerobot.configs.policies import PreTrainedConfig  # ruff: ignore[import-outside-top-level]

        choices = PreTrainedConfig.get_known_choices()
        names = choices.keys() if isinstance(choices, Mapping) else choices
        return sorted(policy for policy in names if isinstance(policy, str))

    @classmethod
    def config_schema(cls, policy: str) -> dict[str, Any]:
        """Return LeRobot's native training schema specialized for one policy.

        Raises:
            ValueError: If *policy* is invalid or not enabled by this plugin.
        """
        normalized = require_supported_policy(policy)
        if normalized not in cls.policies():
            msg = f"LeRobot policy {policy!r} is not enabled by this plugin."
            raise ValueError(msg)

        from lerobot.configs.policies import PreTrainedConfig  # ruff: ignore[import-outside-top-level]
        from lerobot.configs.train import TrainPipelineConfig  # ruff: ignore[import-outside-top-level]

        policy_config = PreTrainedConfig.get_choice_class(normalized)
        schema = dataclass_json_schema(TrainPipelineConfig)
        schema["properties"]["policy"] = dataclass_json_schema(policy_config)
        return schema


__all__ = ["LeRobotEngine", "settings_to_flags"]
