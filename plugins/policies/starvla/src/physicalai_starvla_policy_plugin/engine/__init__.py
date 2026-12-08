# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Studio training entry point; all model imports live in the locked worker."""

from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar

from physicalai.engine import (
    Enablement,
    Environment,
    Run,
    TrainingEngine,
    run_cli,
    run_worker,
    visible_devices,
)
from physicalai.inference.utils import ModalityIoSpec

from physicalai_starvla_policy_plugin import envs
from physicalai_starvla_policy_plugin.models import BACKBONE_VARIABLE
from physicalai_starvla_policy_plugin.runtime.descriptor import RUN_INFO, IoSpec, framework_from_config

from .openvino_packaging import write_openvino_package
from .packaging import backbone_from_config, write_package

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from physicalai.engine import TrainHooks


# The framework the host chose the worker environment for; the training worker refuses any other.
FRAMEWORK_VARIABLE = "PHYSICALAI_STARVLA_FRAMEWORK"
# Devices that leave the worker every GPU the caller exposes.
_ALL_VISIBLE_DEVICES = frozenset({"auto", "cuda", "gpu"})

# StarVLA has no OpenVINO path; the plugin adds one, converting in its own locked environment,
# which every framework with an OpenVINO export shares.
OPENVINO_ENABLEMENT = Enablement(
    name=envs.QWENGR00T_OPENVINO.name,
    provides={policy: {"export": ("openvino",)} for policy in envs.OPENVINO_EXPORT_ENVIRONMENTS},
    upstream=f"https://github.com/starVLA/starVLA@{envs.QWENGR00T_OPENVINO.revision} + OpenVINO and NNCF",
    env=envs.QWENGR00T_OPENVINO.env,
)
# Qwen3.5 backbones (framework.qwenvl.base_vlm) train and run in the frameworks' own environment;
# the plugin validated them for QwenGR00T, QwenPI and QwenOFT.
QWEN35_ENABLEMENT = Enablement(
    name="qwen35",
    provides={policy: {"backbone": (envs.QWEN35_BACKBONE,)} for policy in envs.QWEN35_ENVIRONMENTS},
    upstream=f"https://github.com/starVLA/starVLA@{envs.QWENGR00T_QWEN35.revision}",
)


@dataclasses.dataclass(frozen=True)
class StarVLAExportOptions:
    """Settings for ``StarVLAEngine.export``; a run trained by this plugin needs none of them.

    Attributes:
        backbone_path: Local backbone folder (Qwen3-VL, Qwen3.5, Cosmos-Predict2 or Wan2.2-TI2V).
            Default: the run record's.
        io: Robot mapping: cameras, state and action slices, as an ``IoSpec``, ``ModalityIoSpec``,
            or path to a JSON file. Default: the ``io.json`` beside the run.
        unnorm_key: Key of the normalization statistics in ``dataset_statistics.json``. Default: the
            run record's.
        openvino_weights: OpenVINO weight format, ``fp32``, ``fp16`` or ``int8``; ``openvino`` only.
            Default: ``fp16``.
        image_size: Camera (height, width) the OpenVINO graphs are exported for; ``openvino`` only.
            Default: the training dataset's camera resolution.
        overrides: ``KEY=VALUE`` changes to the packaged ``config.yaml``, as StarVLA's
            ``--config_override`` takes them, for example a published checkpoint's compatibility
            flag. The model is built from the packaged config, so they apply at inference and to
            the OpenVINO graphs; ``package.json`` records them. Settings the package is built from
            (framework, backbone, ``include_state``, action horizon, FAST tokenizer) are refused.
    """

    backbone_path: str | Path | None = None
    io: IoSpec | ModalityIoSpec | str | Path | None = None
    unnorm_key: str | None = None
    openvino_weights: str | None = None
    image_size: tuple[int, int] | None = None
    overrides: Sequence[str] = ()


class StarVLAEngine(TrainingEngine):
    """Train StarVLA frameworks in per-framework worker environments and export them for Runtime.

    Each framework (``framework.name`` in the training YAML) maps to its own locked environment in
    ``policy_envs``; the ``qwen35`` enablement lists the frameworks validated on a Qwen3.5 backbone
    (``framework.qwenvl.base_vlm``). There is no default environment: an unlisted framework is
    rejected rather than run with another framework's dependencies.
    """

    framework: ClassVar[str] = envs.FRAMEWORK
    env: ClassVar[Environment | None] = None
    policy_envs: ClassVar[Mapping[str, Environment]] = MappingProxyType(
        {policy: spec.env for policy, spec in envs.POLICY_ENVIRONMENTS.items()},
    )
    enablements: ClassVar[tuple[Enablement, ...]] = (OPENVINO_ENABLEMENT, QWEN35_ENABLEMENT)
    stock_export_formats: ClassVar[tuple[str, ...]] = ("native",)

    @classmethod
    def cli(cls, argv: Sequence[str], *, interpreter: str | Path | None = None) -> int:
        """Pass native --config_yaml and OmegaConf dotlist arguments to the framework's worker.

        Returns:
            Native process exit code.
        """
        config, overrides = _config_from_cli(argv)
        policy = framework_from_config(config, overrides)
        spec = envs.for_policy(policy, backbone_from_config(config, overrides))
        variables = {"PHYSICALAI_STARVLA_PROVENANCE": json.dumps(spec.provenance()), BACKBONE_VARIABLE: spec.backbone}
        if policy is not None:
            variables[FRAMEWORK_VARIABLE] = spec.policy
        return run_cli(
            spec.env,
            argv,
            entrypoint=envs.WORKER_DIR,
            handler="starvla_train_worker",
            accelerator="cuda",
            interpreter=interpreter,
            extra_env=variables,
        )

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
        """Train with Studio-owned dataset root, output directory, and CUDA device.

        Settings contain config_yaml, optional native KEY=VALUE overrides, and optional
        ``all_devices``: train on every GPU the caller exposes (``CUDA_VISIBLE_DEVICES``), one
        data-parallel process per GPU, with ``device="cuda"``. The per-device batch size stays as
        configured, so each step uses that many samples per GPU.
        The dataset root contains the datasets named by the config's data_mix.

        Returns:
            Native training output and final checkpoint.

        Raises:
            ValueError: If settings, device, or output name are invalid.
            TypeError: If ``all_devices`` is not a boolean.
        """
        unknown = set(settings) - {"config_yaml", "overrides", "all_devices"}
        if unknown or not isinstance(settings.get("config_yaml"), (str, Path)):
            msg = "StarVLA settings require config_yaml, and allow overrides and all_devices only."
            raise ValueError(msg)
        all_devices = settings.get("all_devices", False)
        if not isinstance(all_devices, bool):
            msg = "all_devices must be true or false."
            raise TypeError(msg)
        if all_devices and device not in _ALL_VISIBLE_DEVICES:
            msg = (
                "all_devices trains on every visible GPU: use device='cuda' and choose GPUs with CUDA_VISIBLE_DEVICES."
            )
            raise ValueError(msg)
        overrides = settings.get("overrides", [])
        if not isinstance(overrides, (list, tuple)) or any(not isinstance(v, str) or "=" not in v for v in overrides):
            msg = "overrides must be a list of KEY=VALUE strings."
            raise ValueError(msg)
        output = output_dir.expanduser().absolute()
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", output.name):
            msg = "The output directory name must use 1-64 letters, digits, underscores, or hyphens."
            raise ValueError(msg)
        device_variables = visible_devices(device)
        config_yaml = Path(settings["config_yaml"]).expanduser().resolve(strict=True)
        spec = envs.for_policy(
            framework_from_config(config_yaml, overrides) or "",
            backbone_from_config(config_yaml, overrides),
        )
        variables = {
            **device_variables,
            "PHYSICALAI_STARVLA_PROVENANCE": json.dumps(spec.provenance()),
            FRAMEWORK_VARIABLE: spec.policy,
            BACKBONE_VARIABLE: spec.backbone,
        }
        argv = [
            "--config_yaml",
            str(config_yaml),
            *overrides,
            f"datasets.vla_data.data_root_dir={json.dumps(str(dataset.expanduser().resolve(strict=True)))}",
            f"run_root_dir={json.dumps(str(output.parent))}",
            f"run_id={output.name}",
            *(["--all_devices"] if all_devices else []),
        ]
        return run_worker(
            spec.env,
            envs.WORKER_DIR,
            handler="starvla_train_worker",
            kwargs={"argv": argv},
            device="cuda",
            accelerator="cuda",
            hooks=hooks,
            interpreter=interpreter,
            extra_env=variables,
        )

    @classmethod
    def export(
        cls,
        source: Run | str | Path,
        output_path: str | Path,
        backend: str | None = "native",
        *,
        options: StarVLAExportOptions | None = None,
        interpreter: str | Path | None = None,
        **export_options: Any,  # ruff: ignore[any-type]  # Fields of StarVLAExportOptions.
    ) -> Path:
        """Package a checkpoint for Runtime: ``native`` (isolated CUDA worker) or ``openvino`` (in-process).

        A run trained by this plugin needs no options: the backbone and normalization key come from
        its ``physicalai_run.json``, which must record the installed environment's pins, and the robot
        mapping from the ``io.json`` beside it. Options replace those settings, or supply them for a
        checkpoint without a run record, such as one of StarVLA's published checkpoints converted to
        safetensors; with all three given, the record is not read, so a run recorded with other pins
        (made before the workers moved to Python 3.11) exports too. Pass either
        ``options=StarVLAExportOptions(...)`` or its fields as keywords, so callers using
        ``Engine.get("starvla")`` need not import the plugin.

        ``native`` copies the checkpoint and local backbone for the isolated CUDA worker. ``openvino``
        converts on CPU in the locked export environment (``interpreter`` replaces it), checks the
        graphs against StarVLA's PyTorch, and writes a package that runs in-process on any OpenVINO
        device; ``openvino_weights``, ``image_size`` and ``interpreter`` apply to it only.

        Returns:
            Runtime package directory.

        Raises:
            ValueError: If the backend or an option is unsupported, both ``options`` and keyword
                options are given, a setting is missing, the run record has other pins, or a config
                override is malformed or changes a setting the package is built from.
        """
        selected = "native" if backend is None else backend
        if selected not in {"native", "openvino"}:
            msg = "StarVLA exports native or openvino Runtime packages."
            raise ValueError(msg)
        if options is not None and export_options:
            msg = "Pass either options=StarVLAExportOptions(...) or keyword export options, not both."
            raise ValueError(msg)
        unknown = set(export_options) - {field.name for field in dataclasses.fields(StarVLAExportOptions)}
        if unknown:
            known = ", ".join(field.name for field in dataclasses.fields(StarVLAExportOptions))
            msg = f"Unknown StarVLA export options {sorted(unknown)}; the options are {known}."
            raise ValueError(msg)
        resolved = options if options is not None else StarVLAExportOptions(**export_options)
        if selected == "native" and (
            resolved.openvino_weights is not None or resolved.image_size is not None or interpreter is not None
        ):
            msg = "openvino_weights, image_size and interpreter apply to the openvino backend only."
            raise ValueError(msg)
        checkpoint = cls.checkpoint_path(source)
        backbone, io, unnorm_key = _export_settings(checkpoint, resolved)
        if selected == "openvino":
            return write_openvino_package(
                checkpoint,
                Path(output_path),
                backbone=backbone,
                io=io,
                unnorm_key=unnorm_key,
                weights=resolved.openvino_weights or "fp16",
                image_size=resolved.image_size,
                interpreter=interpreter,
                overrides=resolved.overrides,
            )
        return write_package(
            checkpoint,
            Path(output_path),
            backbone=backbone,
            io=io,
            unnorm_key=unnorm_key,
            overrides=resolved.overrides,
        )

    @classmethod
    def policies(cls) -> list[str]:
        """Return the StarVLA frameworks that have a worker environment."""
        return sorted(envs.POLICY_ENVIRONMENTS)

    @classmethod
    def config_schema(cls, policy: str) -> dict[str, Any]:
        """Describe the small host facade over the upstream YAML configuration.

        Returns:
            JSON schema for headless training settings.

        Raises:
            ValueError: If the policy is not provided by this engine.
        """
        if policy not in envs.POLICY_ENVIRONMENTS:
            msg = f"Unknown StarVLA policy {policy!r}."
            raise ValueError(msg)
        return {
            "type": "object",
            "required": ["config_yaml"],
            "additionalProperties": False,
            "properties": {
                "config_yaml": {"type": "string"},
                "overrides": {"type": "array", "items": {"type": "string"}},
                "all_devices": {"type": "boolean"},
            },
        }


def _policy_from_cli(arguments: Sequence[str]) -> str | None:
    """Read the framework a native command line trains: its ``--config_yaml`` plus dotlist overrides.

    Returns:
        The framework name, or ``None`` without a readable config (e.g. ``--help``).
    """
    return framework_from_config(*_config_from_cli(arguments))


def _config_from_cli(arguments: Sequence[str]) -> tuple[str | None, list[str]]:
    """Split a native command line into its readable ``--config_yaml`` and its dotlist overrides.

    Returns:
        The config path (``None`` if missing or unreadable) and the ``KEY=VALUE`` overrides.
    """
    config: str | None = None
    overrides: list[str] = []
    remaining = iter(arguments)
    for argument in remaining:
        if argument == "--config_yaml":
            config = next(remaining, None)
        elif argument.startswith("--config_yaml="):
            config = argument.partition("=")[2]
        elif "=" in argument:
            overrides.append(argument)
    if config is not None and not Path(config).expanduser().is_file():
        config = None
    return config, overrides


def _resolve_io(io: IoSpec | ModalityIoSpec | str | Path) -> IoSpec:
    """Resolve an ``IoSpec``, ``ModalityIoSpec``, or JSON file path into a validated ``IoSpec``.

    Returns:
        Validated robot I/O mapping.

    Raises:
        TypeError: If ``io`` is not an ``IoSpec``, ``ModalityIoSpec``, or path.
    """
    if isinstance(io, IoSpec):
        return io
    if isinstance(io, ModalityIoSpec):
        return IoSpec(cameras=io.cameras, state=io.state, action=io.action)
    if isinstance(io, (str, Path)):
        return IoSpec.from_dict(json.loads(Path(io).expanduser().read_text(encoding="utf-8")))
    msg = f"io must be an IoSpec, ModalityIoSpec, or path to a JSON file, got {type(io).__name__}."
    raise TypeError(msg)


def _export_settings(checkpoint: Path, options: StarVLAExportOptions) -> tuple[Path, IoSpec, str]:
    """The backbone, robot mapping and normalization key: from the options, else from the run.

    Returns:
        Backbone folder, robot mapping and normalization key.

    Raises:
        ValueError: If a setting is missing for a checkpoint without a run record or ``io.json``, or
            the run record supplying one was made with other environment pins.
    """
    if options.backbone_path is not None and options.io is not None and options.unnorm_key is not None:
        return Path(options.backbone_path), _resolve_io(options.io), options.unnorm_key
    root = checkpoint.parents[1]
    missing = [name for name in ("backbone_path", "io", "unnorm_key") if getattr(options, name) is None]
    if not (root / RUN_INFO).is_file():
        msg = f"The checkpoint has no {RUN_INFO} beside its run; pass {', '.join(missing)}."
        raise ValueError(msg)
    record = json.loads((root / RUN_INFO).read_text())
    policy = framework_from_config(root / "config.yaml") or ""
    spec = envs.for_policy(policy, envs.backbone_for(policy, record.get("backbone_path")))
    if record.get("environment") != spec.provenance():
        msg = (
            f"Training record pins differ from the installed StarVLA {spec.policy} environment; "
            "pass backbone_path, io and unnorm_key to export without it."
        )
        raise ValueError(msg)
    io = _resolve_io(options.io) if options.io is not None else None
    if io is None:
        if not (root / "io.json").is_file():
            msg = "The run has no io.json; pass io."
            raise ValueError(msg)
        io = _resolve_io(root / "io.json")
    backbone = Path(options.backbone_path if options.backbone_path is not None else record["backbone_path"])
    return backbone, io, options.unnorm_key if options.unnorm_key is not None else record["unnorm_key"]


__all__ = [
    "FRAMEWORK_VARIABLE",
    "OPENVINO_ENABLEMENT",
    "QWEN35_ENABLEMENT",
    "StarVLAEngine",
    "StarVLAExportOptions",
]
