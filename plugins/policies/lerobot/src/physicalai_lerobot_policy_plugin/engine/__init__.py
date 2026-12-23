# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native LeRobot engine, isolated from the Studio host environment."""

from __future__ import annotations

import ast
import json
import logging
import re
import tempfile
from contextlib import suppress
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import import_module, resources  # nosemgrep  # Python 3.10+ only.
from importlib import util as importlib_util
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from physicalai import isolate
from physicalai.engine import (
    Enablement,
    Environment,
    Run,
    TrainHooks,
    TrainingEngine,
    run_cli,
    run_job,
    run_worker,
)

from physicalai_lerobot_policy_plugin.envs import (
    EXPORT_ENV,
    EXPORT_WORKER,
    LEROBOT_EXPORT_UPSTREAM_REF,
    OPENVINO_ENABLEMENT_DIR,
    TRAIN_ENV,
    TRAIN_WORKER,
)
from physicalai_lerobot_policy_plugin.validation import (
    is_valid_policy_name,
    require_supported_policy,
    validate_export_processor_configs,
    validate_peft_adapter_config,
)

from .cli import (
    cli_options,
    dataclass_json_schema,
    device_from_cli,
    flatten_settings,
    host_lerobot_version,
    load_native_config,
    native_value,
    resolve_worker_device,
    settings_device,
    settings_to_flags,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from lerobot.configs.train import TrainPipelineConfig

logger = logging.getLogger(__name__)

_HUB_REPO_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
# LeRobot trains `reward_model` instead of `policy` when one is set; the worker also checks this.
_REWARD_MODEL_UNSUPPORTED = "LeRobot reward-model training is not supported; set only `policy` options."
_EXPORT_BACKENDS = frozenset({"native", "openvino", "executorch_openvino"})
# LeRobot pushes the policy and its Trackio logs to the Hugging Face Hub by default; Studio runs keep both local.
_RUN_DEFAULTS: dict[str, object] = {"policy.push_to_hub": False, "trackio.push_to_hub": False}
# Canonical policy catalog locked in envs/train/uv.lock (lerobot==0.7.1), used as fallback when
# host `lerobot` is not installed (e.g., torch-free plugin installs) while preserving all worker policies.
_LOCKED_POLICIES: tuple[str, ...] = (
    "act",
    "cosmos3_edge",
    "cosmos3_nano",
    "diffusion",
    "dm05",
    "eo1",
    "evo1",
    "fastwam",
    "fineart_vla",
    "flux3",
    "g05",
    "gaussian_actor",
    "groot",
    "lawam",
    "lingbot_va",
    "lingbot_vla_v2",
    "longwam",
    "molmoact2",
    "multi_task_dit",
    "nat_vla",
    "pi0",
    "pi05",
    "pi0_fast",
    "praxis",
    "smolvla",
    "tdmpc",
    "vla_jepa",
    "vqbet",
    "wall_oss_05",
    "wall_x",
    "xvla",
)


@dataclass(frozen=True)
class LeRobotExportOptions:
    """Options controlling isolated ``lerobot-export`` compilation and packaging.

    Attributes:
        task: Task prompt for task-conditioned policies.
        dataset: Optional Hugging Face Hub dataset ``repo_id`` or local dataset directory. When unset, the
            local dataset recorded in the checkpoint's ``train_config.json`` is used if it exists on this
            machine, so the bundle takes the robot's observations as they were recorded (before the
            training ``rename_map``) instead of the pretrained policy's input features.
        dtype: Optional policy dtype override during export (``float32``, ``bfloat16``, ``float16``).
        device: Target OpenVINO device used for export-time self-check (e.g. ``"CPU"``, ``"GPU"``).
        quantize: Optional weight compression mode (e.g. ``"fp16"``, ``"int8"``, ``"int4"``).
        tolerance: Maximum allowed normalized action difference against eager PyTorch.
        max_task_tokens: Maximum token budget for policies supporting dynamic task prompts.
        n_action_steps: Optional Runtime ``ActionChunkTrimmer`` postprocessor step limit.
        seed: Random seed for generating the parity test case.
        revision: Optional Hugging Face Hub commit SHA or tag when exporting a Hub ``repo_id``.
    """

    task: str = ""
    dataset: str | None = None
    dtype: Literal["float32", "bfloat16", "float16"] | None = None
    device: str = "CPU"
    quantize: str | None = None
    tolerance: float | None = None
    max_task_tokens: int | None = None
    n_action_steps: int | None = None
    seed: int = 1000
    revision: str | None = None


class LeRobotEngine(TrainingEngine):
    """Run LeRobot's own trainer and exporter in version-locked worker environments.

    LeRobot 0.7 unifies all compatible policy extras under one dependency pin set, so
    every policy shares one locked ``envs/train/`` environment for training and one
    unified ``envs/export/`` environment for export.
    """

    framework: ClassVar[str] = "lerobot"
    env: ClassVar[Environment] = TRAIN_ENV
    stock_export_formats: ClassVar[tuple[str, ...]] = ("native",)
    native_cli: ClassVar[str | None] = "lerobot-train"
    enablements: ClassVar[tuple[Enablement, ...]] = (
        Enablement(
            name="executorch-openvino",
            provides={"*": {"export": ("executorch_openvino",)}},
            upstream=LEROBOT_EXPORT_UPSTREAM_REF,
            env=EXPORT_ENV,
        ),
        Enablement(
            name="openvino",
            provides={"*": {"export": ("openvino",)}},
            upstream="https://github.com/huggingface/lerobot (pending upstream PR)",
            env=EXPORT_ENV,
        ),
    )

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
                TRAIN_WORKER,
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

        In a managed environment the command runs through ``worker/train.py``, which validates the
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
        return run_cli(TRAIN_ENV, argv, entrypoint=TRAIN_WORKER, accelerator=accelerator)

    @classmethod
    def run(
        cls,
        settings: Mapping[str, Any],
        *,
        dataset: Path | None = None,
        output_dir: Path | None = None,
        device: str = "auto",
        hooks: TrainHooks | None = None,
        interpreter: str | Path | None = None,
    ) -> Run:
        """Run headless training with optional Studio dataset, output directory, and device overrides.

        When *dataset* is provided, ``dataset.repo_id="local"`` and ``dataset.root`` are bound to
        that local dataset path. When *dataset* is ``None``, ``settings`` may specify a Hugging Face
        Hub or streaming ``dataset.repo_id``, or ``resume=True`` with ``config_path`` to reuse the
        checkpoint's recorded dataset and output directory.

        Returns:
            Native run output and checkpoint paths.
        """
        flags, resolved_device, accelerator = _prepare_run_flags(
            settings,
            dataset=dataset,
            output_dir=output_dir,
            device=device,
        )
        return run_worker(
            TRAIN_ENV,
            TRAIN_WORKER,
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
        *,
        use_ema: bool | None = None,
        options: LeRobotExportOptions | None = None,
        interpreter: str | Path | None = None,
        **export_options: Any,  # ruff: ignore[any-type]
    ) -> Path:
        """Export or package a LeRobot policy for Physical AI Runtime inference.

        Supported backends:
        - ``"native"`` (default): packages the native PyTorch checkpoint (``.lerobot``).
          Supports full-weight and PEFT/LoRA adapter checkpoints.
        - ``"openvino"``: compiles via isolated ``lerobot-export`` to direct OpenVINO IR
          (``.xml`` + ``.bin``) inside a dual-compatible ``.lerobot-bundle`` Runtime package.
        - ``"executorch_openvino"``: compiles via isolated ``lerobot-export`` to ExecuTorch
          ``.pte`` with ``OpenvinoPartitioner`` inside a ``.lerobot-bundle`` Runtime package.

        Note on PEFT/LoRA checkpoints:
        Bundle export (``openvino`` / ``executorch_openvino``) merges the adapter into its base
        model via ``merge_and_unload()`` before tracing, so ``base_model_name_or_path`` in
        ``adapter_config.json`` must be accessible and its config feature shapes must match the
        fine-tuned checkpoint's dataset/preprocessor dimensions.

        Args:
            source: Trained ``Run``, local checkpoint directory, or Hugging Face Hub ``repo_id``.
            output_path: Destination directory for the Runtime package (must not exist yet).
            backend: Target export backend (``"native"``, ``"openvino"``, or ``"executorch_openvino"``).
            use_ema: Whether to select EMA weights (``pretrained_model_ema``) when resolving
                from a run/checkpoint step directory or ``Run``. ``None`` prefers EMA when
                configured and valid. Explicit model directory paths are always respected verbatim.
            options: Optional :class:`LeRobotExportOptions` for ``openvino`` / ``executorch_openvino``.
            interpreter: Optional user-managed Python interpreter bypassing ``envs/export/``.
            **export_options: Keyword arguments forwarded to :class:`LeRobotExportOptions`
                (e.g. ``task``, ``quantize``, ``dtype``, ``tolerance``, ``n_action_steps``) so
                callers using ``Engine.create("lerobot")`` do not need to import plugin-specific
                option classes.

        Returns:
            The completed Runtime package directory.

        Raises:
            ValueError: If *backend* or policy type is unsupported, or both *options* and
                individual export keyword arguments are given.
        """
        selected_backend = "native" if backend is None else backend
        if selected_backend not in _EXPORT_BACKENDS:
            supported = ", ".join(sorted(_EXPORT_BACKENDS))
            msg = f"{cls.framework} supports export backends ({supported}), got {backend!r}."
            raise ValueError(msg)

        if options is not None and export_options:
            msg = "Pass either `options=LeRobotExportOptions(...)` or keyword export options, not both."
            raise ValueError(msg)

        if selected_backend == "native":
            if options is not None or export_options:
                msg = "Export options are only supported for 'openvino' and 'executorch_openvino' backends."
                raise ValueError(msg)
            from .packaging import package_lerobot_checkpoint  # ruff: ignore[import-outside-top-level]

            return package_lerobot_checkpoint(source, Path(output_path), use_ema=use_ema)

        resolved_options = options if options is not None else LeRobotExportOptions(**export_options)
        return cls._export_bundle(
            source,
            Path(output_path),
            backend=selected_backend,
            options=resolved_options,
            interpreter=interpreter,
            use_ema=use_ema,
        )

    @classmethod
    def _export_bundle(
        cls,
        source: Run | str | Path,
        output_path: Path,
        *,
        backend: str,
        options: LeRobotExportOptions,
        interpreter: str | Path | None,
        use_ema: bool | None = None,
    ) -> Path:
        from .packaging import package_lerobot_bundle  # ruff: ignore[import-outside-top-level]

        policy_source, policy_type = _resolve_export_source(source, revision=options.revision, use_ema=use_ema)
        validated_policy = require_supported_policy(policy_type)
        if options.dataset is None and _is_hub_source(source):
            # A downloaded checkpoint must not choose which local directory the export reads.
            logger.info("Exporting a Hub checkpoint with the inputs in config.json; pass `dataset` to change them.")
        elif options.dataset is None:
            training_dataset = _training_dataset_root(Path(policy_source))
            if training_dataset is not None:
                logger.info("Exporting with the training dataset recorded in train_config.json: %s", training_dataset)
                options = replace(options, dataset=str(training_dataset))
        is_peft = (Path(policy_source) / "adapter_config.json").is_file()

        output_candidate = output_path.expanduser()
        if output_candidate.exists() or output_candidate.is_symlink():
            msg = f"Export directory already exists: {output_candidate}"
            raise FileExistsError(msg)
        package_root = output_candidate.resolve()
        package_root.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix=f".{package_root.name}-export-", dir=package_root.parent) as staging:
            staged_bundle_dir = Path(staging) / f"{validated_policy}.lerobot-bundle"
            export_args = _build_export_cli_args(
                policy_source=policy_source,
                output_dir=staged_bundle_dir,
                backend=backend,
                options=options,
            )
            try:
                with resources.as_file(OPENVINO_ENABLEMENT_DIR) as ov_dir:
                    run_job(
                        EXPORT_ENV,
                        EXPORT_WORKER,
                        "export",
                        kwargs={"argv": export_args, "openvino_enablement_dir": str(ov_dir)},
                        device="cpu",
                        accelerator="cpu",
                        interpreter=interpreter,
                    )
            except RuntimeError as exc:
                if is_peft:
                    msg = (
                        f"Failed to export PEFT/LoRA checkpoint with backend {backend!r}: {exc}. "
                        "Bundle export requires `base_model_name_or_path` in adapter_config.json to be "
                        "accessible and its config feature shapes to match the fine-tuned dataset/processors; "
                        "otherwise export with backend='native' or merge adapter weights into model.safetensors first."
                    )
                    raise RuntimeError(msg) from exc
                raise

            env_record = isolate.environment_record(EXPORT_ENV, "cpu") if backend == "executorch_openvino" else None
            return package_lerobot_bundle(
                staged_bundle_dir,
                package_root,
                policy_name=validated_policy,
                export_backend=backend,
                environment=env_record,
                n_action_steps=options.n_action_steps,
            )

    @classmethod
    def policies(cls) -> list[str]:
        """List the LeRobot policy types this plugin supports without importing ``torch`` or ``lerobot``.

        When ``lerobot`` is installed in the host environment, inspects ``PreTrainedConfig.register_subclass``
        decorators in ``lerobot/policies/**/configuration_*.py`` via AST parsing. Otherwise falls back to
        the policy catalog locked in ``envs/train/uv.lock``.

        Returns:
            Sorted policy identifiers provided by this plugin.
        """
        return _discover_installed_policies() or list(_LOCKED_POLICIES)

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

        import_module("lerobot.policies")
        from lerobot.configs.policies import PreTrainedConfig  # ruff: ignore[import-outside-top-level]
        from lerobot.configs.train import TrainPipelineConfig  # ruff: ignore[import-outside-top-level]

        policy_config = PreTrainedConfig.get_choice_class(normalized)
        schema = dataclass_json_schema(TrainPipelineConfig)
        schema["properties"]["policy"] = dataclass_json_schema(policy_config)
        return schema


def _prepare_run_flags(
    settings: Mapping[str, Any],
    *,
    dataset: Path | None,
    output_dir: Path | None,
    device: str,
) -> tuple[list[str], str, str]:
    flattened: dict[str, object] = {}
    flatten_settings(settings, "", flattened)
    if any(
        value is not None and (name == "reward_model" or name.startswith("reward_model."))
        for name, value in flattened.items()
    ):
        raise ValueError(_REWARD_MODEL_UNSUPPORTED)

    for optional_key in ("policy.type", "policy.path", "config_path"):
        if flattened.get(optional_key, False) is None:
            del flattened[optional_key]

    if "policy.type" in flattened:
        require_supported_policy(flattened["policy.type"])
    if "policy.path" in flattened and "policy.type" in flattened:
        msg = "Cannot specify both `policy.path` and `policy.type` in LeRobot settings."
        raise ValueError(msg)

    is_resume = _is_truthy_resume(flattened.get("resume"))
    if "config_path" in flattened:
        flattened["config_path"] = _normalize_config_path(flattened["config_path"])
    elif is_resume and output_dir is not None:
        candidate = Path(output_dir).expanduser() / "checkpoints" / "last" / "pretrained_model" / "train_config.json"
        if candidate.is_file():
            flattened["config_path"] = str(candidate)

    if is_resume and "policy.path" in flattened and "config_path" in flattened:
        msg = "Cannot combine `resume=True` with `policy.path`; pass only `config_path` to resume."
        raise ValueError(msg)

    if not is_resume:
        # A resumed run keeps the Hub settings its checkpoint's train_config.json recorded.
        for name, value in _run_defaults(flattened.get("config_path")).items():
            flattened.setdefault(name, value)

    resolved_device, accelerator = _resolve_run_device(flattened, device=device)
    _apply_run_io_settings(flattened, dataset=dataset, output_dir=output_dir, is_resume=is_resume)
    flattened["policy.device"] = resolved_device
    return [f"--{name}={native_value(value)}" for name, value in flattened.items()], resolved_device, accelerator


def _run_defaults(config_path: object) -> dict[str, object]:
    """Return the ``_RUN_DEFAULTS`` that *config_path* leaves unset, since command-line flags override the file.

    A config that cannot be read here, such as one on the Hub, may set any of them, so none are returned.

    Returns:
        The default for each setting the run should pass as a flag.
    """
    if config_path is None:
        return dict(_RUN_DEFAULTS)
    config = load_native_config(Path(str(config_path)))
    if not isinstance(config, dict):
        return {}
    defaults: dict[str, object] = {}
    for name, value in _RUN_DEFAULTS.items():
        section, _, key = name.partition(".")
        settings = config.get(section)
        if not isinstance(settings, dict) or key not in settings:
            defaults[name] = value
    return defaults


def _resolve_run_device(flattened: Mapping[str, object], *, device: str) -> tuple[str, str]:
    cli_hints: dict[str, str] = {}
    if "policy.path" in flattened:
        cli_hints["--policy.path"] = str(Path(str(flattened["policy.path"])).expanduser())
    if "config_path" in flattened:
        cli_hints["--config_path"] = str(flattened["config_path"])
    configured_device = settings_device(flattened) or device_from_cli(cli_hints)
    requested_device = (
        configured_device if device.strip().lower() == "auto" and configured_device is not None else device
    )
    return resolve_worker_device(requested_device, allowed=TRAIN_ENV.accelerators)


def _apply_run_io_settings(
    flattened: dict[str, object],
    *,
    dataset: Path | None,
    output_dir: Path | None,
    is_resume: bool,
) -> None:
    if dataset is not None:
        flattened["dataset.repo_id"] = "local"
        flattened["dataset.root"] = str(dataset)
    elif not is_resume and not flattened.get("dataset.repo_id") and "config_path" not in flattened:
        msg = "LeRobotEngine.run() requires `dataset` or `settings['dataset']['repo_id']` (unless resuming)."
        raise ValueError(msg)
    if output_dir is not None:
        flattened["output_dir"] = str(output_dir)


def _is_truthy_resume(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return False


def _normalize_config_path(raw_path: object) -> str:
    if not isinstance(raw_path, (str, Path)):
        msg = f"LeRobot config_path must be a path or repo id, got {type(raw_path).__name__}."
        raise TypeError(msg)
    path = Path(raw_path).expanduser()
    if path.is_file():
        return str(path)
    if path.is_dir():
        for candidate in (
            path / "train_config.json",
            path / "pretrained_model" / "train_config.json",
            path / "checkpoints" / "last" / "pretrained_model" / "train_config.json",
        ):
            if candidate.is_file():
                return str(candidate)
    return str(raw_path)


def _is_hub_source(source: Run | str | Path) -> bool:
    return (
        isinstance(source, str)
        and not Path(source).expanduser().exists()
        and _HUB_REPO_RE.fullmatch(source) is not None
    )


def _resolve_export_source(
    source: Run | str | Path,
    *,
    revision: str | None = None,
    use_ema: bool | None = None,
) -> tuple[str, str]:
    """Resolve and validate an export source (Run, local path, or HF Hub repo_id).

    Hub sources are pinned to a concrete local snapshot via ``huggingface_hub.snapshot_download``
    so processor configs are validated on the exact files the export worker will load.

    Returns:
        ``(validated_local_directory, policy_type)``.
    """
    from .packaging import native_model_directory, policy_name_from_dir  # ruff: ignore[import-outside-top-level]

    if _is_hub_source(source):
        from huggingface_hub import snapshot_download  # ruff: ignore[import-outside-top-level]

        snapshot_dir = Path(snapshot_download(repo_id=source, revision=revision)).resolve(strict=True)
        # Hub snapshots link files into <repo_cache>/blobs/<hash>; allow links only inside that cache root.
        cache_root = snapshot_dir.parent.parent.parent if snapshot_dir.parent.name == "snapshots" else None
        validate_export_processor_configs(snapshot_dir, allowed_symlink_root=cache_root)
        adapter_config = snapshot_dir / "adapter_config.json"
        if adapter_config.exists() or adapter_config.is_symlink():
            validate_peft_adapter_config(snapshot_dir, allowed_symlink_root=cache_root)
        return str(snapshot_dir), policy_name_from_dir(snapshot_dir)

    native_dir = native_model_directory(source, use_ema=use_ema)
    validate_export_processor_configs(native_dir)
    adapter_config = native_dir / "adapter_config.json"
    if adapter_config.exists() or adapter_config.is_symlink():
        validate_peft_adapter_config(native_dir)
    return str(native_dir), policy_name_from_dir(native_dir)


def _training_dataset_root(model_dir: Path) -> Path | None:
    """Return the local dataset directory *model_dir*'s ``train_config.json`` records, if it exists here.

    A fine-tuned VLA's ``config.json`` keeps its pretrained input features (for example a third camera the
    robot does not have), while the dataset gives the observations the policy was actually trained on.
    """
    train_config = model_dir / "train_config.json"
    if train_config.is_symlink():
        logger.warning("Ignoring the training dataset %s records, because the file is a symbolic link.", train_config)
        return None
    if not train_config.is_file():
        return None
    try:
        dataset = json.loads(train_config.read_text(encoding="utf-8")).get("dataset")
    except (OSError, ValueError, AttributeError):
        return None
    root = dataset.get("root") if isinstance(dataset, dict) else None
    if not isinstance(root, str) or not root:
        return None
    try:
        path = Path(root).expanduser()
        # LeRobot looks on the Hub for a dataset whose metadata is missing locally.
        is_dataset = (path / "meta" / "info.json").is_file()
    except (OSError, RuntimeError, ValueError):  # For example an unknown `~user` or a name that is too long.
        is_dataset = False
    if not is_dataset:
        logger.warning(
            "train_config.json records dataset root %s, which is not a LeRobot dataset on this machine; the export "
            "uses the input features in config.json. Pass the dataset (export option `dataset`) if the policy reads "
            "fewer cameras than its pretrained config lists.",
            root,
        )
        return None
    return path


def _build_export_cli_args(
    *,
    policy_source: str,
    output_dir: Path,
    backend: str,
    options: LeRobotExportOptions,
) -> list[str]:
    args = [
        f"--policy.path={policy_source}",
        f"--backend.type={backend}",
        f"--output_dir={output_dir}",
        f"--seed={options.seed}",
    ]
    if options.task:
        args.append(f"--task={options.task}")
    if options.dataset:
        dataset_path = Path(options.dataset).expanduser()
        if dataset_path.exists():
            args.extend(["--dataset.repo_id=local", f"--dataset.root={dataset_path.resolve()}"])
        else:
            args.append(f"--dataset.repo_id={options.dataset}")
    if options.dtype is not None:
        args.append(f"--policy.dtype={options.dtype}")
    if options.quantize is not None:
        args.append(f"--quantize={options.quantize}")
    if options.tolerance is not None:
        args.append(f"--tolerance={options.tolerance}")
    if options.max_task_tokens is not None:
        args.append(f"--max_task_tokens={options.max_task_tokens}")
    if backend == "openvino" and options.device:
        args.append(f"--backend.ov_device={options.device}")
    return args


def _discover_installed_policies() -> list[str]:
    """Discover registered LeRobot policy types via static AST inspection without importing ``lerobot``.

    Returns:
        Sorted policy identifiers found in the installed ``lerobot`` package, or ``[]`` when unavailable.
    """
    try:
        spec = importlib_util.find_spec("lerobot")
    except (ImportError, ValueError):
        return []
    if spec is None or not spec.submodule_search_locations:
        return []

    found: set[str] = set()
    for location in spec.submodule_search_locations:
        policies_dir = Path(location) / "policies"
        if policies_dir.is_symlink() or not policies_dir.is_dir():
            continue
        found.update(_scan_policy_dir(str(policies_dir.resolve())))
    return sorted(found)


@lru_cache(maxsize=4)
def _scan_policy_dir(resolved_policies_dir: str) -> tuple[str, ...]:
    root = Path(resolved_policies_dir)
    discovered: set[str] = set()
    for config_path in root.rglob("configuration_*.py"):
        if config_path.is_symlink():
            continue
        with suppress(OSError, SyntaxError, UnicodeDecodeError):
            resolved = config_path.resolve(strict=True)
            if not resolved.is_relative_to(root):
                continue
            tree = ast.parse(resolved.read_text(encoding="utf-8"), filename=str(resolved))
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    discovered.update(_registered_policy_names(node))
    return tuple(sorted(discovered))


def _registered_policy_names(node: ast.ClassDef) -> list[str]:
    names: list[str] = []
    for decorator in node.decorator_list:
        if not isinstance(decorator, ast.Call) or not isinstance(decorator.func, ast.Attribute):
            continue
        if decorator.func.attr != "register_subclass":
            continue
        target = decorator.func.value
        is_pretrained_config = (isinstance(target, ast.Name) and target.id == "PreTrainedConfig") or (
            isinstance(target, ast.Attribute) and target.attr == "PreTrainedConfig"
        )
        if not is_pretrained_config:
            continue
        raw_arg: ast.expr | None = decorator.args[0] if decorator.args else None
        if raw_arg is None:
            raw_arg = next((kw.value for kw in decorator.keywords if kw.arg == "name"), None)
        if isinstance(raw_arg, ast.Constant) and isinstance(raw_arg.value, str) and is_valid_policy_name(raw_arg.value):
            names.append(raw_arg.value.strip())
    return names


__all__ = ["LeRobotEngine", "LeRobotExportOptions", "settings_to_flags"]
