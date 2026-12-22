# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""One training run, described by a spec and executed by one function.

:class:`TrainingJobSpec` is the complete configuration of a training run —
 policy, epoch budget, batch size, precision, device — and nothing else. It holds
no paths, no job identity, and no transport details, so the same spec can be
built in-process or sent over HTTP to a remote trainer and mean the same thing
in both places.

:func:`run_training_job` executes a spec: it builds the datamodule and policy,
runs Lightning, saves the final checkpoint into ``output_dir``, and exports the
policy to every backend it supports. Where the data comes from, where the
result goes, how progress is reported, and how cancellation is signalled are all
arguments — the runner owns none of that policy.

Example:
    >>> spec = TrainingJobSpec(policy="act", max_epochs=5, batch_size=8)
    >>> run_training_job(  # doctest: +SKIP
    ...     spec,
    ...     dataset_root="/data/snapshot",
    ...     output_dir="/models/abc",
    ...     cache_dir="/cache/abc",
    ...     report=lambda progress, message, extra: None,
    ...     should_stop=lambda: False,
    ... )
"""

from __future__ import annotations

import contextlib
import gc
import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from training.budget import TrainingBudget

if TYPE_CHECKING:
    from lightning.pytorch import LightningModule
    from lightning.pytorch import Trainer as LightningTrainer
    from physicalai.data import LeRobotDataModule
    from physicalai.policies.base import Policy
    from physicalai.train.callbacks import ReportFn, StopFn

logger = logging.getLogger(__name__)

CHECKPOINT_NAME = "model.ckpt"
"""Filename of the ordinary (flow-matching) checkpoint."""

SNAPFLOW_CHECKPOINT_PREFIX = "snapflow-"
"""Prefix :class:`~physicalai.train.callbacks.SnapFlowPhaseCallback` applies to
``ModelCheckpoint`` filenames once distillation starts, so phase-2 checkpoints
land beside phase-1's instead of overwriting them."""

SNAPFLOW_CHECKPOINT_NAME = f"{SNAPFLOW_CHECKPOINT_PREFIX}{CHECKPOINT_NAME}"
"""Filename of the distilled checkpoint, written only once a SnapFlow run
reaches its phase boundary. Preferred over :data:`CHECKPOINT_NAME` by export,
resume, and download whenever it exists; see :func:`resolve_checkpoint`."""

_DEFAULT_STEP_VAL_CHECK_INTERVAL = 1000
"""Fallback validation cadence when the training epoch length is unknown."""

SNAPFLOW_POLICIES = frozenset({"pi05", "smolvla"})
"""Policies that implement ``enable_snapflow()`` and can be distilled.

SnapFlow is a flow-matching technique; only the flow-matching policies mix in
:class:`~physicalai.policies.mixins.SnapFlowPolicyMixin`.
"""

EXPORTS_DIRNAME = "exports"
"""Subdirectory of ``output_dir`` holding one directory per export backend."""

_DATASET_REPO_ID = "snapshot"
"""Placeholder repo id: datasets are always loaded from a local root here."""

PRETRAINED_BASE_CHECKPOINTS: dict[str, str] = {
    "molmoact2": "allenai/MolmoAct2",
    "pi05": "lerobot/pi05_base",
    "rldx1": "RLWRLD/RLDX-1-PT",
    "smolvla": "lerobot/smolvla_base",
    "xr0": "XiaomiRobotics/Xiaomi-Robotics-0-Pretrain",
}
"""Hub checkpoints used to initialize policies that only fine-tune from pretrained weights."""

PEFT_POLICIES = frozenset({"pi05", "molmoact2"})
"""Policies whose ``Config`` mixes in ``physicalai.policies.mixins.peft.PeftConfigMixin`` and
support LoRA/DoRA fine-tuning."""

AUTO_SCALE_BATCH_UNSUPPORTED_POLICIES = frozenset({"patch_policy"})
"""Policies whose training preparation cannot be run with ``BatchSizeFinder``."""


class RunOptions(BaseModel):
    """Runtime-only controls which are not part of the training payload."""

    resume_from: Path | str | None = None
    hf_token: SecretStr | None = None
    wandb_api_key: SecretStr | None = None


class TrainingJobSpec(BaseModel):
    """Everything needed to train one policy, and nothing else.

    Deliberately free of paths, identifiers, and transport concerns: this is
    the shared contract between an in-process runner and a remote trainer, so
    it must describe *what* to train rather than *where*. Runner-local
    concerns (dataset location, output location, resume checkpoint) are
    arguments to :func:`run_training_job`.

    Example:
        >>> spec = TrainingJobSpec(policy="act", max_epochs=5)
        >>> spec.precision
        'bf16-mixed'
    """

    model_config = ConfigDict(extra="forbid")

    policy: str = Field(description="Policy name, e.g. 'act', 'pi05', 'molmoact2', or 'smolvla'.")
    policy_source: Literal["physicalai", "lerobot"] = Field(
        default="physicalai",
        description="Which implementation of the policy to train.",
    )
    max_epochs: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Total training epoch budget. When SnapFlow distillation is enabled this already "
            "includes the distillation phase (see snapflow_start_epoch)."
        ),
    )
    max_steps: int | None = Field(default=None, ge=1, description="Total optimizer updates, including distillation.")
    batch_size: int = Field(default=8, ge=1, description="Training batch size.")
    num_workers: int | Literal["auto"] = Field(default="auto", description="Dataloader worker count.")
    val_split: float = Field(default=0.1, ge=0.0, lt=1.0, description="Fraction of episodes held out for validation.")
    precision: str = Field(default="bf16-mixed", description="Lightning precision, e.g. '32-true' or 'bf16-mixed'.")
    compile_model: bool = Field(default=False, description="Whether to torch.compile the policy forward pass.")
    augment_images: bool = Field(
        default=False,
        description="Whether to augment training images with the default pipeline.",
    )
    auto_scale_batch_size: bool = Field(default=False, description="Whether to search for the largest fitting batch.")
    image_key_reorder_map: dict[str, int] = Field(
        default_factory=dict,
        description="Dataset image key -> camera slot index, for policies with a fixed camera order.",
    )
    num_cameras: int = Field(
        default=0,
        ge=0,
        description="Camera slots the policy reads; unfilled slots become masked empty images. 0 keeps the batch's.",
    )
    export_backends: list[str] | None = Field(
        default=None,
        description="Export formats to produce. None exports every backend the policy supports.",
    )
    snapflow_start_epoch: int | None = Field(
        default=None,
        ge=1,
        description=("Epoch at which to switch from flow matching to SnapFlow self-distillation."),
    )
    snapflow_start_step: int | None = Field(default=None, ge=1, description="Optimizer-step distillation boundary.")
    device_type: str | None = Field(
        default=None,
        description="Accelerator to train on ('xpu', 'cuda', 'cpu', ...). None auto-detects.",
    )
    device_index: int | list[int] | None = Field(
        default=None,
        description=(
            "Zero-based accelerator index, or a list of indices for multi-device training. "
            "None lets Lightning pick one."
        ),
    )
    lora_enabled: bool = Field(
        default=False,
        description=(
            "Fine-tune with LoRA/DoRA instead of full fine-tuning: freezes the base model and "
            f"trains small low-rank adapters. Only available for {sorted(PEFT_POLICIES)}."
        ),
    )
    lora_rank: int = Field(default=32, ge=1, le=256, description="LoRA rank. Ignored unless lora_enabled.")
    lora_alpha: int | None = Field(
        default=None,
        ge=1,
        description="LoRA scaling numerator (scaling = lora_alpha / lora_rank). None defaults to lora_rank.",
    )
    lora_dropout: float = Field(default=0.05, ge=0.0, lt=1.0, description="Dropout applied to LoRA adapter inputs.")
    lora_use_dora: bool = Field(
        default=False,
        description="Use DoRA (Weight-Decomposed LoRA) instead of plain LoRA. Ignored unless lora_enabled.",
    )
    run_options: RunOptions = Field(default_factory=RunOptions)

    def remote_excluded_fields(self) -> set[str]:
        """Keep epoch jobs compatible with trainers that do not know about step budgets."""
        excluded = {"run_options"}
        for field in ("max_steps", "snapflow_start_step", "snapflow_start_epoch"):
            if getattr(self, field) is None:
                excluded.add(field)
        return excluded

    @model_validator(mode="after")
    def resolve_limit(self) -> TrainingJobSpec:
        """Preserve epoch precedence and default only when neither limit is supplied."""
        budget = TrainingBudget.from_limits(self.max_epochs, self.max_steps)
        self.max_epochs = budget.teacher_count if budget.unit == "epochs" else None
        self.max_steps = budget.teacher_count if budget.unit == "steps" else None
        return self

    @model_validator(mode="after")
    def validate_device_index(self) -> TrainingJobSpec:
        """Require concrete, unique device indices supported by the selected accelerator."""
        if isinstance(self.device_index, list):
            if self.device_type not in {None, "cuda", "xpu"}:
                raise ValueError("device_index lists are only supported for CUDA and XPU")
            if not self.device_index:
                raise ValueError("device_index list cannot be empty")
            if any(index < 0 for index in self.device_index):
                raise ValueError("device_index values must be non-negative")
            if len(set(self.device_index)) != len(self.device_index):
                raise ValueError("device_index values must be unique")
        elif self.device_index is not None and self.device_index < 0:
            raise ValueError("device_index must be non-negative")
        return self

    @model_validator(mode="after")
    def validate_lora(self) -> TrainingJobSpec:
        """Reject a LoRA request the run cannot honour, and DoRA requested without LoRA."""
        if self.lora_use_dora and not self.lora_enabled:
            msg = "lora_use_dora requires lora_enabled; DoRA is a variant of LoRA, not a standalone mode."
            raise ValueError(msg)
        if not self.lora_enabled:
            return self
        if self.policy_source != "physicalai":
            msg = (
                f"LoRA/DoRA fine-tuning requires policy_source='physicalai', got {self.policy_source!r}: "
                "lerobot-wrapped policies do not accept lora_* constructor arguments."
            )
            raise ValueError(msg)
        if self.policy.lower() not in PEFT_POLICIES:
            msg = (
                f"LoRA/DoRA fine-tuning is not available for policy {self.policy!r}; "
                f"supported policies are {sorted(PEFT_POLICIES)}."
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def validate_snapflow(self) -> TrainingJobSpec:
        """Reject a SnapFlow boundary the run cannot honour.

        Checked here rather than at the trainer so a bad combination fails at
        submission.

        Returns:
            The validated spec.

        Raises:
            ValueError: If the policy cannot be distilled, or the boundary
                leaves no epochs for the distillation phase.
        """
        if self.snapflow_start_epoch is None and self.snapflow_start_step is None:
            return self

        if self.snapflow_start_epoch is not None and self.snapflow_start_step is not None:
            raise ValueError("Specify only one SnapFlow boundary: snapflow_start_epoch or snapflow_start_step.")
        if self.policy.lower() not in SNAPFLOW_POLICIES:
            msg = (
                f"SnapFlow distillation is not supported for policy {self.policy!r}; "
                f"supported policies are {sorted(SNAPFLOW_POLICIES)}."
            )
            raise ValueError(msg)
        if self.snapflow_start_step is not None:
            if self.max_steps is None or self.snapflow_start_step >= self.max_steps:
                raise ValueError("snapflow_start_step must be below max_steps in a step-budgeted run.")
        elif (
            self.snapflow_start_epoch is None or self.max_epochs is None or self.snapflow_start_epoch >= self.max_epochs
        ):
            msg = (
                f"snapflow_start_epoch ({self.snapflow_start_epoch}) must be below max_epochs "
                f"({self.max_epochs}) so at least one epoch is spent distilling."
            )
            raise ValueError(msg)
        return self


def build_policy(spec: TrainingJobSpec, *, resume_from: Path | str | None = None) -> Policy:
    """Construct the policy a spec describes.

    Args:
        spec: The training configuration.
        resume_from: Checkpoint to continue training from. When None the policy
            is initialized fresh (from its pretrained base weights where the
            policy requires them, see :data:`PRETRAINED_BASE_CHECKPOINTS`).

    Returns:
        The policy, compiled when ``spec.compile_model`` is set.
    """
    if resume_from is not None:
        if spec.image_key_reorder_map or spec.num_cameras > 0:
            logger.warning("Ignoring camera layout: a resumed policy keeps the layout stored in its checkpoint")
        return _load_policy_from_checkpoint(spec, Path(resume_from))

    from physicalai.policies import get_policy

    kwargs: dict[str, Any] = {"compile_model": spec.compile_model}
    if spec.policy_source == "physicalai":
        pretrained = PRETRAINED_BASE_CHECKPOINTS.get(spec.policy.lower())
        if pretrained is not None:
            kwargs["pretrained_name_or_path"] = pretrained
    kwargs.update(_camera_layout_kwargs(spec))
    if spec.lora_enabled:
        kwargs.update(
            lora_enabled=True,
            lora_rank=spec.lora_rank,
            lora_alpha=spec.lora_alpha,
            lora_dropout=spec.lora_dropout,
            lora_use_dora=spec.lora_use_dora,
        )
    return get_policy(spec.policy, source=spec.policy_source, **kwargs)


_CAMERA_LAYOUT_PARAMS = ("image_key_reorder_map", "num_cameras")


def _camera_layout_kwargs(spec: TrainingJobSpec) -> dict[str, Any]:
    """Camera-slot arguments for a policy that reads its cameras in a fixed order.

    Only some policies take these (SmolVLA does; ACT has no notion of a camera
    slot), so they are passed only where the constructor accepts them — a spec
    carrying a mapping for a policy that ignores camera order trains without it
    rather than failing on an unexpected keyword.

    Returns:
        The camera kwargs to construct the policy with, empty when the spec asks
        for no particular layout or the policy has no such parameters.
    """
    if not spec.image_key_reorder_map and spec.num_cameras <= 0:
        return {}

    if spec.policy_source != "physicalai":
        logger.warning("Ignoring camera layout: %s policies are not configured through it", spec.policy_source)
        return {}

    import inspect

    from physicalai.policies import get_physicalai_policy_class

    parameters = inspect.signature(get_physicalai_policy_class(spec.policy).__init__).parameters
    if any(name not in parameters for name in _CAMERA_LAYOUT_PARAMS):
        logger.warning("Ignoring camera layout: policy '%s' does not read its cameras in a fixed order", spec.policy)
        return {}

    return {"image_key_reorder_map": spec.image_key_reorder_map, "num_cameras": spec.num_cameras}


@contextlib.contextmanager
def _scoped_env(name: str, token: SecretStr | None):
    """Scope an environment variable to one training run, restoring its prior value."""
    if token is None:
        yield
        return
    previous = os.environ.get(name)
    os.environ[name] = token.get_secret_value()
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


def _hf_token_env(token: SecretStr | None):
    """Scope ``HF_TOKEN`` to one training run, restoring whatever was there before.

    ``os.environ`` is process-global; parallel trainer jobs run in separate
    processes (see `trainer.queue_worker`) so their tokens cannot leak across
    jobs. Restore an operator's existing value after each run. A no-op when
    ``token`` is ``None``.
    """
    return _scoped_env("HF_TOKEN", token)


_ALLOWED_WANDB_RUN_HOSTS = frozenset({"wandb.ai", "forge.coreweave.com"})


def is_valid_wandb_run_url(url: object) -> bool:
    """Return True if ``url`` is an HTTPS link to a trusted W&B web host."""
    if not isinstance(url, str):
        return False
    parsed = urlsplit(url)
    host = parsed.hostname
    if parsed.scheme != "https" or not host or parsed.username or parsed.password:
        return False
    host = host.lower().rstrip(".")
    return host in _ALLOWED_WANDB_RUN_HOSTS or host.endswith(".wandb.ai")


def sanitize_extra_info_wandb_url(extra_info: dict[str, Any] | None) -> dict[str, Any] | None:
    """Strip ``wandb_run_url`` from ``extra_info`` if it is not a trusted HTTPS W&B URL."""
    if extra_info is None or "wandb_run_url" not in extra_info:
        return extra_info
    if is_valid_wandb_run_url(extra_info["wandb_run_url"]):
        return extra_info
    return {key: value for key, value in extra_info.items() if key != "wandb_run_url"}


def _wandb_api_key_env(api_key: SecretStr | None):
    """Scope ``WANDB_API_KEY`` to one training run, restoring whatever was there before."""
    return _scoped_env("WANDB_API_KEY", api_key)


def _build_loggers(spec: TrainingJobSpec, cache_dir: Path, wandb_dir: Path) -> list[Any]:
    """Build the Lightning loggers for a run: always CSVLogger, plus WandbLogger when configured."""
    from lightning.pytorch.loggers import CSVLogger

    loggers: list[Any] = [CSVLogger(cache_dir.parent, name=cache_dir.stem)]
    if not os.environ.get("WANDB_API_KEY"):
        return loggers

    from lightning.pytorch.loggers import WandbLogger

    try:
        import wandb

        # Keep W&B to metrics only: avoid capturing the Studio process's console,
        # git/code state, or host metadata, and store local W&B files outside cache_dir.
        wandb_settings = wandb.Settings(
            console="off",
            disable_code=True,
            disable_git=True,
            save_code=False,
            x_disable_meta=True,
            x_disable_machine_info=True,
            x_disable_stats=True,
        )
        wandb_logger = WandbLogger(
            project=os.environ.get("WANDB_PROJECT") or "physical-ai-studio",
            name=spec.policy,
            save_dir=wandb_dir,
            log_model=False,
            settings=wandb_settings,
        )
    except ModuleNotFoundError:
        logger.warning("WANDB_API_KEY is set, but wandb is not installed; skipping Weights & Biases logging")
        return loggers
    loggers.append(wandb_logger)
    return loggers


def _finish_wandb(loggers: list[Any], *, exit_code: int) -> None:
    """Close an active W&B run so the next job starts clean and logs flush before exit."""
    if len(loggers) <= 1:
        return
    try:
        import wandb

        if wandb.run is not None:
            wandb.finish(exit_code=exit_code)
    except Exception:
        logger.warning("Failed to finalize Weights & Biases run; continuing anyway", exc_info=True)


def _fit_and_finish_wandb(
    trainer: LightningTrainer, policy: Policy, datamodule: LeRobotDataModule, loggers: list[Any]
) -> None:
    from physicalai.train.callbacks import TrainingInterruptedError

    exit_code = 1
    try:
        with contextlib.suppress(TrainingInterruptedError):
            trainer.fit(model=policy, datamodule=datamodule)
        exit_code = 0
    finally:
        _finish_wandb(loggers, exit_code=exit_code)


def run_training_job(
    spec: TrainingJobSpec,
    *,
    dataset_root: Path | str,
    output_dir: Path | str,
    cache_dir: Path | str,
    report: ReportFn,
    should_stop: StopFn,
    should_keep_checkpoints: StopFn = lambda: False,
) -> None:
    """Train one policy end to end: fit, checkpoint, and export.

    On success ``output_dir`` holds a checkpoint (:data:`CHECKPOINT_NAME`),
    the Lightning CSV logs, and an :data:`EXPORTS_DIRNAME` directory per
    successful export backend. That checkpoint is normally the best epoch,
    written by the ``ModelCheckpoint`` callback during ``fit``; this function
    only saves a checkpoint of its own as a fallback when the callback did
    not produce one (e.g. the monitored metric never logged), so it never
    overwrites a best checkpoint with the final-epoch weights (see
    :func:`_ensure_checkpoint_exists`).

    When a SnapFlow epoch or step boundary is set the run has two phases: standard
    flow matching, then SnapFlow self-distillation. Both phases keep their own
    checkpoint and export reloads whichever one :func:`resolve_checkpoint`
    picks, so the exported artifact (and therefore inference) always matches
    the checkpoint a distilled model ships.

    Cancellation is cooperative. ``should_stop`` is polled throughout training
    via :class:`~physicalai.train.callbacks.ProgressReportingCallback`; when it
    returns True this function stops after the fit loop unwinds and returns
    without publishing artifacts. ``should_keep_checkpoints`` also stops fit,
    but still publishes the checkpoint, metrics, and exports. Discard takes
    precedence if both probes return True.

    Before export, the trainer, datamodule, and their references back into the
    policy are dropped and accelerator memory is released (see
    :func:`_detach_trainer` and :func:`_release_memory`): the trainer's
    optimizer state and dataloaders would otherwise stay resident throughout
    export, and export conversion (OpenVINO in particular) can need several GB
    on top of that.

    Args:
        spec: What to train.
        dataset_root: Local root of the LeRobot dataset to train on.
        output_dir: Destination for the trained model. Replaced if it exists.
        cache_dir: Scratch directory for checkpoints and logs during training;
            moved to ``output_dir`` on success.
        report: Telemetry sink, called with ``(progress, message, extra_info)``.
        should_stop: Cooperative cancellation probe (discard output).
        should_keep_checkpoints: Cooperative early stop probe (publish output).
    """
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint
    from physicalai.data import LeRobotDataModule
    from physicalai.train.callbacks import ProgressReportingCallback
    from physicalai.train.trainer import Trainer
    from physicalai.transforms import DefaultImageAugmentations

    from training.device import resolve_accelerator, resolve_devices, resolve_strategy

    with _hf_token_env(spec.run_options.hf_token), _wandb_api_key_env(spec.run_options.wandb_api_key):
        accelerator = resolve_accelerator(spec.device_type)
        output_dir, cache_dir = Path(output_dir), Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)

        datamodule = LeRobotDataModule(
            repo_id=_DATASET_REPO_ID,
            root=str(dataset_root),
            train_batch_size=spec.batch_size,
            num_workers=spec.num_workers,
            val_split=spec.val_split,
            # Applied to the train split only; the datamodule leaves validation
            # images untouched so eval loss stays comparable across runs.
            image_transforms=DefaultImageAugmentations() if spec.augment_images else None,
        )
        policy = build_policy(spec, resume_from=spec.run_options.resume_from)

        checkpoint_callback = ModelCheckpoint(
            dirpath=cache_dir,
            filename=Path(CHECKPOINT_NAME).stem,
            save_top_k=1,
            monitor="val/loss",
            mode="min",
        )

        trainer: Trainer | None = None

        def stop_fit() -> bool:
            # A request during setup must not publish an untrained model.
            return should_stop() or (trainer is not None and trainer.global_step > 0 and should_keep_checkpoints())

        wandb_run_url: str | None = None

        def report_progress(progress: int, message: str | None, extra_info: dict) -> None:
            if wandb_run_url:
                extra_info = {**extra_info, "wandb_run_url": wandb_run_url}
            report(progress, message, extra_info)

        callbacks: list[Any] = [
            checkpoint_callback,
            ProgressReportingCallback(report=report_progress, should_stop=stop_fit),
        ]
        snapflow_callback = _build_snapflow_callback(spec)
        if snapflow_callback is not None:
            callbacks.append(snapflow_callback)
        cadence_callback = _build_validation_cadence_callback(spec)
        if cadence_callback is not None:
            callbacks.append(cadence_callback)

        # Lightning requires an integer interval for cross-epoch validation.
        # Start with the fallback until the fit loop knows the actual epoch length.
        validation: dict[str, Any] = (
            {
                "check_val_every_n_epoch": None,
                "val_check_interval": min(_DEFAULT_STEP_VAL_CHECK_INTERVAL, spec.max_steps),
            }
            if spec.max_steps is not None
            else {"check_val_every_n_epoch": 1}
        )

        with tempfile.TemporaryDirectory(prefix="physicalai-wandb-") as wandb_tmp:
            loggers = _build_loggers(spec, cache_dir, Path(wandb_tmp))
            if len(loggers) > 1:
                wandb_logger = loggers[1]

                class ReportWandbRun(Callback):
                    def on_fit_start(self, trainer: LightningTrainer, pl_module: LightningModule) -> None:  # noqa: ARG002
                        nonlocal wandb_run_url
                        if trainer.is_global_zero:
                            wandb_run_url = wandb_logger.experiment.url
                            if wandb_run_url:
                                report_progress(0, None, {})

                callbacks.append(ReportWandbRun())

            trainer = Trainer(
                logger=loggers[0] if len(loggers) == 1 else loggers,
                callbacks=callbacks,
                accelerator=accelerator,
                strategy=resolve_strategy(accelerator, spec.device_index),
                devices=resolve_devices(spec.device_index),
                max_epochs=spec.max_epochs if spec.max_epochs is not None else -1,
                max_steps=spec.max_steps if spec.max_steps is not None else -1,
                auto_scale_batch_size=spec.auto_scale_batch_size,
                precision=spec.precision,
                **validation,
            )

            report_progress(0, "Training model", {})
            _fit_and_finish_wandb(trainer, policy, datamodule, loggers)
        if should_stop():
            logger.info("Training canceled; skipping checkpoint and export")
            return

        _finalize_checkpoints(trainer, cache_dir, snapflow_callback=snapflow_callback)
        _publish(cache_dir, output_dir)

        _detach_trainer(policy, trainer)
        trainer = None
        del datamodule, policy
        _release_memory()
        export_policy = _export_policy(spec, output_dir)
        _export(export_policy, output_dir, report_progress, spec.export_backends)


def _build_snapflow_callback(spec: TrainingJobSpec) -> Any:
    """Build the SnapFlow phase-transition callback a spec asks for.

    Returns:
        A :class:`~physicalai.train.callbacks.SnapFlowPhaseCallback` when the
        spec sets a boundary, or ``None`` for an ordinary flow-matching run.
    """
    if spec.snapflow_start_epoch is None and spec.snapflow_start_step is None:
        return None

    from physicalai.train.callbacks import SnapFlowPhaseCallback

    return SnapFlowPhaseCallback(
        start_epoch=spec.snapflow_start_epoch,
        start_step=spec.snapflow_start_step,
        checkpoint_prefix=SNAPFLOW_CHECKPOINT_PREFIX,
    )


def _build_validation_cadence_callback(spec: TrainingJobSpec) -> Any:
    """Validate step-budgeted runs once per epoch and at the end of each phase."""
    max_steps = spec.max_steps
    if max_steps is None:
        return None

    from lightning.pytorch.callbacks import Callback

    boundary_steps = {max_steps}
    if spec.snapflow_start_step is not None:
        boundary_steps.add(spec.snapflow_start_step)

    class _StepValidationCadenceCallback(Callback):
        def __init__(self) -> None:
            self._epoch_interval = _DEFAULT_STEP_VAL_CHECK_INTERVAL

        def on_train_start(self, trainer: Any, pl_module: Any) -> None:
            del pl_module
            # Lightning has set up the final loader (including any batch-size
            # tuning and sampler). Studio uses one optimizer update per batch.
            batches = trainer.num_training_batches
            if isinstance(batches, int) and batches > 0:
                self._epoch_interval = batches
            trainer.val_check_batch = self._epoch_interval

        def on_train_batch_end(
            self,
            trainer: Any,
            pl_module: Any,
            outputs: Any,
            batch: Any,
            batch_idx: int,
        ) -> None:
            del pl_module, outputs, batch, batch_idx
            # Lightning checks for validation after this hook. Use that single
            # check to cover a phase boundary, before SnapFlow switches on the
            # next batch. Restore the epoch cadence even if validation is disabled.
            trainer.val_check_batch = 1 if trainer.global_step in boundary_steps else self._epoch_interval

    return _StepValidationCadenceCallback()


def _load_policy_from_checkpoint(spec: TrainingJobSpec, checkpoint: Path) -> Policy:
    """Restore a policy from a checkpoint, applying ``spec.compile_model``.

    Returns:
        The restored policy.
    """
    if spec.policy_source == "lerobot":
        from physicalai.policies.lerobot import LeRobotPolicy

        policy: Policy = LeRobotPolicy.load_from_checkpoint(checkpoint)
    else:
        from physicalai.policies import get_physicalai_policy_class

        policy_class = get_physicalai_policy_class(spec.policy)
        policy = policy_class.load_from_checkpoint(str(checkpoint))

    if spec.compile_model:
        import torch

        compile_mode = getattr(policy.config, "compile_mode", "default")
        if spec.policy.lower() == "pi05" and compile_mode == "max-autotune":
            compile_mode = "default"
        policy.forward = torch.compile(policy.forward, mode=compile_mode)  # type: ignore[method-assign]
    return policy


def _ensure_checkpoint_exists(trainer: Any, cache_dir: Path) -> None:
    """Save a final checkpoint only if the ``ModelCheckpoint`` callback did not already write one.

    The callback is the preferred source of :data:`CHECKPOINT_NAME`: it tracks
    the best monitored epoch, not just the last one. But it only saves when
    its monitored metric was actually logged (e.g. a run with no validation
    split never logs ``val/loss``), so this is a fallback for that case —
    saving the trainer's current (final-epoch) weights — rather than a second
    source of truth that could overwrite the callback's best checkpoint.
    """
    checkpoint = cache_dir / CHECKPOINT_NAME
    if not checkpoint.is_file():
        logger.warning("ModelCheckpoint callback did not write a checkpoint; saving final weights instead")
        trainer.save_checkpoint(checkpoint)


def _finalize_checkpoints(trainer: Any, cache_dir: Path, *, snapflow_callback: Any) -> None:
    """Make sure every checkpoint this run should ship actually exists on disk.

    :data:`CHECKPOINT_NAME` is always ensured (see
    :func:`_ensure_checkpoint_exists`). When the run reached the SnapFlow
    phase, :data:`SNAPFLOW_CHECKPOINT_NAME` is ensured too: normally
    ``SnapFlowPhaseCallback`` already wrote it, but a run with nothing for the
    monitored metric to log in phase 2 (e.g. no validation split) would
    otherwise ship no distilled checkpoint at all despite having trained one.

    Args:
        trainer: The Lightning trainer that just finished fitting.
        cache_dir: Directory holding this run's checkpoints.
        snapflow_callback: The ``SnapFlowPhaseCallback`` for this run, or
            ``None`` if the run was ordinary flow matching.
    """
    _ensure_checkpoint_exists(trainer, cache_dir)

    if snapflow_callback is None or not snapflow_callback.state_dict().get("activated"):
        return

    snapflow_checkpoint = cache_dir / SNAPFLOW_CHECKPOINT_NAME
    if not snapflow_checkpoint.is_file():
        logger.warning("SnapFlow phase saved no checkpoint; saving final distilled weights instead")
        trainer.save_checkpoint(snapflow_checkpoint)


def _publish(cache_dir: Path, output_dir: Path) -> None:
    """Move the finished training cache into its final location."""
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    shutil.move(str(cache_dir), str(output_dir))


def resolve_checkpoint(model_dir: Path | str) -> Path:
    """Return the checkpoint that represents a model, preferring the distilled one.

    Args:
        model_dir: A model's directory (``output_dir`` from a finished run).

    Returns:
        ``model_dir / SNAPFLOW_CHECKPOINT_NAME`` if it exists, else
        ``model_dir / CHECKPOINT_NAME`` unconditionally (its own existence is
        not checked; callers that need to know should check themselves).
    """
    model_dir = Path(model_dir)
    snapflow_checkpoint = model_dir / SNAPFLOW_CHECKPOINT_NAME
    if snapflow_checkpoint.is_file():
        return snapflow_checkpoint
    return model_dir / CHECKPOINT_NAME


def _export_policy(spec: TrainingJobSpec, output_dir: Path) -> Policy:
    """Return the selected checkpoint reloaded for export.

    Export must match ``resolve_checkpoint`` (and therefore resume/download),
    rather than the final-epoch weights left in memory.  This matters for every
    policy: an ordinary ``ModelCheckpoint`` selects the best validation epoch,
    while the live policy contains the final epoch.  For SnapFlow,
    ``resolve_checkpoint`` additionally selects the distilled checkpoint.

    Returns:
        The policy instance to hand to the export backends.
    """
    resolved = resolve_checkpoint(output_dir)
    logger.info("Reloading selected checkpoint %s for export", resolved.name)
    uncompiled = spec.model_copy(update={"compile_model": False})
    return _load_policy_from_checkpoint(uncompiled, resolved)


def _detach_trainer(policy: Policy, trainer: Any) -> None:
    """Break the trainer<->policy<->datamodule reference cycle before export.

    Lightning wires ``policy._trainer = trainer``, ``trainer.datamodule =
    datamodule``, and ``trainer.strategy._lightning_module = policy`` during
    ``fit``, and never undoes it. ``policy`` is the object that was just trained,
    so it holds that ``_trainer`` reference, which keeps the trainer, and
    everything it holds (optimizer state, dataloaders, the strategy), alive
    and reachable no matter how many local names ``run_training_job`` deletes.
    ``gc.collect()`` only reclaims *unreachable* cycles, so without this the
    memory release below is a no-op on the object it matters most for.

    Best-effort: a failure here must not abort the job.
    """
    try:
        policy._trainer = None
        if getattr(trainer, "strategy", None) is not None:
            trainer.strategy._lightning_module = None
        trainer.datamodule = None
    except Exception:
        logger.warning("Failed to detach trainer before export; continuing anyway", exc_info=True)


def _release_memory() -> None:
    """Return held host and device memory to the OS/allocator before the next stage.

    Export conversion (OpenVINO in particular) allocates several GB above the
    model's resident size, on top of whatever the just-finished trainer and
    dataloaders still hold. A garbage-collection pass plus clearing every
    available accelerator's cache prevents that peak from stacking on top of
    memory this process no longer needs. Best-effort: a failure here must not
    abort the job.
    """
    gc.collect()
    try:
        import torch

        if torch.xpu.is_available():
            torch.xpu.synchronize()
            torch.xpu.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        if torch.mps.is_available():
            torch.mps.empty_cache()
    except ImportError:
        pass
    except Exception as exc:
        logger.warning("Could not release device cache: %s", exc)


def _backend_name(backend: Any) -> str:
    """Return the wire name of an export backend, which may be an enum or a string."""
    return backend.value if hasattr(backend, "value") else str(backend)


def _export(policy: Policy, output_dir: Path, report: ReportFn, requested: list[str] | None = None) -> None:
    """Export the policy to the requested backends, or to every one it supports.

    A requested backend the policy cannot produce is skipped rather than
    treated as an error: the caller asks for formats it wants, and which of
    them a policy can trace is the policy's to say.
    """
    from physicalai.export import ExportablePolicyMixin

    if not isinstance(policy, ExportablePolicyMixin):
        logger.info("Skipping export: policy does not support export backends")
        return

    supported = policy.get_supported_export_backends()
    backends = supported if requested is None else [b for b in supported if _backend_name(b) in requested]

    if requested is not None:
        unsupported = sorted(set(requested) - {_backend_name(b) for b in supported})
        if unsupported:
            logger.warning("Skipping unsupported export backends: %s", ", ".join(unsupported))
    if not backends:
        logger.info("Skipping export: no requested backend is supported by this policy")
        return

    for backend in backends:
        name = _backend_name(backend)
        try:
            logger.info("Exporting model to %s format", name)
            report(99, f"Exporting to {name} format", {})
            policy.export(output_dir / EXPORTS_DIRNAME / name, backend=backend)
        except ImportError as exc:
            # An optional backend dependency is missing (e.g. executorch on xpu
            # builds). Skip it without a traceback so the run isn't mistaken
            # for a failure; the remaining backends still export.
            logger.warning("Skipping %s export: optional dependency missing (%s)", name, exc)
        except Exception:
            # Export is best-effort: one failing backend must not abort the job.
            logger.exception("Failed exporting model to %s format", name)
        finally:
            # Conversion peaks well above the model's resident size, so release
            # after every backend — not just before the first one.
            _release_memory()
