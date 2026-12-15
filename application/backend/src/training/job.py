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
import math
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

from training.manifest import (
    CHECKPOINT_NAME,
    CHECKPOINTS_DIRNAME,
    FINAL_CHECKPOINT_ID,
    SNAPFLOW_CHECKPOINT_NAME,
    SNAPFLOW_CHECKPOINT_PREFIX,
    TEACHER_CHECKPOINT_ID,
    TrainingCheckpointEntry,
    TrainingManifest,
    format_final_checkpoint_label,
    resolve_checkpoint_dir,
    resolve_checkpoint_file,
    write_training_manifest,
)

if TYPE_CHECKING:
    from physicalai.policies.base import Policy
    from physicalai.train.callbacks import ReportFn, StopFn

logger = logging.getLogger(__name__)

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


_MAX_EXTRA_PERCENTAGES = 20
_MAX_EXTRA_MILESTONES = 50


class ExtraCheckpoints(BaseModel):
    """Optional intermediate checkpoints saved during training (weights only)."""

    model_config = ConfigDict(extra="forbid")

    percentages: list[int] = Field(
        default_factory=list,
        max_length=_MAX_EXTRA_PERCENTAGES,
        description="Progress percentages (1-99) of full training at which to save a checkpoint (e.g. [50, 75]).",
    )
    epochs: list[int] = Field(
        default_factory=list,
        max_length=_MAX_EXTRA_MILESTONES,
        description="1-based epoch numbers at which to save a checkpoint (e.g. [3, 6]).",
    )
    steps: list[int] = Field(
        default_factory=list,
        max_length=_MAX_EXTRA_MILESTONES,
        description="1-based optimizer step numbers at which to save a checkpoint (e.g. [500, 1000]).",
    )

    @field_validator("percentages")
    @classmethod
    def validate_percentages(cls, value: list[int]) -> list[int]:
        if any(pct < 1 or pct > 99 for pct in value):
            msg = "Checkpoint percentages must be between 1 and 99."
            raise ValueError(msg)
        return sorted(set(value))

    @field_validator("epochs", "steps")
    @classmethod
    def validate_positive(cls, value: list[int]) -> list[int]:
        if any(item < 1 for item in value):
            msg = "Checkpoint epochs and steps must be positive integers (>= 1)."
            raise ValueError(msg)
        return sorted(set(value))

    @property
    def is_empty(self) -> bool:
        """Whether no extra checkpoints were requested."""
        return not (self.percentages or self.epochs or self.steps)


class RunOptions(BaseModel):
    """Runtime-only controls which are not part of the training payload."""

    resume_from: Path | str | None = None
    hf_token: SecretStr | None = None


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
    max_epochs: int = Field(
        default=5,
        ge=1,
        description=(
            "Total training epoch budget. When SnapFlow distillation is enabled this already "
            "includes the distillation phase (see snapflow_start_epoch)."
        ),
    )
    batch_size: int = Field(default=8, ge=1, description="Training batch size.")
    num_workers: int | Literal["auto"] = Field(default="auto", description="Dataloader worker count.")
    val_split: float = Field(default=0.1, ge=0.0, lt=1.0, description="Fraction of episodes held out for validation.")
    precision: str = Field(default="bf16-mixed", description="Lightning precision, e.g. '32-true' or 'bf16-mixed'.")
    compile_model: bool = Field(default=False, description="Whether to torch.compile the policy forward pass.")
    augment_images: bool = Field(
        default=False,
        description="Whether to augment training images with the default pipeline.",
    )
    extra_checkpoints: ExtraCheckpoints = Field(
        default_factory=ExtraCheckpoints,
        description="Optional intermediate weight-only checkpoints saved during training.",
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
    device_type: str | None = Field(
        default=None,
        description="Accelerator to train on ('xpu', 'cuda', 'cpu', ...). None auto-detects.",
    )
    device_index: int | None = Field(
        default=None,
        ge=0,
        description="Zero-based index of the accelerator to train on. None lets Lightning pick one.",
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
        if self.snapflow_start_epoch is None:
            return self
        if self.policy.lower() not in SNAPFLOW_POLICIES:
            msg = (
                f"SnapFlow distillation is not supported for policy {self.policy!r}; "
                f"supported policies are {sorted(SNAPFLOW_POLICIES)}."
            )
            raise ValueError(msg)
        if self.snapflow_start_epoch >= self.max_epochs:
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
def _hf_token_env(token: SecretStr | None):
    """Scope ``HF_TOKEN`` to one training run, restoring whatever was there before.

    ``os.environ`` is process-global; parallel trainer jobs run in separate
    processes (see `trainer.queue_worker`) so their tokens cannot leak across
    jobs. Restore an operator's existing value after each run. A no-op when
    ``token`` is ``None``.
    """
    if token is None:
        yield
        return
    previous = os.environ.get("HF_TOKEN")
    os.environ["HF_TOKEN"] = token.get_secret_value()
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("HF_TOKEN", None)
        else:
            os.environ["HF_TOKEN"] = previous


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
    successful export backend. That checkpoint is the last completed epoch,
    written by the ``ModelCheckpoint`` callback during ``fit``; this function
    only saves a checkpoint of its own as a fallback when the callback did
    not produce one (e.g. early stop before the first epoch finishes, see
    :func:`_ensure_checkpoint_exists`).

    When ``spec.snapflow_start_epoch`` is set the run has two phases: standard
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
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    from physicalai.data import LeRobotDataModule
    from physicalai.train.callbacks import ProgressReportingCallback
    from physicalai.train.trainer import Trainer
    from physicalai.transforms import DefaultImageAugmentations

    from training.device import resolve_accelerator, resolve_devices, resolve_strategy

    with _hf_token_env(spec.run_options.hf_token):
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

        # Overwrite model.ckpt at each epoch end so the latest completed epoch
        # is kept; save_top_k=-1 ensures phase 2 (snapflow-model.ckpt) does not
        # delete phase 1's model.ckpt when SnapFlowPhaseCallback rewrites filename.
        checkpoint_callback = ModelCheckpoint(
            dirpath=cache_dir,
            filename=Path(CHECKPOINT_NAME).stem,
            save_top_k=-1,
            monitor=None,
            enable_version_counter=False,
        )

        trainer: Trainer | None = None

        def stop_fit() -> bool:
            # A request during setup must not publish an untrained model.
            return should_stop() or (trainer is not None and trainer.global_step > 0 and should_keep_checkpoints())

        callbacks: list[Any] = [checkpoint_callback, ProgressReportingCallback(report=report, should_stop=stop_fit)]
        milestone_callback = _build_milestone_callback(spec, cache_dir)
        if milestone_callback is not None:
            callbacks.append(milestone_callback)
        snapflow_callback = _build_snapflow_callback(spec)
        if snapflow_callback is not None:
            callbacks.append(snapflow_callback)

        trainer = Trainer(
            logger=CSVLogger(cache_dir.parent, name=cache_dir.stem),
            callbacks=callbacks,
            accelerator=accelerator,
            strategy=resolve_strategy(accelerator, spec.device_index),
            devices=resolve_devices(spec.device_index),
            max_epochs=spec.max_epochs,
            auto_scale_batch_size=spec.auto_scale_batch_size,
            precision=spec.precision,
            check_val_every_n_epoch=1,
        )

        report(0, "Training model", {})
        trainer.fit(model=policy, datamodule=datamodule)
        if should_stop():
            logger.info("Training canceled; skipping checkpoint and export")
            return

        _finalize_checkpoints(
            trainer,
            cache_dir,
            snapflow_callback=snapflow_callback,
            milestone_callback=milestone_callback,
        )
        _publish(cache_dir, output_dir)

        _detach_trainer(policy, trainer)
        trainer = None
        del datamodule, policy
        _release_memory()
        export_policy = _export_policy(spec, output_dir)
        _export(export_policy, resolve_checkpoint_dir(output_dir), report, spec.export_backends)


def _resolve_percentage_targets(
    percentages: list[int],
    estimated_batches: Any,
    max_epochs: Any,
) -> tuple[dict[int, int], dict[int, int]]:
    """Map progress percentages to target steps (preferred) or epochs."""
    pct_steps: dict[int, int] = {}
    pct_epochs: dict[int, int] = {}
    if isinstance(estimated_batches, (int, float)) and math.isfinite(estimated_batches) and estimated_batches >= 2:
        total_steps = int(estimated_batches)
        for pct in percentages:
            target_step = round(total_steps * pct / 100)
            if 1 <= target_step < total_steps and target_step not in pct_steps:
                pct_steps[target_step] = pct
        return pct_steps, pct_epochs
    if isinstance(max_epochs, int) and max_epochs >= 2:
        for pct in percentages:
            target_epoch = round(max_epochs * pct / 100)
            if 1 <= target_epoch < max_epochs and target_epoch not in pct_epochs:
                pct_epochs[target_epoch] = pct
    return pct_steps, pct_epochs


def _build_milestone_callback(spec: TrainingJobSpec, cache_dir: Path) -> Any:
    """Build the milestone checkpoint callback when extra checkpoints are requested.

    Returns:
        A Lightning ``Callback`` saving weight-only milestone checkpoints into
        ``cache_dir / CHECKPOINTS_DIRNAME``, or ``None`` when none are requested.
    """
    if spec.extra_checkpoints.is_empty:
        return None

    from lightning.pytorch.callbacks import Callback

    checkpoints_dir = cache_dir / CHECKPOINTS_DIRNAME
    requested = spec.extra_checkpoints
    snapflow_start_epoch = spec.snapflow_start_epoch

    class _MilestoneCheckpointCallback(Callback):
        def __init__(self) -> None:
            self._pct_steps: dict[int, int] = {}
            self._pct_epochs: dict[int, int] = {}
            self._target_steps: set[int] = set(requested.steps)
            self._target_epochs: set[int] = set(requested.epochs)
            self._saved_steps: set[int] = set()
            self.entries: list[TrainingCheckpointEntry] = []

        def on_train_start(self, trainer: Any, pl_module: Any) -> None:
            del pl_module
            if not requested.percentages:
                return
            self._pct_steps, self._pct_epochs = _resolve_percentage_targets(
                requested.percentages,
                trainer.estimated_stepping_batches,
                trainer.max_epochs,
            )

        def _save(
            self,
            trainer: Any,
            stem: str,
            *,
            label: str,
            epoch: int,
            step: int,
            percentage: int | None = None,
        ) -> None:
            if step in self._saved_steps:
                return
            is_snapflow = snapflow_start_epoch is not None and trainer.current_epoch >= snapflow_start_epoch
            prefix = SNAPFLOW_CHECKPOINT_PREFIX if is_snapflow else ""
            checkpoint_id = f"{prefix}{stem}"
            target_dir = checkpoints_dir / checkpoint_id
            target_dir.mkdir(parents=True, exist_ok=True)
            trainer.save_checkpoint(target_dir / CHECKPOINT_NAME, weights_only=True)
            self._saved_steps.add(step)
            self.entries.append(
                TrainingCheckpointEntry(
                    id=checkpoint_id,
                    label=label,
                    kind="milestone",
                    epoch=epoch,
                    step=step,
                    percentage=percentage,
                    snapflow=is_snapflow,
                    created_at=datetime.now(UTC),
                )
            )

        def on_train_batch_end(
            self,
            trainer: Any,
            pl_module: Any,
            outputs: Any,
            batch: Any,
            batch_idx: int,
        ) -> None:
            del pl_module, outputs, batch, batch_idx
            step = int(trainer.global_step)
            epoch = int(trainer.current_epoch) + 1
            if step in self._pct_steps:
                pct = self._pct_steps[step]
                self._save(
                    trainer,
                    f"pct-{pct}-epoch-{epoch}-step-{step}",
                    label=f"{pct}% (epoch {epoch}, step {step})",
                    epoch=epoch,
                    step=step,
                    percentage=pct,
                )
            elif step in self._target_steps:
                self._save(
                    trainer,
                    f"step-{step}-epoch-{epoch}",
                    label=f"Step {step} (epoch {epoch})",
                    epoch=epoch,
                    step=step,
                )

        def on_train_epoch_end(self, trainer: Any, pl_module: Any) -> None:
            del pl_module
            epoch = int(trainer.current_epoch) + 1
            step = int(trainer.global_step)
            if epoch in self._pct_epochs:
                pct = self._pct_epochs[epoch]
                self._save(
                    trainer,
                    f"pct-{pct}-epoch-{epoch}-step-{step}",
                    label=f"{pct}% (epoch {epoch}, step {step})",
                    epoch=epoch,
                    step=step,
                    percentage=pct,
                )
            elif epoch in self._target_epochs:
                self._save(
                    trainer,
                    f"epoch-{epoch}-step-{step}",
                    label=f"Epoch {epoch} (step {step})",
                    epoch=epoch,
                    step=step,
                )

    return _MilestoneCheckpointCallback()


def _build_snapflow_callback(spec: TrainingJobSpec) -> Any:
    """Build the SnapFlow phase-transition callback a spec asks for.

    Returns:
        A :class:`~physicalai.train.callbacks.SnapFlowPhaseCallback` when the
        spec sets a boundary, or ``None`` for an ordinary flow-matching run.
    """
    if spec.snapflow_start_epoch is None:
        return None

    from physicalai.train.callbacks import SnapFlowPhaseCallback

    logger.info("SnapFlow distillation starts at epoch %d of %d", spec.snapflow_start_epoch, spec.max_epochs)
    return SnapFlowPhaseCallback(
        start_epoch=spec.snapflow_start_epoch,
        checkpoint_prefix=SNAPFLOW_CHECKPOINT_PREFIX,
        restore_best_teacher=False,
    )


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

    The callback writes :data:`CHECKPOINT_NAME` at each epoch end, keeping the
    last completed epoch. This fallback covers runs where no epoch finished
    before stopping (e.g. cooperative early stop during epoch 0).
    """
    checkpoint = cache_dir / CHECKPOINT_NAME
    if not checkpoint.is_file():
        logger.warning("ModelCheckpoint callback did not write a checkpoint; saving final weights instead")
        trainer.save_checkpoint(checkpoint)


def _move_checkpoint_to_tree(source: Path, cache_dir: Path, checkpoint_id: str) -> Path:
    """Move a root-level Lightning checkpoint into ``checkpoints/<id>/model.ckpt``."""
    target_dir = cache_dir / CHECKPOINTS_DIRNAME / checkpoint_id
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / CHECKPOINT_NAME
    shutil.move(str(source), str(target))
    return target


def _finalize_checkpoints(
    trainer: Any,
    cache_dir: Path,
    *,
    snapflow_callback: Any,
    milestone_callback: Any = None,
) -> None:
    """Organize all run checkpoints under ``checkpoints/<id>/model.ckpt`` and write ``training-manifest.json``.

    :data:`CHECKPOINT_NAME` is always ensured (see
    :func:`_ensure_checkpoint_exists`). When the run reached the SnapFlow
    phase, :data:`SNAPFLOW_CHECKPOINT_NAME` is ensured too in case phase 2
    stopped before finishing an epoch; phase 1 is then stored under
    ``checkpoints/teacher/`` and phase 2 under ``checkpoints/final/``.
    """
    _ensure_checkpoint_exists(trainer, cache_dir)

    snapflow_activated = snapflow_callback is not None and bool(snapflow_callback.state_dict().get("activated"))
    snapflow_checkpoint = cache_dir / SNAPFLOW_CHECKPOINT_NAME
    if snapflow_activated and not snapflow_checkpoint.is_file():
        logger.warning("SnapFlow phase saved no checkpoint; saving final distilled weights instead")
        trainer.save_checkpoint(snapflow_checkpoint)

    raw_epoch = getattr(trainer, "current_epoch", None)
    raw_step = getattr(trainer, "global_step", None)
    final_epoch = (
        raw_epoch if isinstance(raw_epoch, int) and not isinstance(raw_epoch, bool) and raw_epoch > 0 else None
    )
    final_step = raw_step if isinstance(raw_step, int) and not isinstance(raw_step, bool) and raw_step > 0 else None
    now = datetime.now(UTC)

    entries: list[TrainingCheckpointEntry] = list(getattr(milestone_callback, "entries", ()))
    if snapflow_checkpoint.is_file():
        _move_checkpoint_to_tree(cache_dir / CHECKPOINT_NAME, cache_dir, TEACHER_CHECKPOINT_ID)
        entries.append(
            TrainingCheckpointEntry(
                id=TEACHER_CHECKPOINT_ID,
                label="Teacher",
                kind="teacher",
                snapflow=False,
                created_at=now,
            )
        )
        _move_checkpoint_to_tree(snapflow_checkpoint, cache_dir, FINAL_CHECKPOINT_ID)
        entries.append(
            TrainingCheckpointEntry(
                id=FINAL_CHECKPOINT_ID,
                label=format_final_checkpoint_label(final_epoch, final_step, snapflow=True),
                kind="final",
                epoch=final_epoch,
                step=final_step,
                snapflow=True,
                created_at=now,
            )
        )
    else:
        _move_checkpoint_to_tree(cache_dir / CHECKPOINT_NAME, cache_dir, FINAL_CHECKPOINT_ID)
        entries.append(
            TrainingCheckpointEntry(
                id=FINAL_CHECKPOINT_ID,
                label=format_final_checkpoint_label(final_epoch, final_step, snapflow=False),
                kind="final",
                epoch=final_epoch,
                step=final_step,
                snapflow=False,
                created_at=now,
            )
        )

    write_training_manifest(
        cache_dir,
        TrainingManifest(default_checkpoint_id=FINAL_CHECKPOINT_ID, checkpoints=entries),
    )


def _publish(cache_dir: Path, output_dir: Path) -> None:
    """Move the finished training cache into its final location."""
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    shutil.move(str(cache_dir), str(output_dir))


def resolve_checkpoint(model_dir: Path | str, checkpoint_id: str | None = None) -> Path:
    """Return the checkpoint file for ``model_dir`` (or ``checkpoint_id`` when given).

    Supports both the checkpoint-oriented layout (``training-manifest.json`` +
    ``checkpoints/<id>/model.ckpt``) and the legacy root layout
    (``snapflow-model.ckpt`` / ``model.ckpt``).
    """
    return resolve_checkpoint_file(model_dir, checkpoint_id)


def _export_policy(spec: TrainingJobSpec, output_dir: Path) -> Policy:
    """Return the selected checkpoint reloaded for export.

    Export reloads from ``resolve_checkpoint`` (and therefore matches
    resume/download) after the trainer and datamodule have been detached and
    freed. For SnapFlow, ``resolve_checkpoint`` selects the distilled
    checkpoint.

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
