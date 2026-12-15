# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Optional intermediate checkpoints for Studio training."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from lightning.pytorch.callbacks import Callback

from training.manifest import CHECKPOINT_NAME, SNAPFLOW_CHECKPOINT_PREFIX, TrainingCheckpointEntry, checkpoint_path

if TYPE_CHECKING:
    from pathlib import Path

    from lightning.pytorch import LightningModule, Trainer
    from lightning.pytorch.utilities.types import STEP_OUTPUT

    from training.job import TrainingJobSpec


class MilestoneCheckpointCallback(Callback):
    """Save weights once per optimizer step, even when multiple triggers coincide."""

    def __init__(self, spec: TrainingJobSpec, cache_dir: Path) -> None:
        self._root = cache_dir
        self._snapflow_start = spec.snapflow_start_epoch
        self._percentages = spec.extra_checkpoints.percentages
        self._steps: dict[int, int | None] = dict.fromkeys(spec.extra_checkpoints.steps)
        self._epochs: dict[int, int | None] = dict.fromkeys(spec.extra_checkpoints.epochs)
        self.entries: list[TrainingCheckpointEntry] = []

    def on_train_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Resolve percentages after batch-size tuning has finished."""
        del pl_module
        if not self._percentages:
            return
        batches = trainer.estimated_stepping_batches
        if math.isfinite(batches) and batches >= 2:
            total, targets = int(batches), self._steps
        elif trainer.max_epochs is not None and trainer.max_epochs >= 2:
            total, targets = trainer.max_epochs, self._epochs
        else:
            return
        for pct in self._percentages:
            target = round(total * pct / 100)
            if 1 <= target < total and targets.get(target) is None:
                targets[target] = pct

    def on_train_batch_end(
        self, trainer: Trainer, pl_module: LightningModule, outputs: STEP_OUTPUT, batch: object, batch_idx: int
    ) -> None:
        """Handle optimizer-step targets."""
        del pl_module, outputs, batch, batch_idx
        if trainer.global_step in self._steps:
            self._save(trainer, self._steps[trainer.global_step], epoch_end=False)

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Handle one-based epoch targets."""
        del pl_module
        epoch = trainer.current_epoch + 1
        if epoch in self._epochs:
            self._save(trainer, self._epochs[epoch], epoch_end=True)

    def _save(self, trainer: Trainer, percentage: int | None, *, epoch_end: bool) -> None:
        step = trainer.global_step
        if self.entries and self.entries[-1].step == step:
            return
        epoch = trainer.current_epoch + 1
        if percentage is not None:
            stem = f"pct-{percentage}-epoch-{epoch}-step-{step}"
            label = f"{percentage}% (epoch {epoch}, step {step})"
        elif epoch_end:
            stem, label = f"epoch-{epoch}-step-{step}", f"Epoch {epoch} (step {step})"
        else:
            stem, label = f"step-{step}-epoch-{epoch}", f"Step {step} (epoch {epoch})"
        snapflow = self._snapflow_start is not None and trainer.current_epoch >= self._snapflow_start
        checkpoint_id = SNAPFLOW_CHECKPOINT_PREFIX + stem if snapflow else stem
        directory = self._root / checkpoint_path(checkpoint_id)
        directory.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(directory / CHECKPOINT_NAME, weights_only=True)
        self.entries.append(
            TrainingCheckpointEntry(
                id=checkpoint_id,
                label=label,
                epoch=epoch,
                step=step,
                percentage=percentage,
                snapflow=snapflow,
                created_at=datetime.now(UTC),
            )
        )
