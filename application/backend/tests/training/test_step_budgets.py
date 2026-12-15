"""Exercise partial epochs and SnapFlow boundaries with real Lightning on CPU."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import lightning
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from training.job import CHECKPOINT_NAME, SNAPFLOW_CHECKPOINT_NAME, TrainingJobSpec, run_training_job


class TinyPolicy(lightning.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.distilling = False
        self.teacher_batches = 0
        self.distill_batches = 0
        self.validation_events: list[tuple[int, bool]] = []

    def training_step(self, batch, batch_idx):
        if self.distilling:
            self.distill_batches += 1
        else:
            self.teacher_batches += 1
        return self.weight.square()

    def validation_step(self, batch, batch_idx):
        if not self.trainer.sanity_checking and batch_idx == 0:
            self.validation_events.append((self.global_step, self.distilling))
        self.log("val/loss", self.weight.square())

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)

    def on_train_end(self):
        self.optimizer_steps = self.global_step

    def enable_snapflow(self, **kwargs):
        self.distilling = True


class TinyDataModule(lightning.LightningDataModule):
    def __init__(self, validation: bool, train_batches: int = 20) -> None:
        super().__init__()
        self.validation = validation
        self.train_batches = train_batches

    def train_dataloader(self):
        return DataLoader(TensorDataset(torch.ones(self.train_batches)), batch_size=1)

    def val_dataloader(self):
        return DataLoader(TensorDataset(torch.ones(2)), batch_size=1) if self.validation else []


@pytest.mark.parametrize(("distill", "validation"), [(False, True), (True, True), (True, False)])
def test_step_limited_run_saves_partial_epoch_checkpoints(tmp_path: Path, distill: bool, validation: bool) -> None:
    policy = TinyPolicy()
    report = MagicMock()
    spec = TrainingJobSpec(
        policy="pi05" if distill else "act",
        max_steps=5,
        snapflow_start_step=3 if distill else None,
        device_type="cpu",
        precision="32-true",
    )
    with (
        patch("physicalai.data.LeRobotDataModule", return_value=TinyDataModule(validation)),
        patch("training.job.build_policy", return_value=policy),
        patch("physicalai.train.callbacks.PolicyDatasetInteraction._interact_policy_dataset"),
        patch("training.job._export_policy", return_value=policy),
    ):
        run_training_job(
            spec,
            dataset_root=tmp_path / "dataset",
            output_dir=tmp_path / "model",
            cache_dir=tmp_path / "cache",
            report=report,
            should_stop=lambda: False,
        )
    assert (policy.teacher_batches, policy.distill_batches) == ((3, 2) if distill else (5, 0))
    assert policy.optimizer_steps == 5
    assert bool(policy.validation_events) == validation
    assert (tmp_path / "model" / CHECKPOINT_NAME).is_file()
    assert (tmp_path / "model" / SNAPFLOW_CHECKPOINT_NAME).is_file() == distill
    assert any(call.args[0] == 100 for call in report.call_args_list)


@pytest.mark.parametrize(
    ("start_step", "max_steps", "expected"),
    [
        (None, 14, [(6, False), (12, False), (14, False)]),
        (2, 12, [(2, False), (6, True), (12, True)]),
        (6, 12, [(6, False), (12, True)]),
        (7, 14, [(6, False), (7, False), (12, True), (14, True)]),
        (7, 8, [(6, False), (7, False), (8, True)]),
    ],
)
def test_step_validation_covers_epoch_and_phase_boundaries(
    tmp_path: Path, start_step: int | None, max_steps: int, expected: list[tuple[int, bool]]
) -> None:
    policy = TinyPolicy()
    spec = TrainingJobSpec(
        policy="act" if start_step is None else "pi05",
        max_steps=max_steps,
        snapflow_start_step=start_step,
        device_type="cpu",
        precision="32-true",
    )
    with (
        patch("training.job._DEFAULT_STEP_VAL_CHECK_INTERVAL", 4),
        patch("physicalai.data.LeRobotDataModule", return_value=TinyDataModule(validation=True, train_batches=6)),
        patch("training.job.build_policy", return_value=policy),
        patch("physicalai.train.callbacks.PolicyDatasetInteraction._interact_policy_dataset"),
        patch("training.job._export_policy", return_value=policy),
    ):
        run_training_job(
            spec,
            dataset_root=tmp_path / "dataset",
            output_dir=tmp_path / "model",
            cache_dir=tmp_path / "cache",
            report=MagicMock(),
            should_stop=lambda: False,
        )

    assert policy.validation_events == expected

    # Loss decreases on each step in this fixture, so the boundary validation
    # should let the final weights of each phase win the checkpoint comparison.
    model_dir = tmp_path / "model"
    checkpoint = torch.load(model_dir / CHECKPOINT_NAME, weights_only=True)
    assert checkpoint["global_step"] == (start_step or max_steps)
    if start_step is not None:
        distilled = torch.load(model_dir / SNAPFLOW_CHECKPOINT_NAME, weights_only=True)
        assert distilled["global_step"] == max_steps
