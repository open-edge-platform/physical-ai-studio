# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the shared training job spec and runner.

``run_training_job`` is the single training path used both in-process by the
studio and by the standalone trainer service, so what is asserted here is the
contract both depend on: how a spec becomes a policy and a ``Trainer``, where
artifacts land, and what a canceled run leaves behind. Lightning's own fit loop
is mocked out; it is not under test.
"""

from __future__ import annotations

import gc
import inspect
import os
import weakref
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from physicalai.export import ExportablePolicyMixin, ExportBackend
from pydantic import SecretStr, ValidationError

from api.policies import _available_policy_classes
from training import RunOptions, TrainingJobSpec
from training.job import (
    EXPORTS_DIRNAME,
    PEFT_POLICIES,
    PRETRAINED_BASE_CHECKPOINTS,
    ExtraCheckpoints,
    _build_milestone_callback,
    _load_policy_from_checkpoint,
    build_policy,
    resolve_checkpoint,
    run_training_job,
)
from training.manifest import (
    CHECKPOINT_NAME,
    CHECKPOINTS_DIRNAME,
    SNAPFLOW_CHECKPOINT_NAME,
    SNAPFLOW_CHECKPOINT_PREFIX,
    TRAINING_MANIFEST_NAME,
    load_training_manifest,
    resolve_resume_checkpoint,
)

JOB = "training.job"
FINAL_CHECKPOINT_ID = "step-80"
TEACHER_CHECKPOINT_ID = "step-50"


class TestTrainingJobSpec:
    """The spec is a wire format as well as a local config, so both matter."""

    def test_only_the_policy_is_required(self) -> None:
        spec = TrainingJobSpec(policy="act")

        assert (spec.policy_source, spec.max_epochs, spec.batch_size) == ("physicalai", 5, 8)
        assert (spec.num_workers, spec.val_split, spec.precision) == ("auto", 0.1, "bf16-mixed")
        assert (spec.compile_model, spec.auto_scale_batch_size) == (False, False)
        assert spec.augment_images is False
        assert (spec.device_type, spec.device_index) == (None, None)

    def test_unknown_field_is_rejected(self) -> None:
        """A stray field over the wire is a version mismatch, not a value to drop."""
        with pytest.raises(ValidationError):
            TrainingJobSpec(policy="act", learning_rate=0.1)

    @pytest.mark.parametrize(
        "invalid",
        [
            {"max_epochs": 0},
            {"batch_size": 0},
            {"val_split": 1.0},
            {"val_split": -0.1},
            {"device_index": -1},
            {"policy_source": "elsewhere"},
        ],
    )
    def test_out_of_range_values_are_rejected(self, invalid: dict) -> None:
        with pytest.raises(ValidationError):
            TrainingJobSpec(policy="act", **invalid)

    def test_spec_round_trips_through_json(self) -> None:
        """Remote submission sends the spec as JSON; it must survive the trip."""
        spec = TrainingJobSpec(policy="pi05", max_epochs=5, num_workers=4, device_type="xpu", device_index=1)

        assert TrainingJobSpec.model_validate_json(spec.model_dump_json()) == spec

    def test_lora_disabled_by_default(self) -> None:
        spec = TrainingJobSpec(policy="act")

        assert spec.lora_enabled is False
        assert (spec.lora_rank, spec.lora_alpha, spec.lora_dropout, spec.lora_use_dora) == (32, None, 0.05, False)

    @pytest.mark.parametrize("policy_name", sorted(PEFT_POLICIES))
    def test_lora_is_accepted_for_peft_capable_policies(self, policy_name: str) -> None:
        spec = TrainingJobSpec(policy=policy_name, lora_enabled=True, lora_rank=16, lora_use_dora=True)

        assert (spec.lora_enabled, spec.lora_rank, spec.lora_use_dora) == (True, 16, True)

    def test_lora_is_rejected_for_a_policy_without_peft_support(self) -> None:
        with pytest.raises(ValidationError):
            TrainingJobSpec(policy="act", lora_enabled=True)

    def test_lora_is_rejected_for_a_lerobot_sourced_policy(self) -> None:
        with pytest.raises(ValidationError):
            TrainingJobSpec(policy="pi05", policy_source="lerobot", lora_enabled=True)

    def test_flow_matching_is_the_default(self) -> None:
        assert TrainingJobSpec(policy="pi05").snapflow_start_epoch is None

    @pytest.mark.parametrize("policy", ["pi05", "smolvla"])
    def test_flow_matching_policies_accept_a_distillation_boundary(self, policy: str) -> None:
        spec = TrainingJobSpec(policy=policy, max_epochs=8, snapflow_start_epoch=5)

        assert spec.snapflow_start_epoch == 5

    @pytest.mark.parametrize("policy", ["act"])
    def test_policies_without_a_flow_matching_sampler_cannot_be_distilled(self, policy: str) -> None:
        """Only the SnapFlowPolicyMixin policies implement enable_snapflow()."""
        with pytest.raises(ValidationError, match="not supported for policy"):
            TrainingJobSpec(policy=policy, max_epochs=8, snapflow_start_epoch=5)

    @pytest.mark.parametrize("start_epoch", [5, 6])
    def test_boundary_must_leave_an_epoch_to_distill(self, start_epoch: int) -> None:
        """A boundary at or past the budget would train a teacher and distil nothing."""
        with pytest.raises(ValidationError, match="must be below max_epochs"):
            TrainingJobSpec(policy="pi05", max_epochs=5, snapflow_start_epoch=start_epoch)

    def test_boundary_must_leave_an_epoch_to_train_the_teacher(self) -> None:
        """Distilling from step zero distils an untrained policy."""
        with pytest.raises(ValidationError):
            TrainingJobSpec(policy="pi05", max_epochs=5, snapflow_start_epoch=0)


class TestBuildPolicy:
    def test_studio_trainable_policy_constructors_accept_wizard_arguments(self) -> None:
        """Bind Studio's actual kwargs to opt-in constructors without downloading weights."""
        available = _available_policy_classes()
        assert available
        for name, (cls, _) in available.items():
            specs = [
                TrainingJobSpec(policy=name),
                TrainingJobSpec(policy=name, image_key_reorder_map={"camera": 0}, num_cameras=1),
            ]
            if name in PEFT_POLICIES:
                specs.append(TrainingJobSpec(policy=name, lora_enabled=True))
            for spec in specs:
                with patch("physicalai.policies.get_policy") as get_policy:
                    build_policy(spec)

                assert get_policy.call_args.args == (name,)
                kwargs = {key: value for key, value in get_policy.call_args.kwargs.items() if key != "source"}
                try:
                    inspect.signature(cls).bind(**kwargs)
                except TypeError as exc:
                    pytest.fail(f"{name} cannot be constructed by Studio: {exc}")

    def test_fresh_policy_is_built_from_the_spec(self) -> None:
        with patch("physicalai.policies.get_policy") as get_policy:
            policy = build_policy(TrainingJobSpec(policy="act", compile_model=True))

        assert policy is get_policy.return_value
        get_policy.assert_called_once_with("act", source="physicalai", compile_model=True)

    @pytest.mark.parametrize("policy_name", sorted(PRETRAINED_BASE_CHECKPOINTS))
    def test_finetune_only_policies_start_from_pretrained_weights(self, policy_name: str) -> None:
        """These policies have no from-scratch initialization worth training."""
        with patch("physicalai.policies.get_policy") as get_policy:
            build_policy(TrainingJobSpec(policy=policy_name))

        assert get_policy.call_args.kwargs["pretrained_name_or_path"] == PRETRAINED_BASE_CHECKPOINTS[policy_name]

    def test_camera_layout_is_passed_to_a_policy_that_reads_a_fixed_order(self) -> None:
        """SmolVLA takes the dataset's cameras in the slots the mapping names."""
        spec = TrainingJobSpec(
            policy="smolvla",
            image_key_reorder_map={"observation.images.top": 0, "observation.images.wrist": 1},
            num_cameras=3,
        )

        with patch("physicalai.policies.get_policy") as get_policy:
            build_policy(spec)

        assert get_policy.call_args.kwargs["image_key_reorder_map"] == spec.image_key_reorder_map
        assert get_policy.call_args.kwargs["num_cameras"] == 3

    def test_camera_layout_is_dropped_for_a_policy_without_camera_slots(self) -> None:
        """ACT's constructor has no such parameters; passing them would be a TypeError."""
        spec = TrainingJobSpec(policy="act", image_key_reorder_map={"observation.images.top": 0}, num_cameras=2)

        with patch("physicalai.policies.get_policy") as get_policy:
            build_policy(spec)

        assert "image_key_reorder_map" not in get_policy.call_args.kwargs
        assert "num_cameras" not in get_policy.call_args.kwargs

    def test_no_camera_layout_is_passed_when_none_is_asked_for(self) -> None:
        with patch("physicalai.policies.get_policy") as get_policy:
            build_policy(TrainingJobSpec(policy="smolvla"))

        assert "image_key_reorder_map" not in get_policy.call_args.kwargs

    def test_lerobot_policies_are_left_to_lerobots_own_defaults(self) -> None:
        with patch("physicalai.policies.get_policy") as get_policy:
            build_policy(TrainingJobSpec(policy="smolvla", policy_source="lerobot"))

        assert "pretrained_name_or_path" not in get_policy.call_args.kwargs

    def test_lora_disabled_run_gets_no_lora_kwargs(self) -> None:
        with patch("physicalai.policies.get_policy") as get_policy:
            build_policy(TrainingJobSpec(policy="pi05"))

        for key in ("lora_enabled", "lora_rank", "lora_alpha", "lora_dropout", "lora_use_dora"):
            assert key not in get_policy.call_args.kwargs

    def test_lora_enabled_run_passes_lora_kwargs(self) -> None:
        """Learning-rate scaling for LoRA/DoRA is the library's job (PeftConfigMixin.lora_lr_scale),
        not the backend's; the backend only forwards the hyperparameters it owns."""
        with patch("physicalai.policies.get_policy") as get_policy:
            build_policy(
                TrainingJobSpec(
                    policy="pi05", lora_enabled=True, lora_rank=16, lora_alpha=32, lora_dropout=0.1, lora_use_dora=True
                )
            )

        kwargs = get_policy.call_args.kwargs
        assert (kwargs["lora_enabled"], kwargs["lora_rank"], kwargs["lora_alpha"]) == (True, 16, 32)
        assert (kwargs["lora_dropout"], kwargs["lora_use_dora"]) == (0.1, True)
        assert "optimizer_lr" not in kwargs

    def test_resume_loads_the_checkpoint_instead_of_a_new_policy(self, tmp_path: Path) -> None:
        checkpoint = tmp_path / CHECKPOINT_NAME
        policy_class = MagicMock()

        with patch("physicalai.policies.get_physicalai_policy_class", return_value=policy_class):
            policy = build_policy(TrainingJobSpec(policy="act"), resume_from=checkpoint)

        assert policy is policy_class.load_from_checkpoint.return_value
        policy_class.load_from_checkpoint.assert_called_once_with(str(checkpoint))

    def test_lerobot_policies_are_resumed_through_the_wrapper(self, tmp_path: Path) -> None:
        checkpoint = tmp_path / CHECKPOINT_NAME

        with patch("physicalai.policies.lerobot.LeRobotPolicy") as wrapper:
            policy = build_policy(TrainingJobSpec(policy="act", policy_source="lerobot"), resume_from=checkpoint)

        assert policy is wrapper.load_from_checkpoint.return_value
        wrapper.load_from_checkpoint.assert_called_once_with(checkpoint)


class _ExportablePolicy(ExportablePolicyMixin):
    """A policy that records the export calls the runner makes."""

    def __init__(self, backends: list[ExportBackend], *, failing: set[ExportBackend] | None = None) -> None:
        self._backends = backends
        self._failing = failing or set()
        self.exported: list[tuple[str, ExportBackend]] = []

    def get_supported_export_backends(self) -> list[ExportBackend]:  # type: ignore[override]
        return self._backends

    def export(self, output_path, backend, input_sample=None, **export_kwargs) -> None:  # type: ignore[override]
        if backend in self._failing:
            msg = f"{backend} unavailable"
            raise RuntimeError(msg)
        self.exported.append((str(output_path), backend))


def _wire_mocked_fit(trainer: Any, checkpoint: Path, *, model: Any, datamodule: Any) -> None:
    """Simulate the trainer references Lightning leaves attached after fit."""
    model._trainer = trainer
    trainer.datamodule = datamodule
    trainer.strategy._lightning_module = model
    checkpoint.write_text("x")


def _assert_resources_released_before_reload(
    trainer_ref: weakref.ReferenceType[Any],
    policy_ref: list[weakref.ReferenceType[_ExportablePolicy] | None],
    release_memory: MagicMock,
    exported_policy: _ExportablePolicy,
    *_args: Any,
    **_kwargs: Any,
) -> _ExportablePolicy:
    """Ensure checkpoint construction starts after training resources are released."""
    trainer = trainer_ref()
    assert trainer is not None
    assert policy_ref[0] is not None and policy_ref[0]() is None
    assert trainer.datamodule is None
    assert trainer.strategy._lightning_module is None
    release_memory.assert_called_once_with()
    return exported_policy


def _run(
    spec: TrainingJobSpec,
    tmp_path: Path,
    *,
    policy: object | None = None,
    should_stop: bool = False,
    report: MagicMock | None = None,
    write_checkpoint: bool = True,
    reach_snapflow_phase: bool = False,
    write_distilled_checkpoint: bool = True,
    checkpoint_loader: MagicMock | None = None,
) -> MagicMock:
    """Run a job with the datamodule and Lightning trainer mocked out.

    ``Trainer`` is mocked, so its real ``ModelCheckpoint`` callback never runs
    and never writes a checkpoint on its own; ``write_checkpoint`` simulates
    that side effect of a successful ``fit`` so callers don't have to.
    ``trainer.save_checkpoint`` is wired to write the file too, so tests that
    exercise the fallback (``write_checkpoint=False``) still end up with a
    real checkpoint on disk once the runner calls it.

    ``reach_snapflow_phase`` simulates the other side effect a real fit would
    have on a distillation run: ``SnapFlowPhaseCallback`` flips itself to
    activated at the boundary and the prefixed phase-2 checkpoint appears
    beside phase 1's. ``write_distilled_checkpoint`` suppresses the latter, for
    the case where distillation ran but the monitored metric never logged.

    Returns:
        The patched ``Trainer`` class, so tests can assert how it was configured.
    """
    cache_dir = tmp_path / "cache" / "job"

    def fake_fit(*_args: object, **_kwargs: object) -> None:
        if write_checkpoint:
            (cache_dir / CHECKPOINT_NAME).write_text("flow-matching")
        if not reach_snapflow_phase:
            return
        for callback in trainer_class.call_args.kwargs["callbacks"]:
            if type(callback).__name__ == "SnapFlowPhaseCallback":
                callback._activated = True
                callback._activated_at_step = 50
        if write_distilled_checkpoint:
            (cache_dir / SNAPFLOW_CHECKPOINT_NAME).write_text("distilled")

    def fake_save_checkpoint(path: str | Path, *_args: object, **_kwargs: object) -> None:
        Path(path).write_text("checkpoint")

    loader_patch = (
        nullcontext(checkpoint_loader)
        if checkpoint_loader is not None
        else patch(
            f"{JOB}._load_policy_from_checkpoint",
            return_value=policy if policy is not None else MagicMock(),
        )
    )

    with (
        patch("physicalai.data.LeRobotDataModule"),
        patch(f"{JOB}.build_policy", return_value=policy if policy is not None else MagicMock()),
        loader_patch,
        patch("physicalai.train.trainer.Trainer") as trainer_class,
    ):
        trainer_class.return_value.global_step = 80
        trainer_class.return_value.fit.side_effect = fake_fit
        trainer_class.return_value.save_checkpoint.side_effect = fake_save_checkpoint
        run_training_job(
            spec,
            dataset_root=tmp_path / "snapshot",
            output_dir=tmp_path / "model",
            cache_dir=cache_dir,
            report=report or MagicMock(),
            should_stop=lambda: should_stop,
        )
    return trainer_class


class TestRunTrainingJob:
    def test_stop_and_keep_publishes_checkpoint_and_metrics(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "cache" / "job"
        output_dir = tmp_path / "model"
        csv = "step,train/loss\n0,1.5\n"

        with (
            patch("physicalai.data.LeRobotDataModule"),
            patch(f"{JOB}.build_policy"),
            patch(f"{JOB}._export_policy"),
            patch(f"{JOB}._export") as export,
            patch("physicalai.train.trainer.Trainer") as trainer_class,
        ):
            trainer = trainer_class.return_value
            trainer.max_steps = 10
            trainer.should_stop = False

            def fit(**_kwargs: object) -> None:
                callback = trainer_class.call_args.kwargs["callbacks"][1]
                trainer.global_step = 0
                callback.on_fit_start(trainer, None)
                assert not trainer.should_stop
                trainer.global_step = 1
                callback.on_train_batch_end(trainer, None, None, None, 0)
                assert trainer.should_stop
                metrics = cache_dir / "version_0" / "metrics.csv"
                metrics.parent.mkdir()
                metrics.write_text(csv)

            trainer.fit.side_effect = fit
            trainer.save_checkpoint.side_effect = lambda path: Path(path).write_text("weights")
            run_training_job(
                TrainingJobSpec(policy="act"),
                dataset_root=tmp_path / "dataset",
                output_dir=output_dir,
                cache_dir=cache_dir,
                report=MagicMock(),
                should_stop=lambda: False,
                should_keep_checkpoints=lambda: True,
            )

        assert (output_dir / CHECKPOINTS_DIRNAME / "step-1" / CHECKPOINT_NAME).read_text() == "weights"
        assert (output_dir / TRAINING_MANIFEST_NAME).is_file()
        assert (output_dir / "version_0" / "metrics.csv").read_text() == csv
        export.assert_called_once()

    def test_hf_token_is_set_during_the_run_and_cleared_after(self, tmp_path: Path, monkeypatch) -> None:
        """The token is scoped to this run: visible while training, gone once it returns."""
        monkeypatch.delenv("HF_TOKEN", raising=False)
        spec = TrainingJobSpec(policy="act", run_options=RunOptions(hf_token=SecretStr("hf-secret")))
        seen_during_fit = {}

        def fake_fit(*_args: object, **_kwargs: object) -> None:
            seen_during_fit["HF_TOKEN"] = os.environ.get("HF_TOKEN")
            (tmp_path / "cache" / "job" / CHECKPOINT_NAME).write_text("checkpoint")

        with (
            patch("physicalai.data.LeRobotDataModule"),
            patch(f"{JOB}.build_policy", return_value=MagicMock()),
            patch(f"{JOB}._load_policy_from_checkpoint", return_value=MagicMock()),
            patch("physicalai.train.trainer.Trainer") as trainer_class,
        ):
            trainer_class.return_value.fit.side_effect = fake_fit
            run_training_job(
                spec,
                dataset_root=tmp_path / "snapshot",
                output_dir=tmp_path / "model",
                cache_dir=tmp_path / "cache" / "job",
                report=MagicMock(),
                should_stop=lambda: False,
            )

        assert seen_during_fit["HF_TOKEN"] == "hf-secret"
        assert "HF_TOKEN" not in os.environ

    def test_hf_token_restores_a_prior_process_environment_value(self, tmp_path: Path, monkeypatch) -> None:
        """A token set on the trainer's own process (not per-job) is restored, not clobbered."""
        monkeypatch.setenv("HF_TOKEN", "operator-set-token")
        spec = TrainingJobSpec(policy="act", run_options=RunOptions(hf_token=SecretStr("job-secret")))

        _run(spec, tmp_path)

        assert os.environ["HF_TOKEN"] == "operator-set-token"

    def test_no_hf_token_leaves_environment_untouched(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.delenv("HF_TOKEN", raising=False)
        spec = TrainingJobSpec(policy="act")

        _run(spec, tmp_path)

        assert "HF_TOKEN" not in os.environ

    def test_trainer_is_configured_from_the_spec(self, tmp_path: Path) -> None:
        spec = TrainingJobSpec(
            policy="act",
            max_epochs=5,
            precision="32-true",
            auto_scale_batch_size=True,
            device_type="cpu",
            device_index=1,
        )

        trainer_class = _run(spec, tmp_path)

        kwargs = trainer_class.call_args.kwargs
        assert kwargs["max_epochs"] == 5
        assert kwargs["precision"] == "32-true"
        assert kwargs["auto_scale_batch_size"] is True
        assert (kwargs["accelerator"], kwargs["strategy"], kwargs["devices"]) == ("cpu", "auto", [1])

    @pytest.mark.parametrize("device_type", ["xpu", None])
    @pytest.mark.parametrize("device_index", [None, 0, 1])
    def test_xpu_uses_selected_device(self, tmp_path: Path, device_type: str | None, device_index: int | None) -> None:
        import torch
        from physicalai.train.trainer import Trainer

        spec = TrainingJobSpec(policy="act", device_type=device_type, device_index=device_index, precision="32-true")
        with patch("torch.xpu.is_available", return_value=True), patch(f"{JOB}._release_memory"):
            trainer_class = _run(spec, tmp_path)
            trainer = Trainer(**trainer_class.call_args.kwargs)

        assert trainer.strategy.root_device == torch.device("xpu", device_index or 0)
        assert trainer_class.call_args.kwargs["devices"] == ([device_index] if device_index is not None else 1)

    def test_dataset_is_loaded_from_the_local_root(self, tmp_path: Path) -> None:
        spec = TrainingJobSpec(policy="act", batch_size=16, num_workers=2, val_split=0.25)
        cache_dir = tmp_path / "cache" / "job"

        with (
            patch("physicalai.data.LeRobotDataModule") as datamodule,
            patch(f"{JOB}.build_policy"),
            patch(f"{JOB}._load_policy_from_checkpoint", return_value=MagicMock()),
            patch("physicalai.train.trainer.Trainer") as trainer_class,
        ):
            trainer_class.return_value.fit.side_effect = lambda *a, **k: (cache_dir / CHECKPOINT_NAME).write_text("x")
            run_training_job(
                spec,
                dataset_root=tmp_path / "snapshot",
                output_dir=tmp_path / "model",
                cache_dir=cache_dir,
                report=MagicMock(),
                should_stop=lambda: False,
            )

        kwargs = datamodule.call_args.kwargs
        assert kwargs["root"] == str(tmp_path / "snapshot")
        assert (kwargs["train_batch_size"], kwargs["num_workers"], kwargs["val_split"]) == (16, 2, 0.25)

    @pytest.mark.parametrize("augment_images", [True, False])
    def test_image_augmentation_is_opt_in(self, tmp_path: Path, augment_images: bool) -> None:
        """The GUI checkbox is the only thing standing between off and the default pipeline."""
        from physicalai.transforms import DefaultImageAugmentations

        spec = TrainingJobSpec(policy="act", augment_images=augment_images)
        cache_dir = tmp_path / "cache" / "job"

        with (
            patch("physicalai.data.LeRobotDataModule") as datamodule,
            patch(f"{JOB}.build_policy"),
            patch(f"{JOB}._load_policy_from_checkpoint", return_value=MagicMock()),
            patch("physicalai.train.trainer.Trainer") as trainer_class,
        ):
            trainer_class.return_value.fit.side_effect = lambda *a, **k: (cache_dir / CHECKPOINT_NAME).write_text("x")
            run_training_job(
                spec,
                dataset_root=tmp_path / "snapshot",
                output_dir=tmp_path / "model",
                cache_dir=cache_dir,
                report=MagicMock(),
                should_stop=lambda: False,
            )

        transforms = datamodule.call_args.kwargs["image_transforms"]
        if augment_images:
            assert isinstance(transforms, DefaultImageAugmentations)
        else:
            assert transforms is None

    def test_completed_run_publishes_the_cache_as_the_model_directory(self, tmp_path: Path) -> None:
        """The final checkpoint comes solely from the ModelCheckpoint callback, not an explicit save."""
        trainer_class = _run(TrainingJobSpec(policy="act"), tmp_path)

        trainer = trainer_class.return_value
        trainer.save_checkpoint.assert_not_called()
        assert (tmp_path / "model").is_dir()
        assert (tmp_path / "model" / CHECKPOINTS_DIRNAME / FINAL_CHECKPOINT_ID / CHECKPOINT_NAME).is_file()
        manifest = load_training_manifest(tmp_path / "model")
        assert manifest is not None
        assert manifest.default_checkpoint_id == FINAL_CHECKPOINT_ID
        assert [entry.id for entry in manifest.checkpoints] == [FINAL_CHECKPOINT_ID]
        assert not (tmp_path / "cache" / "job").exists()

    def test_a_model_checkpoint_callback_is_configured_to_keep_the_last_epoch(self, tmp_path: Path) -> None:
        """The callback overwrites model.ckpt at each epoch end without deleting earlier phase checkpoints."""
        from lightning.pytorch.callbacks import ModelCheckpoint

        trainer_class = _run(TrainingJobSpec(policy="act"), tmp_path)

        callbacks = trainer_class.call_args.kwargs["callbacks"]
        checkpoint_callbacks = [c for c in callbacks if isinstance(c, ModelCheckpoint)]
        assert len(checkpoint_callbacks) == 1
        callback = checkpoint_callbacks[0]
        assert callback.dirpath == str(tmp_path / "cache" / "job")
        assert (callback.monitor, callback.save_top_k, callback._enable_version_counter) == (None, -1, False)

    def test_checkpoint_callback_keeps_the_last_epoch_and_preserves_phase_one_on_prefix(self, tmp_path: Path) -> None:
        """Verify with a real Lightning Trainer that the final epoch wins even if val/loss worsens,
        and that prefixing filename for phase 2 does not delete phase 1's model.ckpt."""
        import lightning
        import torch
        from lightning.pytorch.callbacks import Callback, ModelCheckpoint

        class _ToyModule(lightning.LightningModule):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))

            def training_step(self, batch: list[torch.Tensor], _batch_idx: int) -> torch.Tensor:
                return (self.weight - batch[0]).pow(2).mean()

            def validation_step(self, _batch: list[torch.Tensor], _batch_idx: int) -> None:
                # Rising val/loss would have pinned epoch 0 under monitor="val/loss".
                self.log("val/loss", float(self.current_epoch + 1))

            def configure_optimizers(self) -> torch.optim.Optimizer:
                return torch.optim.SGD(self.parameters(), lr=0.1)

        class _PrefixAtEpoch2(Callback):
            def on_train_epoch_start(self, trainer: lightning.Trainer, _pl_module: lightning.LightningModule) -> None:
                if trainer.current_epoch == 2:
                    for cb in trainer.checkpoint_callbacks:
                        if isinstance(cb, ModelCheckpoint) and cb.filename is not None:
                            cb.filename = f"{SNAPFLOW_CHECKPOINT_PREFIX}{cb.filename}"

        callback = ModelCheckpoint(
            dirpath=tmp_path,
            filename=Path(CHECKPOINT_NAME).stem,
            save_top_k=-1,
            monitor=None,
            enable_version_counter=False,
        )
        dataset = torch.utils.data.TensorDataset(torch.ones(4, 1))
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=2)
        trainer = lightning.Trainer(
            max_epochs=4,
            callbacks=[callback, _PrefixAtEpoch2()],
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(_ToyModule(), dataloader, dataloader)

        files = sorted(path.name for path in tmp_path.iterdir())
        assert files == [CHECKPOINT_NAME, SNAPFLOW_CHECKPOINT_NAME]
        phase1 = torch.load(tmp_path / CHECKPOINT_NAME, weights_only=False)
        phase2 = torch.load(tmp_path / SNAPFLOW_CHECKPOINT_NAME, weights_only=False)
        assert phase1["epoch"] == 1
        assert phase2["epoch"] == 3

    def test_milestone_callback_is_omitted_when_no_extra_checkpoints_are_requested(self, tmp_path: Path) -> None:
        assert _build_milestone_callback(TrainingJobSpec(policy="act"), tmp_path) is None

    def test_milestone_callback_saves_weight_only_checkpoints_at_percentages_epochs_and_steps(
        self, tmp_path: Path
    ) -> None:
        import lightning
        import torch

        class _ToyModule(lightning.LightningModule):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))

            def training_step(self, batch: list[torch.Tensor], _batch_idx: int) -> torch.Tensor:
                return (self.weight - batch[0]).pow(2).mean()

            def configure_optimizers(self) -> torch.optim.Optimizer:
                return torch.optim.SGD(self.parameters(), lr=0.1)

        # 4 epochs x 2 steps/epoch = 8 total steps -> 50% is step 4 (end of epoch 2), 75% is step 6 (end of epoch 3).
        # Epoch 2 also lands on step 4 and must be deduplicated; step 1 and epoch 1 trigger separately.
        spec = TrainingJobSpec(
            policy="act",
            max_epochs=4,
            extra_checkpoints=ExtraCheckpoints(percentages=[50, 75], epochs=[1, 2], steps=[1]),
        )
        callback = _build_milestone_callback(spec, tmp_path)
        assert callback is not None

        dataset = torch.utils.data.TensorDataset(torch.ones(4, 1))
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=2)
        trainer = lightning.Trainer(
            max_epochs=4,
            callbacks=[callback],
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(_ToyModule(), dataloader)

        checkpoints_dir = tmp_path / CHECKPOINTS_DIRNAME
        dirs = sorted(path.name for path in checkpoints_dir.iterdir() if path.is_dir())
        assert dirs == [
            "step-1",
            "step-2",
            "step-4",
            "step-6",
        ]
        assert [entry.percentage for entry in callback.entries] == [None, None, 50, 75]
        for checkpoint_id in dirs:
            assert (checkpoints_dir / checkpoint_id / CHECKPOINT_NAME).is_file()
        sample = torch.load(checkpoints_dir / "step-4" / CHECKPOINT_NAME, weights_only=False)
        assert "state_dict" in sample
        assert "optimizer_states" not in sample
        assert sorted(entry.id for entry in callback.entries) == dirs

    def test_milestone_callback_resolves_percentages_after_batch_size_tuning(self, tmp_path: Path) -> None:
        import lightning
        import torch
        from lightning.pytorch.callbacks import Callback

        class _ToyModule(lightning.LightningModule):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))

            def training_step(self, batch: list[torch.Tensor], _batch_idx: int) -> torch.Tensor:
                return (self.weight - batch[0]).pow(2).mean()

            def configure_optimizers(self) -> torch.optim.Optimizer:
                return torch.optim.SGD(self.parameters(), lr=0.1)

        class _ResizableDataModule(lightning.LightningDataModule):
            def __init__(self) -> None:
                super().__init__()
                self.batch_size = 1

            def train_dataloader(self) -> torch.utils.data.DataLoader[tuple[torch.Tensor, ...]]:
                dataset = torch.utils.data.TensorDataset(torch.ones(8, 1))
                return torch.utils.data.DataLoader(dataset, batch_size=self.batch_size)

        class _ResizeBatchInFitStart(Callback):
            """Mimic BatchSizeFinder appended after user callbacks by physicalai.train.Trainer."""

            def __init__(self, datamodule: _ResizableDataModule) -> None:
                self._datamodule = datamodule

            def on_fit_start(self, _trainer: lightning.Trainer, _pl_module: lightning.LightningModule) -> None:
                self._datamodule.batch_size = 4

        spec = TrainingJobSpec(
            policy="act",
            max_epochs=4,
            extra_checkpoints=ExtraCheckpoints(percentages=[50, 75]),
        )
        callback = _build_milestone_callback(spec, tmp_path)
        assert callback is not None

        # Pre-tuning: 8 samples / batch 1 * 4 epochs = 32 steps (50%/75% would be 16/24 and never hit).
        # Post-tuning: 8 samples / batch 4 * 4 epochs = 8 steps (50%/75% are steps 4 and 6).
        datamodule = _ResizableDataModule()
        trainer = lightning.Trainer(
            max_epochs=4,
            callbacks=[callback, _ResizeBatchInFitStart(datamodule)],
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(_ToyModule(), datamodule=datamodule)

        checkpoints_dir = tmp_path / CHECKPOINTS_DIRNAME
        dirs = sorted(path.name for path in checkpoints_dir.iterdir() if path.is_dir())
        assert dirs == ["step-4", "step-6"]
        for checkpoint_id in dirs:
            assert (checkpoints_dir / checkpoint_id / CHECKPOINT_NAME).is_file()

    def test_missing_checkpoint_from_the_callback_falls_back_to_an_explicit_save(self, tmp_path: Path) -> None:
        """A run with nothing for the callback to monitor (e.g. no validation split) still gets a checkpoint."""
        trainer_class = _run(TrainingJobSpec(policy="act"), tmp_path, write_checkpoint=False)

        trainer = trainer_class.return_value
        trainer.save_checkpoint.assert_called_once_with(tmp_path / "cache" / "job" / CHECKPOINT_NAME)
        assert (tmp_path / "model" / CHECKPOINTS_DIRNAME / FINAL_CHECKPOINT_ID / CHECKPOINT_NAME).is_file()

    def test_completed_run_replaces_an_existing_model_directory(self, tmp_path: Path) -> None:
        """Retraining into the same directory must not merge with the old model."""
        output_dir = tmp_path / "model"
        output_dir.mkdir()
        (output_dir / "stale.txt").write_text("old")

        _run(TrainingJobSpec(policy="act"), tmp_path)

        assert not (output_dir / "stale.txt").exists()

    def test_canceled_run_leaves_no_model_behind(self, tmp_path: Path) -> None:
        """A partially trained policy is not an artifact worth keeping."""
        trainer_class = _run(TrainingJobSpec(policy="act"), tmp_path, should_stop=True)

        trainer_class.return_value.save_checkpoint.assert_not_called()
        assert not (tmp_path / "model").exists()

    def test_training_start_is_reported(self, tmp_path: Path) -> None:
        report = MagicMock()

        _run(TrainingJobSpec(policy="act"), tmp_path, report=report)

        assert report.call_args_list[0].args == (0, "Training model", {})

    def test_policy_is_exported_to_every_supported_backend(self, tmp_path: Path) -> None:
        policy = _ExportablePolicy([ExportBackend.TORCH, ExportBackend.OPENVINO])
        report = MagicMock()

        _run(TrainingJobSpec(policy="act"), tmp_path, policy=policy, report=report)

        exports = tmp_path / "model" / CHECKPOINTS_DIRNAME / FINAL_CHECKPOINT_ID / EXPORTS_DIRNAME
        assert policy.exported == [
            (str(exports / "torch"), ExportBackend.TORCH),
            (str(exports / "openvino"), ExportBackend.OPENVINO),
        ]
        assert (99, "Exporting to torch format", {}) in [call.args for call in report.call_args_list]

    def test_only_the_requested_export_backends_are_produced(self, tmp_path: Path) -> None:
        policy = _ExportablePolicy([ExportBackend.TORCH, ExportBackend.OPENVINO])

        _run(TrainingJobSpec(policy="act", export_backends=["openvino"]), tmp_path, policy=policy)

        assert [backend for _, backend in policy.exported] == [ExportBackend.OPENVINO]

    def test_a_requested_backend_the_policy_cannot_produce_is_skipped(self, tmp_path: Path) -> None:
        """Which formats a policy can trace is the policy's to say, not the caller's."""
        policy = _ExportablePolicy([ExportBackend.TORCH])

        _run(TrainingJobSpec(policy="smolvla", export_backends=["torch", "onnx"]), tmp_path, policy=policy)

        assert [backend for _, backend in policy.exported] == [ExportBackend.TORCH]

    def test_requesting_no_supported_backend_exports_nothing(self, tmp_path: Path) -> None:
        policy = _ExportablePolicy([ExportBackend.TORCH])

        _run(TrainingJobSpec(policy="act", export_backends=["onnx"]), tmp_path, policy=policy)

        assert policy.exported == []

    def test_a_failing_export_backend_does_not_fail_the_job(self, tmp_path: Path) -> None:
        """Weights are already saved by then; one bad backend must not lose them."""
        policy = _ExportablePolicy(
            [ExportBackend.TORCH, ExportBackend.OPENVINO],
            failing={ExportBackend.TORCH},
        )

        _run(TrainingJobSpec(policy="act"), tmp_path, policy=policy)

        assert [backend for _, backend in policy.exported] == [ExportBackend.OPENVINO]

    @pytest.mark.parametrize("policy_name", ["act", "smolvla", "pi05"])
    def test_compiled_policy_reloads_the_selected_checkpoint_for_export(self, policy_name: str, tmp_path: Path) -> None:
        """Exports must use the selected checkpoint even when training was compiled."""
        policy = _ExportablePolicy([ExportBackend.OPENVINO])

        with patch(f"{JOB}._load_policy_from_checkpoint") as reload:
            reload.return_value = policy
            _run(
                TrainingJobSpec(policy=policy_name, compile_model=True),
                tmp_path,
                policy=policy,
                checkpoint_loader=reload,
            )

        reload.assert_called_once()
        assert (
            reload.call_args.args[1] == tmp_path / "model" / CHECKPOINTS_DIRNAME / FINAL_CHECKPOINT_ID / CHECKPOINT_NAME
        )
        assert reload.call_args.args[0].compile_model is False
        assert [backend for _, backend in policy.exported] == [ExportBackend.OPENVINO]

    def test_checkpoint_reload_failure_fails_the_job(self, tmp_path: Path) -> None:
        """Do not silently export final-epoch weights when the selected checkpoint fails to load."""
        with (
            patch(f"{JOB}._load_policy_from_checkpoint", side_effect=RuntimeError("reload failed")) as reload,
            pytest.raises(RuntimeError, match="reload failed"),
        ):
            _run(TrainingJobSpec(policy="act"), tmp_path, checkpoint_loader=reload)

        reload.assert_called_once()

    def test_trainer_and_datamodule_are_released_before_export(self, tmp_path: Path) -> None:
        """Release training resources and the live policy before checkpoint reload.

        Lightning wires ``policy._trainer = trainer`` and ``trainer.datamodule =
        datamodule`` during ``fit`` and never undoes it; that link is simulated
        here since the real ``Trainer`` is mocked out. Without breaking it, the
        trained policy keeps the whole trainer graph reachable and no amount of
        ``gc.collect()`` can reclaim it. Checkpoint reconstruction must happen
        only after those references and the trained policy are released.
        """
        cache_dir = tmp_path / "cache" / "job"
        trained_policy_ref: list[weakref.ReferenceType[_ExportablePolicy] | None] = [None]
        exported_policy = _ExportablePolicy([ExportBackend.TORCH])

        with (
            patch("physicalai.data.LeRobotDataModule") as datamodule_class,
            patch(f"{JOB}.build_policy") as build_policy_mock,
            patch("physicalai.train.trainer.Trainer") as trainer_class,
            patch(f"{JOB}._release_memory", side_effect=gc.collect) as release_memory,
            patch(f"{JOB}._load_policy_from_checkpoint") as reload,
        ):
            trainer_instance = trainer_class.return_value
            datamodule_instance = datamodule_class.return_value

            def build_test_policy(*args: Any, **kwargs: Any) -> _ExportablePolicy:
                policy = _ExportablePolicy([ExportBackend.TORCH])
                trained_policy_ref[0] = weakref.ref(policy)
                return policy

            build_policy_mock.side_effect = build_test_policy

            # Simulate what Lightning's real `trainer.fit(policy, datamodule)` wires up,
            # including writing the checkpoint via the ModelCheckpoint callback.
            # A plain function avoids unittest.mock retaining fit's policy
            # argument in call history after training has returned.
            trainer_instance.fit = partial(
                _wire_mocked_fit,
                trainer_instance,
                cache_dir / CHECKPOINT_NAME,
            )

            trainer_ref = weakref.ref(trainer_instance)
            datamodule_ref = weakref.ref(datamodule_instance)

            reload.side_effect = partial(
                _assert_resources_released_before_reload,
                trainer_ref,
                trained_policy_ref,
                release_memory,
                exported_policy,
            )

            run_training_job(
                TrainingJobSpec(policy="act"),
                dataset_root=tmp_path / "snapshot",
                output_dir=tmp_path / "model",
                cache_dir=cache_dir,
                report=MagicMock(),
                should_stop=lambda: False,
            )

            reload.assert_called_once()

        # Drop the test's own strong refs before collecting, mirroring what
        # run_training_job does internally with its local `trainer`/`datamodule`.
        del trainer_instance, datamodule_instance, trainer_class, datamodule_class, reload, release_memory
        gc.collect()

        assert trainer_ref() is None, "trainer is still reachable; the reference cycle was not broken"
        assert datamodule_ref() is None, "datamodule is still reachable; the reference cycle was not broken"
        assert trained_policy_ref[0] is not None and trained_policy_ref[0]() is None


SNAPFLOW_SPEC = TrainingJobSpec(policy="pi05", max_epochs=8, snapflow_start_epoch=5)


class TestSnapFlowDistillation:
    """A distillation run keeps two checkpoints, and export/resolve pick the distilled one."""

    @staticmethod
    def _snapflow_callback(trainer_class: MagicMock) -> Any | None:
        callbacks = trainer_class.call_args.kwargs["callbacks"]
        return next((c for c in callbacks if type(c).__name__ == "SnapFlowPhaseCallback"), None)

    def test_a_flow_matching_run_gets_no_phase_callback(self, tmp_path: Path) -> None:
        trainer_class = _run(TrainingJobSpec(policy="pi05"), tmp_path)

        assert self._snapflow_callback(trainer_class) is None

    def test_the_phase_callback_fires_at_the_boundary_the_spec_asks_for(self, tmp_path: Path) -> None:
        trainer_class = _run(SNAPFLOW_SPEC, tmp_path, reach_snapflow_phase=True)

        callback = self._snapflow_callback(trainer_class)
        assert callback is not None
        assert (callback.start_epoch, callback.start_step) == (5, None)
        # Phase-2 checkpoints must land beside phase 1's rather than replace
        # them; the prefix is what SNAPFLOW_CHECKPOINT_NAME relies on.
        assert callback.checkpoint_prefix == "snapflow-"
        assert callback.restore_best_teacher is False

    def test_both_checkpoints_are_kept_side_by_side(self, tmp_path: Path) -> None:
        """The distilled default references the original weights at the phase boundary."""
        _run(SNAPFLOW_SPEC, tmp_path, reach_snapflow_phase=True)

        checkpoints = tmp_path / "model" / CHECKPOINTS_DIRNAME
        assert (checkpoints / TEACHER_CHECKPOINT_ID / CHECKPOINT_NAME).read_text() == "flow-matching"
        assert (checkpoints / "step-80-snapflow" / CHECKPOINT_NAME).read_text() == "distilled"
        manifest = load_training_manifest(tmp_path / "model")
        assert manifest is not None and manifest.default_checkpoint_id == "step-80-snapflow"
        child = manifest.get_checkpoint(manifest.default_checkpoint_id)
        assert child and child.parent_checkpoint_id == "step-50" and child.method == "snapflow"
        assert resolve_resume_checkpoint(tmp_path / "model") == (checkpoints / TEACHER_CHECKPOINT_ID / CHECKPOINT_NAME)

    def test_standalone_snapflow_starts_at_step_zero_and_saves_its_own_metrics(self, tmp_path: Path) -> None:
        import lightning
        import torch

        class ToyPolicy(lightning.LightningModule):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))
                self.config = MagicMock(snapflow_enabled=False)

            def enable_snapflow(self, **_options: object) -> None:
                self.config.snapflow_enabled = True

            def training_step(self, batch: list[torch.Tensor], _batch_idx: int) -> torch.Tensor:
                assert self.config.snapflow_enabled
                loss = (self.weight - batch[0]).pow(2).mean()
                self.log("train/loss", loss, on_epoch=True)
                return loss

            def configure_optimizers(self) -> torch.optim.Optimizer:
                return torch.optim.SGD(self.parameters(), lr=0.1)

        class Data(lightning.LightningDataModule):
            def train_dataloader(self) -> torch.utils.data.DataLoader[tuple[torch.Tensor, ...]]:
                return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.ones(2, 1)))

        def trainer(**kwargs: Any) -> lightning.Trainer:
            kwargs.pop("auto_scale_batch_size")
            return lightning.Trainer(**kwargs, enable_progress_bar=False, enable_model_summary=False)

        cache = tmp_path / "job"
        source = tmp_path / "source.ckpt"
        source.write_text("original")
        spec = TrainingJobSpec(
            policy="smolvla",
            max_epochs=2,
            precision="32-true",
            device_type="cpu",
            run_options=RunOptions(resume_from=source, distill_only=True),
        )
        with (
            patch("physicalai.data.LeRobotDataModule", return_value=Data()),
            patch("physicalai.train.trainer.Trainer", side_effect=trainer),
            patch(f"{JOB}._load_policy_from_checkpoint", return_value=ToyPolicy()) as load,
        ):
            run_training_job(
                spec,
                dataset_root=tmp_path,
                output_dir=cache,
                cache_dir=cache,
                report=MagicMock(),
                should_stop=lambda: False,
            )
        load.assert_called_once_with(spec, source)
        saved = torch.load(cache / CHECKPOINT_NAME, weights_only=False)
        assert saved["global_step"] == 4 and "optimizer_states" not in saved
        assert "train/loss" in (cache / "version_0/metrics.csv").read_text()
        assert source.read_text() == "original"

    def test_snapflow_boundary_and_final_share_coincident_milestones(self, tmp_path: Path) -> None:
        from training.job import _finalize_checkpoints

        spec = TrainingJobSpec(
            policy="pi05",
            max_epochs=8,
            snapflow_start_epoch=5,
            extra_checkpoints=ExtraCheckpoints(percentages=[50], steps=[60, 80]),
        )
        callback = _build_milestone_callback(spec, tmp_path)
        assert callback is not None
        trainer = MagicMock(estimated_stepping_batches=80, max_epochs=8)
        callback.on_train_start(trainer, MagicMock())
        for step, epoch in [(40, 4), (60, 6), (80, 7)]:
            trainer.global_step, trainer.current_epoch = step, epoch
            callback.on_train_batch_end(trainer, MagicMock(), None, None, 0)
        (tmp_path / CHECKPOINT_NAME).write_text("original")
        (tmp_path / SNAPFLOW_CHECKPOINT_NAME).write_text("distilled")
        phase = MagicMock(start_epoch=5)
        phase.state_dict.return_value = {"activated": True, "activated_at_step": 40}
        _finalize_checkpoints(trainer, tmp_path, snapflow_callback=phase, milestone_callback=callback)
        manifest = load_training_manifest(tmp_path)
        assert manifest and manifest.default_checkpoint_id == "step-80-snapflow"
        assert [(c.id, c.percentage, c.parent_checkpoint_id) for c in manifest.checkpoints] == [
            ("step-40", 50, None),
            ("step-60-snapflow", None, "step-40"),
            ("step-80-snapflow", None, "step-40"),
        ]

    def test_resume_rejects_distilled_checkpoint_after_teacher_deletion(self, tmp_path: Path) -> None:
        from training.manifest import write_training_manifest

        _run(SNAPFLOW_SPEC, tmp_path, reach_snapflow_phase=True)
        root = tmp_path / "model"
        manifest = load_training_manifest(root)
        assert manifest is not None
        manifest.checkpoints = [entry for entry in manifest.checkpoints if entry.id != TEACHER_CHECKPOINT_ID]
        write_training_manifest(root, manifest)
        with pytest.raises(ValueError, match="teacher checkpoint"):
            resolve_resume_checkpoint(root)

    def test_a_distillation_phase_that_saved_nothing_falls_back_to_the_live_weights(self, tmp_path: Path) -> None:
        """The run did distil, so it must not ship with no distilled checkpoint at all."""
        trainer_class = _run(
            SNAPFLOW_SPEC,
            tmp_path,
            reach_snapflow_phase=True,
            write_distilled_checkpoint=False,
        )

        trainer_class.return_value.save_checkpoint.assert_called_once_with(
            tmp_path / "cache" / "job" / SNAPFLOW_CHECKPOINT_NAME
        )
        checkpoints = tmp_path / "model" / CHECKPOINTS_DIRNAME
        assert (checkpoints / TEACHER_CHECKPOINT_ID / CHECKPOINT_NAME).read_text() == "flow-matching"
        assert (checkpoints / "step-80-snapflow" / CHECKPOINT_NAME).is_file()

    def test_a_run_that_never_reached_the_boundary_ships_only_the_flow_matching_checkpoint(
        self, tmp_path: Path
    ) -> None:
        """No distillation happened (e.g. max_epochs was lowered on a resume), so nothing is fabricated."""
        _run(SNAPFLOW_SPEC, tmp_path, reach_snapflow_phase=False)

        checkpoints = tmp_path / "model" / CHECKPOINTS_DIRNAME
        assert (checkpoints / FINAL_CHECKPOINT_ID / CHECKPOINT_NAME).read_text() == "flow-matching"
        assert not (checkpoints / TEACHER_CHECKPOINT_ID).exists()

    def test_exports_reload_from_the_distilled_checkpoint(self, tmp_path: Path) -> None:
        """The live end-of-fit policy is the final epoch, not necessarily the best
        distilled one on disk; export must reload to match what resolve_checkpoint
        (and therefore resume/download) would pick."""
        policy = _ExportablePolicy([ExportBackend.OPENVINO])

        with patch(f"{JOB}._load_policy_from_checkpoint") as reload:
            _run(
                SNAPFLOW_SPEC,
                tmp_path,
                policy=policy,
                reach_snapflow_phase=True,
                checkpoint_loader=reload,
            )

        reload.assert_called_once()
        assert reload.call_args.args[1] == tmp_path / "model/checkpoints/step-80-snapflow/model.ckpt"

    def test_a_flow_matching_run_reloads_the_selected_checkpoint_for_export(self, tmp_path: Path) -> None:
        policy = _ExportablePolicy([ExportBackend.OPENVINO])

        with patch(f"{JOB}._load_policy_from_checkpoint") as reload:
            reload.return_value = policy
            _run(TrainingJobSpec(policy="pi05"), tmp_path, policy=policy, checkpoint_loader=reload)

        reload.assert_called_once()
        assert (
            reload.call_args.args[1] == tmp_path / "model" / CHECKPOINTS_DIRNAME / FINAL_CHECKPOINT_ID / CHECKPOINT_NAME
        )
        assert [backend for _, backend in policy.exported] == [ExportBackend.OPENVINO]


class TestResolveCheckpoint:
    def test_prefers_the_distilled_checkpoint_when_present(self, tmp_path: Path) -> None:
        (tmp_path / CHECKPOINT_NAME).write_text("flow-matching")
        (tmp_path / SNAPFLOW_CHECKPOINT_NAME).write_text("distilled")

        assert resolve_checkpoint(tmp_path) == tmp_path / SNAPFLOW_CHECKPOINT_NAME

    def test_falls_back_to_the_ordinary_checkpoint(self, tmp_path: Path) -> None:
        (tmp_path / CHECKPOINT_NAME).write_text("flow-matching")

        assert resolve_checkpoint(tmp_path) == tmp_path / CHECKPOINT_NAME


class TestLoadPolicyFromCheckpoint:
    def test_pi05_normalizes_max_autotune_to_default(self, tmp_path: Path) -> None:
        forward_fn = MagicMock()
        policy = MagicMock()
        policy.config = SimpleNamespace(compile_mode="max-autotune")
        policy.forward = forward_fn

        spec = TrainingJobSpec(policy="pi05", compile_model=True)
        with (
            patch("physicalai.policies.get_physicalai_policy_class") as get_cls,
            patch("torch.compile") as mock_compile,
        ):
            get_cls.return_value.load_from_checkpoint.return_value = policy
            _load_policy_from_checkpoint(spec, tmp_path / "checkpoint.ckpt")

        mock_compile.assert_called_once_with(forward_fn, mode="default")
