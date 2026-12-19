# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the shared training job spec and runner.

``run_training_job`` is the single training path used both in-process by the
studio and by the standalone trainer service, so what is asserted here is the
contract both depend on: how a spec becomes a policy and a ``Trainer``, where
artifacts land, and what a canceled run leaves behind. Most tests mock
Lightning's fit loop; the validation cancellation test runs it on CPU.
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
    CHECKPOINT_NAME,
    EXPORTS_DIRNAME,
    PEFT_POLICIES,
    PRETRAINED_BASE_CHECKPOINTS,
    SNAPFLOW_CHECKPOINT_NAME,
    _build_validation_cadence_callback,
    _load_policy_from_checkpoint,
    build_policy,
    is_valid_wandb_run_url,
    resolve_checkpoint,
    run_training_job,
    sanitize_extra_info_wandb_url,
)

JOB = "training.job"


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

    def test_multi_device_spec_round_trips_through_json(self) -> None:
        """A remote training request may explicitly select multiple XPUs."""
        spec = TrainingJobSpec(policy="act", device_type="xpu", device_index=[0, 1, 2, 3])

        assert TrainingJobSpec.model_validate_json(spec.model_dump_json()) == spec

    @pytest.mark.parametrize("device_index", [[], [-1, 0], [0, 0]])
    def test_invalid_device_lists_are_rejected(self, device_index: list[int]) -> None:
        with pytest.raises(ValidationError):
            TrainingJobSpec(policy="act", device_index=device_index)

    @pytest.mark.parametrize("device_type", ["cpu", "mps"])
    def test_device_lists_are_rejected_for_non_gpu_accelerators(self, device_type: str) -> None:
        with pytest.raises(ValidationError, match="only supported for CUDA and XPU"):
            TrainingJobSpec(policy="act", device_type=device_type, device_index=[0, 1])

    def test_step_budget_round_trips_without_default_epochs(self) -> None:
        spec = TrainingJobSpec(policy="act", max_steps=100)
        assert spec.max_epochs is None
        assert TrainingJobSpec.model_validate_json(spec.model_dump_json()) == spec

    @pytest.mark.parametrize("boundary", [0, 100, 101])
    def test_step_boundary_must_leave_teacher_and_distillation_updates(self, boundary: int) -> None:
        with pytest.raises(ValidationError):
            TrainingJobSpec(policy="pi05", max_steps=100, snapflow_start_step=boundary)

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

            def fit(**_kwargs: object) -> None:
                callback = trainer_class.call_args.kwargs["callbacks"][1]
                trainer.global_step = 0
                callback.on_fit_start(trainer, None)
                trainer.global_step = 1
                metrics = cache_dir / "version_0" / "metrics.csv"
                metrics.parent.mkdir()
                metrics.write_text(csv)
                callback.on_train_batch_end(trainer, None, None, None, 0)
                pytest.fail("Stop and keep should interrupt fit after the training step")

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

        assert (output_dir / CHECKPOINT_NAME).read_text() == "weights"
        assert (output_dir / "version_0" / "metrics.csv").read_text() == csv
        export.assert_called_once()

    def test_step_budget_configures_cross_epoch_validation(self, tmp_path: Path) -> None:
        kwargs = _run(TrainingJobSpec(policy="act", max_steps=1500), tmp_path).call_args.kwargs
        assert (kwargs["max_epochs"], kwargs["max_steps"]) == (-1, 1500)
        assert kwargs["check_val_every_n_epoch"] is None
        assert kwargs["val_check_interval"] == 1000

    @pytest.mark.parametrize(
        ("batches", "expected"),
        [(25000, 25000), (30, 30), (float("inf"), 1000)],
    )
    def test_step_validation_uses_epoch_length(self, batches: float, expected: int) -> None:
        callback = _build_validation_cadence_callback(TrainingJobSpec(policy="act", max_steps=2000))
        trainer = SimpleNamespace(num_training_batches=batches, global_step=0)

        callback.on_train_start(trainer, None)

        assert trainer.val_check_batch == expected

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

    @pytest.mark.parametrize("exit_code", [0, 1])
    def test_wandb_run_reports_url_and_fit_outcome(self, tmp_path: Path, monkeypatch, exit_code: int) -> None:
        monkeypatch.delenv("WANDB_API_KEY", raising=False)
        monkeypatch.delenv("WANDB_PROJECT", raising=False)
        spec = TrainingJobSpec(policy="act", run_options=RunOptions(wandb_api_key=SecretStr("wandb-secret")))
        url = "https://wandb.ai/team/physical-ai-studio/runs/123"
        fake_wandb_logger = MagicMock(name="wandb_logger")
        fake_wandb_logger.experiment.url = url
        report = MagicMock()

        def fake_fit(*_args: object, **_kwargs: object) -> None:
            assert os.environ["WANDB_API_KEY"] == "wandb-secret"
            callbacks = trainer_class.call_args.kwargs["callbacks"]
            trainer = trainer_class.return_value
            trainer.is_global_zero = True
            trainer.global_step = 0
            trainer.current_epoch = 0
            trainer.max_steps = 10
            callbacks[-1].on_fit_start(trainer, None)
            callbacks[1].on_train_batch_end(trainer, None, None, None, 0)
            if exit_code:
                raise RuntimeError("Fit failed")
            (tmp_path / "cache" / "job" / CHECKPOINT_NAME).write_text("checkpoint")

        with (
            patch("physicalai.data.LeRobotDataModule"),
            patch(f"{JOB}.build_policy", return_value=MagicMock()),
            patch(f"{JOB}._load_policy_from_checkpoint", return_value=MagicMock()),
            patch("lightning.pytorch.loggers.WandbLogger", return_value=fake_wandb_logger) as wandb_cls,
            patch("wandb.finish") as wandb_finish,
            patch("wandb.run", MagicMock()),
            patch("physicalai.train.trainer.Trainer") as trainer_class,
        ):
            trainer_class.return_value.fit.side_effect = fake_fit
            with pytest.raises(RuntimeError, match="Fit failed") if exit_code else nullcontext():
                run_training_job(
                    spec,
                    dataset_root=tmp_path / "snapshot",
                    output_dir=tmp_path / "model",
                    cache_dir=tmp_path / "cache" / "job",
                    report=report,
                    should_stop=lambda: False,
                )

        report.assert_any_call(0, None, {"wandb_run_url": url})
        assert report.call_args_list[-1].args[2]["wandb_run_url"] == url
        assert "WANDB_API_KEY" not in os.environ
        wandb_cls.assert_called_once()
        wandb_kwargs = wandb_cls.call_args.kwargs
        assert wandb_kwargs["project"] == "physical-ai-studio"
        assert wandb_kwargs["name"] == "act"
        assert wandb_kwargs["log_model"] is False
        assert not Path(wandb_kwargs["save_dir"]).is_relative_to(tmp_path / "cache" / "job")
        assert not Path(wandb_kwargs["save_dir"]).exists()
        wandb_settings = wandb_kwargs["settings"]
        assert wandb_settings.console == "off"
        assert wandb_settings.disable_code is True
        assert wandb_settings.disable_git is True
        assert wandb_settings.save_code is False
        assert wandb_settings.x_disable_meta is True
        assert wandb_settings.x_disable_machine_info is True
        assert wandb_settings.x_disable_stats is True
        loggers = trainer_class.call_args.kwargs["logger"]
        assert isinstance(loggers, list) and len(loggers) == 2 and loggers[1] is fake_wandb_logger
        wandb_finish.assert_called_once_with(exit_code=exit_code)

    def test_no_wandb_api_key_uses_only_csv_logger(self, tmp_path: Path, monkeypatch) -> None:
        monkeypatch.delenv("WANDB_API_KEY", raising=False)
        with patch("lightning.pytorch.loggers.WandbLogger") as wandb_cls:
            trainer_class = _run(TrainingJobSpec(policy="act"), tmp_path)

        wandb_cls.assert_not_called()
        assert not isinstance(trainer_class.call_args.kwargs["logger"], list)

    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            ("https://wandb.ai/team/project/runs/123", True),
            ("https://team.wandb.ai/team/project/runs/123", True),
            ("https://forge.coreweave.com/wandb/team/project/runs/123", True),
            ("http://wandb.ai/team/project/runs/123", False),
            ("https://user:pass@wandb.ai/team/project/runs/123", False),
            ("https://evil.example.com/runs/123", False),
            ("https://evil-wandb.ai/runs/123", False),
            ("javascript:alert(1)", False),
            (None, False),
        ],
    )
    def test_wandb_run_url_validation(self, url: object, expected: bool) -> None:
        assert is_valid_wandb_run_url(url) is expected
        sanitized = sanitize_extra_info_wandb_url({"train/loss_step": 0.5, "wandb_run_url": url})
        assert sanitized is not None
        assert sanitized["train/loss_step"] == 0.5
        if expected:
            assert sanitized["wandb_run_url"] == url
        else:
            assert "wandb_run_url" not in sanitized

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

    def test_four_xpus_use_ddp_and_all_selected_devices(self, tmp_path: Path) -> None:
        spec = TrainingJobSpec(policy="act", device_type="xpu", device_index=[0, 1, 2, 3])

        with patch("torch.xpu.is_available", return_value=True):
            trainer_class = _run(spec, tmp_path)

        kwargs = trainer_class.call_args.kwargs
        assert (kwargs["accelerator"], kwargs["strategy"], kwargs["devices"]) == (
            "xpu",
            "xpu_ddp",
            [0, 1, 2, 3],
        )

    @pytest.mark.parametrize("device_type", ["xpu", None])
    @pytest.mark.parametrize("device_index", [None, 0, 1])
    def test_xpu_uses_selected_device(self, tmp_path: Path, device_type: str | None, device_index: int | None) -> None:
        import torch
        from physicalai.train.trainer import Trainer

        spec = TrainingJobSpec(policy="act", device_type=device_type, device_index=device_index, precision="32-true")
        with (
            patch("torch.xpu.is_available", return_value=True),
            patch("torch.xpu.device_count", return_value=4),
            patch(f"{JOB}._release_memory"),
        ):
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
        assert (tmp_path / "model" / CHECKPOINT_NAME).is_file()
        assert not (tmp_path / "cache" / "job").exists()

    def test_a_model_checkpoint_callback_is_configured_to_keep_the_best_epoch(self, tmp_path: Path) -> None:
        """The callback is the sole source of the published checkpoint; assert it stays configured that way."""
        from lightning.pytorch.callbacks import ModelCheckpoint

        trainer_class = _run(TrainingJobSpec(policy="act"), tmp_path)

        callbacks = trainer_class.call_args.kwargs["callbacks"]
        checkpoint_callbacks = [c for c in callbacks if isinstance(c, ModelCheckpoint)]
        assert len(checkpoint_callbacks) == 1
        callback = checkpoint_callbacks[0]
        assert callback.dirpath == str(tmp_path / "cache" / "job")
        assert (callback.monitor, callback.mode, callback.save_top_k) == ("val/loss", "min", 1)

    def test_missing_checkpoint_from_the_callback_falls_back_to_an_explicit_save(self, tmp_path: Path) -> None:
        """A run with nothing for the callback to monitor (e.g. no validation split) still gets a checkpoint."""
        trainer_class = _run(TrainingJobSpec(policy="act"), tmp_path, write_checkpoint=False)

        trainer = trainer_class.return_value
        trainer.save_checkpoint.assert_called_once_with(tmp_path / "cache" / "job" / CHECKPOINT_NAME)
        assert (tmp_path / "model" / CHECKPOINT_NAME).is_file()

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

    @pytest.mark.parametrize(
        ("cancel_on", "keep_weights", "expected_batches"),
        [("train", False, []), ("start", False, []), ("batch", False, [0]), ("batch", True, [0])],
    )
    def test_stopping_fit_stops_validation(
        self, tmp_path: Path, cancel_on: str, keep_weights: bool, expected_batches: list[int]
    ) -> None:
        import torch
        from lightning import LightningDataModule, LightningModule
        from torch.utils.data import DataLoader, TensorDataset

        validation_batches: list[int] = []
        canceled = False

        class ToyDataModule(LightningDataModule):
            train_dataset = TensorDataset(torch.ones(1, 1))

            def train_dataloader(self) -> DataLoader:
                return DataLoader(self.train_dataset)

            def val_dataloader(self) -> DataLoader:
                return DataLoader(TensorDataset(torch.ones(4, 1)))

        class ToyPolicy(LightningModule):
            def __init__(self) -> None:
                super().__init__()
                self.layer = torch.nn.Linear(1, 1)

            def configure_optimizers(self) -> torch.optim.Optimizer:
                return torch.optim.SGD(self.parameters(), lr=0.1)

            def training_step(self, batch: list[torch.Tensor], _batch_idx: int) -> torch.Tensor:
                return self.layer(batch[0]).square().mean()

            def validation_step(self, batch: list[torch.Tensor], batch_idx: int) -> torch.Tensor:
                validation_batches.append(batch_idx)
                loss = self.layer(batch[0]).square().mean()
                self.log("val/loss", loss)
                return loss

        def report(_progress: int, _message: str | None, extra: dict[str, object]) -> None:
            nonlocal canceled
            event = "train" if "train/loss_step" in extra else extra.get("val_event")
            if event == cancel_on:
                canceled = True

        output_dir = tmp_path / "model"
        cache_dir = tmp_path / "cache"
        with (
            patch("physicalai.data.LeRobotDataModule", return_value=ToyDataModule()),
            patch(f"{JOB}.build_policy", return_value=ToyPolicy()),
            patch(f"{JOB}._export_policy"),
            patch(f"{JOB}._export") as export,
        ):
            run_training_job(
                TrainingJobSpec(policy="act", device_type="cpu", precision="32-true", max_epochs=1),
                dataset_root=tmp_path / "snapshot",
                output_dir=output_dir,
                cache_dir=cache_dir,
                report=report,
                should_stop=lambda: canceled and not keep_weights,
                should_keep_checkpoints=lambda: canceled and keep_weights,
            )

        assert canceled
        assert validation_batches == expected_batches
        assert not (cache_dir / CHECKPOINT_NAME).exists()
        assert output_dir.exists() is keep_weights
        assert (output_dir / CHECKPOINT_NAME).is_file() is keep_weights
        assert export.called is keep_weights

    def test_training_start_is_reported(self, tmp_path: Path) -> None:
        report = MagicMock()

        _run(TrainingJobSpec(policy="act"), tmp_path, report=report)

        assert report.call_args_list[0].args == (0, "Training model", {})

    def test_policy_is_exported_to_every_supported_backend(self, tmp_path: Path) -> None:
        policy = _ExportablePolicy([ExportBackend.TORCH, ExportBackend.OPENVINO])
        report = MagicMock()

        _run(TrainingJobSpec(policy="act"), tmp_path, policy=policy, report=report)

        exports = tmp_path / "model" / EXPORTS_DIRNAME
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
        assert reload.call_args.args[1] == tmp_path / "model" / CHECKPOINT_NAME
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

    def test_both_checkpoints_are_kept_side_by_side(self, tmp_path: Path) -> None:
        """Neither file is renamed or deleted: a distilled model still ships its teacher."""
        _run(SNAPFLOW_SPEC, tmp_path, reach_snapflow_phase=True)

        assert (tmp_path / "model" / CHECKPOINT_NAME).read_text() == "flow-matching"
        assert (tmp_path / "model" / SNAPFLOW_CHECKPOINT_NAME).read_text() == "distilled"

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
        assert (tmp_path / "model" / CHECKPOINT_NAME).read_text() == "flow-matching"
        assert (tmp_path / "model" / SNAPFLOW_CHECKPOINT_NAME).is_file()

    def test_a_run_that_never_reached_the_boundary_ships_only_the_flow_matching_checkpoint(
        self, tmp_path: Path
    ) -> None:
        """No distillation happened (e.g. max_epochs was lowered on a resume), so nothing is fabricated."""
        _run(SNAPFLOW_SPEC, tmp_path, reach_snapflow_phase=False)

        assert (tmp_path / "model" / CHECKPOINT_NAME).read_text() == "flow-matching"
        assert not (tmp_path / "model" / SNAPFLOW_CHECKPOINT_NAME).exists()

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
        assert reload.call_args.args[1] == tmp_path / "model" / SNAPFLOW_CHECKPOINT_NAME

    def test_a_flow_matching_run_reloads_the_selected_checkpoint_for_export(self, tmp_path: Path) -> None:
        policy = _ExportablePolicy([ExportBackend.OPENVINO])

        with patch(f"{JOB}._load_policy_from_checkpoint") as reload:
            reload.return_value = policy
            _run(TrainingJobSpec(policy="pi05"), tmp_path, policy=policy, checkpoint_loader=reload)

        reload.assert_called_once()
        assert reload.call_args.args[1] == tmp_path / "model" / CHECKPOINT_NAME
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
