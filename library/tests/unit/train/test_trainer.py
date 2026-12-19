import logging

import pytest
from lightning.pytorch.callbacks import BatchSizeFinder
from lightning.pytorch.plugins import MixedPrecision, Precision
from physicalai.devices.xpu.strategy import SingleXPUStrategy
from physicalai.train.trainer import Trainer
from physicalai.train.utils import configure_xpu_precision


class TestTrainer:
    """Tests for physicalai.train.Trainer (Lightning Trainer subclass)."""

    @pytest.mark.parametrize("precision", ["bf16-mixed", "16-mixed"])
    def test_xpu_mixed_precision_uses_xpu_plugin(self, precision, monkeypatch):
        """XPU AMP targets XPU and uses the generic scaler for fp16."""
        scaler = object()
        monkeypatch.setattr("torch.amp.GradScaler", lambda device: scaler)

        plugin_precision, plugins = configure_xpu_precision("xpu", precision, None)

        assert plugin_precision is None
        assert len(plugins) == 1
        assert isinstance(plugins[0], MixedPrecision)
        assert plugins[0].device == "xpu"
        assert plugins[0].scaler is (scaler if precision == "16-mixed" else None)

    def test_xpu_preserves_explicit_precision_plugin(self):
        """An explicit precision plugin remains authoritative."""
        plugin = Precision()

        precision, plugins = configure_xpu_precision("xpu", "bf16-mixed", [plugin])

        assert precision == "bf16-mixed"
        assert plugins == [plugin]

    def test_non_xpu_precision_is_unchanged(self):
        """CUDA and CPU precision selection stays with Lightning."""
        plugins = object()

        assert configure_xpu_precision("cuda", "bf16-mixed", plugins) == ("bf16-mixed", plugins)

    def test_trainer_is_lightning_subclass(self):
        """Verify Trainer is a subclass of Lightning Trainer."""
        import lightning

        assert issubclass(Trainer, lightning.Trainer)

    def test_trainer_defaults(self):
        """Verify physicalai-specific defaults are set."""
        trainer = Trainer(accelerator="cpu", logger=False, enable_checkpointing=False)

        # physicalai default: num_sanity_val_steps=0 (instead of Lightning's 2)
        assert trainer.num_sanity_val_steps == 0

    def test_tf32_enabled_by_default(self, monkeypatch):
        """Verify TF32 matmuls are enabled unless disabled explicitly."""
        import torch

        previous = torch.get_float32_matmul_precision()
        monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
        try:
            torch.set_float32_matmul_precision("highest")
            Trainer(accelerator="cpu", logger=False, enable_checkpointing=False)
            assert torch.get_float32_matmul_precision() == "high"
            assert torch.backends.cudnn.allow_tf32

            Trainer(accelerator="cpu", logger=False, enable_checkpointing=False, allow_tf32=False)
            assert torch.get_float32_matmul_precision() == "highest"
            assert not torch.backends.cudnn.allow_tf32
        finally:
            torch.set_float32_matmul_precision(previous)

    def test_tf32_opt_out_after_compiled_policy(self, monkeypatch):
        """Keep matmul precision readable after a compiled policy enables TF32."""
        import torch

        previous = torch.get_float32_matmul_precision()
        monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", True)
        try:
            torch.set_float32_matmul_precision("high")  # Used by compile_model=True policies.
            Trainer(accelerator="cpu", logger=False, enable_checkpointing=False, allow_tf32=False)
            assert torch.get_float32_matmul_precision() == "highest"
            assert not torch.backends.cudnn.allow_tf32
        finally:
            torch.set_float32_matmul_precision(previous)

    def test_logs_selected_cpu_device(self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
        """Report CPU selection even when an Intel GPU is available."""
        monkeypatch.setattr("torch.xpu.is_available", lambda: True)

        with caplog.at_level(logging.INFO):
            Trainer(accelerator="cpu", logger=False, enable_checkpointing=False)

        assert "Training device: cpu" in caplog.text
        assert "Training uses an Intel GPU" not in caplog.text

    @pytest.mark.parametrize("device_index", [0, 1])
    def test_logs_selected_xpu_device(
        self, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, device_index: int
    ) -> None:
        """Clarify Lightning's CUDA/MPS-only availability log for Intel GPU training."""
        monkeypatch.setattr("torch.xpu.is_available", lambda: True)
        monkeypatch.setattr("torch.xpu.device_count", lambda: 2)
        monkeypatch.setattr("lightning.pytorch.accelerators.CUDAAccelerator.is_available", lambda: False)
        monkeypatch.setattr("lightning.pytorch.accelerators.MPSAccelerator.is_available", lambda: False)

        with caplog.at_level(logging.INFO):
            Trainer(
                accelerator="xpu",
                strategy=SingleXPUStrategy(device=f"xpu:{device_index}"),
                devices=[device_index],
                logger=False,
                enable_checkpointing=False,
            )

        assert f"Training device: xpu:{device_index}" in caplog.text
        assert "GPU available: False, used: False" in caplog.text
        assert "Training uses an Intel GPU (XPU)" in caplog.text
        assert "'GPU available' message only checks CUDA/MPS, not XPU" in caplog.text

    def test_policy_dataset_interaction_callback_injected(self):
        """Verify PolicyDatasetInteraction callback is automatically added."""
        from physicalai.train.callbacks import PolicyDatasetInteraction

        trainer = Trainer(accelerator="cpu", logger=False, enable_checkpointing=False)

        # Check that PolicyDatasetInteraction callback was auto-injected
        callback_types = [type(cb) for cb in trainer.callbacks]
        assert PolicyDatasetInteraction in callback_types

    def test_learning_rate_monitor_callback_injected(self, tmp_path):
        """Verify LearningRateMonitor callback is automatically added with per-step logging."""
        from lightning.pytorch.callbacks import LearningRateMonitor

        trainer = Trainer(accelerator="cpu", default_root_dir=str(tmp_path), enable_checkpointing=False)

        monitors = [cb for cb in trainer.callbacks if isinstance(cb, LearningRateMonitor)]
        assert len(monitors) == 1
        assert monitors[0].logging_interval == "step"

    def test_dataset_configuration_precedes_user_callbacks(self):
        """Dataset windows must be configured before progress can request loaders."""
        from lightning.pytorch.callbacks import Callback
        from physicalai.train.callbacks import PolicyDatasetInteraction, ProgressReportingCallback

        progress = ProgressReportingCallback(report=lambda *_args: None, should_stop=lambda: False)
        other = Callback()
        trainer = Trainer(
            accelerator="cpu",
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            callbacks=[progress, other],
        )

        assert isinstance(trainer.callbacks[0], PolicyDatasetInteraction)
        assert trainer.callbacks[1:] == [progress, other]

    def test_learning_rate_monitor_skipped_without_logger(self):
        """Verify LearningRateMonitor is not injected when logging is disabled."""
        from lightning.pytorch.callbacks import LearningRateMonitor

        trainer = Trainer(accelerator="cpu", logger=False, enable_checkpointing=False)

        assert not any(isinstance(cb, LearningRateMonitor) for cb in trainer.callbacks)

    def test_user_learning_rate_monitor_not_duplicated(self, tmp_path):
        """Verify a user-provided LearningRateMonitor is used instead of injecting another."""
        from lightning.pytorch.callbacks import LearningRateMonitor

        user_monitor = LearningRateMonitor(logging_interval="epoch")
        trainer = Trainer(
            accelerator="cpu",
            default_root_dir=str(tmp_path),
            enable_checkpointing=False,
            callbacks=[user_monitor],
        )

        monitors = [cb for cb in trainer.callbacks if isinstance(cb, LearningRateMonitor)]
        assert monitors == [user_monitor]

    def test_user_callbacks_preserved(self):
        """Verify user callbacks are preserved alongside auto-injected callback."""
        from lightning.pytorch.callbacks import EarlyStopping
        from physicalai.train.callbacks import PolicyDatasetInteraction

        user_callback = EarlyStopping(monitor="val_loss")
        trainer = Trainer(
            accelerator="cpu",
            logger=False,
            enable_checkpointing=False,
            callbacks=[user_callback],
        )

        # Both user callback and auto-injected callback should be present
        callback_types = [type(cb) for cb in trainer.callbacks]
        assert EarlyStopping in callback_types
        assert PolicyDatasetInteraction in callback_types

    def test_callback_specs_from_config_are_instantiated(self):
        """Verify callback dict specs are instantiated before Lightning receives them."""
        from lightning.pytorch.callbacks import EarlyStopping

        trainer = Trainer(
            accelerator="cpu",
            logger=False,
            enable_checkpointing=False,
            callbacks=[
                {
                    "class_path": "lightning.pytorch.callbacks.EarlyStopping",
                    "init_args": {"monitor": "val/loss", "patience": 2},
                }
            ],
        )

        assert any(isinstance(cb, EarlyStopping) for cb in trainer.callbacks)


class TestTensorBoardLogging:
    """Tests that TensorBoard logging works end to end."""

    def test_experiment_name_creates_tensorboard_logger(self, tmp_path):
        """Verify experiment_name auto-creates a TensorBoardLogger rooted at default_root_dir."""
        pytest.importorskip("tensorboard")
        from lightning.pytorch.loggers import TensorBoardLogger

        trainer = Trainer(
            accelerator="cpu",
            default_root_dir=str(tmp_path),
            experiment_name="pusht_act",
            enable_checkpointing=False,
        )

        assert isinstance(trainer.logger, TensorBoardLogger)
        assert trainer.logger.name == "pusht_act"
        assert trainer.logger.save_dir == str(tmp_path)


class TestAutoScaleBatchSize:
    """Tests for the auto_scale_batch_size feature."""

    def _has_batch_size_finder(self, trainer: Trainer) -> bool:
        return any(isinstance(cb, BatchSizeFinder) for cb in trainer.callbacks)

    def _get_batch_size_finder(self, trainer: Trainer) -> BatchSizeFinder:
        for cb in trainer.callbacks:
            if isinstance(cb, BatchSizeFinder):
                return cb
        raise AssertionError("BatchSizeFinder not found in callbacks")

    def test_disabled_by_default(self):
        trainer = Trainer(accelerator="cpu", logger=False, enable_checkpointing=False)
        assert not self._has_batch_size_finder(trainer)

    def test_enabled_adds_callback(self):
        trainer = Trainer(accelerator="cpu", logger=False, enable_checkpointing=False, auto_scale_batch_size=True)
        assert self._has_batch_size_finder(trainer)

    def test_uses_power_mode(self):
        trainer = Trainer(accelerator="cpu", logger=False, enable_checkpointing=False, auto_scale_batch_size=True)
        finder = self._get_batch_size_finder(trainer)
        assert finder._mode == "power"

    def test_disabled_no_callback(self):
        trainer = Trainer(accelerator="cpu", logger=False, enable_checkpointing=False, auto_scale_batch_size=False)
        assert not self._has_batch_size_finder(trainer)
