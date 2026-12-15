# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for studio CLI entry-point subcommands."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import MagicMock, patch

import pytest
import torch
from jsonargparse import ArgumentParser, Namespace

from physicalai import policies
from physicalai.cli import benchmark as benchmark_module
from physicalai.cli import export as export_module
from physicalai.cli import fit as fit_module
from physicalai.cli import predict as predict_module
from physicalai.cli import test as test_module
from physicalai.cli import validate as validate_module
from physicalai.cli._spec import SubcommandSpec  # noqa: PLC2701
from physicalai.data.lerobot import LeRobotDataModule
from physicalai.data.observation import Feature, FeatureType, NormalizationParameters
from physicalai.train import Trainer

if TYPE_CHECKING:
    from typing import Protocol

    class _CliModule(Protocol):
        def register(self) -> SubcommandSpec: ...


_SUBCOMMAND_MODULES: dict[str, _CliModule] = {
    "fit": fit_module,
    "validate": validate_module,
    "test": test_module,
    "predict": predict_module,
    "benchmark": benchmark_module,
    "export": export_module,
}


def _library_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _act_config_path() -> Path:
    return _library_root() / "configs" / "physicalai" / "act" / "pusht" / "default.yaml"


def _molmoact2_config_path(name: str) -> Path:
    return _library_root() / "configs" / "physicalai" / "molmoact2" / f"{name}.yaml"


def _libero_config_path() -> Path:
    return _library_root() / "configs" / "benchmark" / "libero.yaml"


def _pi05_snapflow_config_path() -> Path:
    return _library_root() / "configs" / "physicalai" / "pi05" / "aloha" / "snapflow_distillation.yaml"


class TestRegister:
    """ST-1 register() returns expected names and specs."""

    @pytest.mark.parametrize(("name", "module"), _SUBCOMMAND_MODULES.items())
    def test_register_returns_subcommand_spec(self, name: str, module: _CliModule) -> None:
        spec = module.register()
        assert isinstance(spec, SubcommandSpec)
        assert spec.name == name
        assert isinstance(spec.parser, ArgumentParser)
        assert spec.help


class TestHelp:
    """ST-2 parsers build and ``--help`` exits cleanly."""

    @pytest.mark.parametrize("module", _SUBCOMMAND_MODULES.values())
    def test_parser_help_exits_zero(self, module: _CliModule) -> None:
        parser = module.register().parser
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["--help"])
        assert exc.value.code == 0


class TestConfigParsing:
    """ST-3 and ST-4 config parsing parity."""

    def test_benchmark_instantiates_history_gym(self) -> None:
        """The CLI recursively constructs a history wrapper and its underlying gym."""
        from physicalai.gyms import HistoryGym, PushTGym

        parser = benchmark_module.register().parser
        cfg = parser.parse_object(
            {
                "policy": "physicalai.policies.ACT",
                "benchmark": {
                    "class_path": "physicalai.benchmark.gyms.Benchmark",
                    "init_args": {
                        "num_episodes": 1,
                        "max_steps": 2,
                        "gyms": [
                            {
                                "class_path": "physicalai.gyms.HistoryGym",
                                "init_args": {
                                    "gym": {"class_path": "physicalai.gyms.PushTGym"},
                                    "n_obs_steps": 2,
                                    "stride": 2,
                                    "keys": ["images.top"],
                                },
                            }
                        ],
                    },
                },
            },
        )
        gym = parser.instantiate(Namespace(benchmark=cfg.benchmark)).benchmark.gyms[0]
        try:
            assert isinstance(gym, HistoryGym)
            assert isinstance(gym.gym, PushTGym)
            assert gym.stride == 2
            observation, _ = gym.reset(seed=42)
            assert observation.images["top"].shape[:2] == (1, 2)
        finally:
            gym.close()

    def test_fit_parser_accepts_existing_act_config(self) -> None:
        parser = fit_module.register().parser
        cfg = parser.parse_args([f"--config={_act_config_path()}"])
        assert cfg.model.class_path == "physicalai.policies.ACT"
        assert cfg.data.class_path == "physicalai.data.lerobot.LeRobotDataModule"
        assert cfg.trainer.max_steps == 70000

    def test_fit_parser_accepts_molmoact2_libero_config(self) -> None:
        parser = fit_module.register().parser
        cfg = parser.parse_args([f"--config={_molmoact2_config_path('libero')}"])

        assert cfg.model.class_path == "physicalai.policies.MolmoAct2"
        assert cfg.model.init_args.pretrained_name_or_path == "allenai/MolmoAct2-LIBERO"
        assert cfg.model.init_args.chunk_size == 10
        assert cfg.model.init_args.n_action_steps == 10
        assert cfg.model.init_args.use_random_input_noise is True
        assert cfg.model.init_args.optimizer_lr == pytest.approx(1e-5)
        assert cfg.model.init_args.optimizer_vit_lr == pytest.approx(5e-6)
        assert cfg.model.init_args.optimizer_connector_lr == pytest.approx(5e-6)
        assert cfg.model.init_args.gradient_checkpointing is True
        assert cfg.model.init_args.freeze_vocab is True
        assert cfg.model.init_args.scheduler_decay_steps == 24_000
        assert cfg.model.init_args.setup_type == "single franka robotic arm in libero"
        assert cfg.model.init_args.control_mode == "delta end-effector pose"
        assert cfg.data.init_args.repo_id == "allenai/MolmoAct2-LIBERO-Dataset"
        assert cfg.data.init_args.val_gym is None
        assert cfg.trainer.max_steps == 10_000
        assert cfg.trainer.precision == "bf16-mixed"
        assert cfg.trainer.accumulate_grad_batches == 16
        assert cfg.trainer.limit_val_batches == 0
        checkpoint = cfg.trainer.callbacks[0]
        assert checkpoint["class_path"] == "lightning.pytorch.callbacks.ModelCheckpoint"
        assert checkpoint["init_args"]["every_n_train_steps"] == 2_000

    def test_fit_parser_accepts_molmoact2_so101_config(self) -> None:
        parser = fit_module.register().parser
        cfg = parser.parse_args([f"--config={_molmoact2_config_path('so101')}"])

        assert cfg.model.class_path == "physicalai.policies.MolmoAct2"
        assert cfg.model.init_args.pretrained_name_or_path == "allenai/MolmoAct2-SO100_101"
        assert cfg.model.init_args.chunk_size == 30
        assert cfg.model.init_args.n_action_steps == 30
        assert cfg.model.init_args.adapt_to_so101 is True
        assert cfg.model.init_args.optimizer_lr == pytest.approx(1e-5)
        assert cfg.model.init_args.optimizer_vit_lr == pytest.approx(5e-6)
        assert cfg.model.init_args.optimizer_connector_lr == pytest.approx(5e-6)
        assert cfg.model.init_args.scheduler_decay_steps == 24_000
        assert cfg.data.init_args.repo_id == "physicalai-studio/pick-and-place-multi-obj"
        assert cfg.data.init_args.revision == "9f8dfe8d39fd7b06cb379f58d8e94a81045b81eb"
        assert cfg.trainer.max_epochs == 8
        assert cfg.trainer.val_check_interval == 2000

    def test_benchmark_parser_accepts_existing_libero_config(self) -> None:
        parser = benchmark_module.register().parser
        cfg = parser.parse_args(
            [
                f"--config={_libero_config_path()}",
                "--policy=physicalai.policies.ACT",
            ],
        )
        assert cfg.benchmark.class_path == "physicalai.benchmark.gyms.LiberoBenchmark"
        assert cfg.output_dir == "./results/benchmark/libero_10"


class TestDispatch:
    """ST-5 and ST-6 dispatch behavior."""

    def test_fit_dispatch_calls_trainer_fit(self) -> None:
        parser = fit_module.register().parser
        cfg = parser.parse_args([f"--config={_act_config_path()}"])
        trainer = MagicMock()
        model = object()
        datamodule = object()

        with patch.object(
            parser,
            "instantiate",
            return_value=MagicMock(trainer=trainer, model=model, data=datamodule),
        ):
            exit_code = fit_module.run(cast(ArgumentParser, parser), cast(Namespace, cfg))

        assert exit_code == 0
        trainer.fit.assert_called_once_with(model=model, datamodule=datamodule)

    def test_fit_dispatch_forwards_ckpt_path(self) -> None:
        """``--fit.ckpt_path`` must reach ``Trainer.fit``, not be silently dropped."""
        parser = fit_module.register().parser
        cfg = parser.parse_args([f"--config={_act_config_path()}", "--fit.ckpt_path=/tmp/phase1.ckpt"])
        trainer = MagicMock()
        model = object()
        datamodule = object()

        with patch.object(
            parser,
            "instantiate",
            return_value=Namespace(
                trainer=trainer,
                model=model,
                data=datamodule,
                fit=Namespace(ckpt_path="/tmp/phase1.ckpt", weights_only=None),
            ),
        ):
            exit_code = fit_module.run(cast(ArgumentParser, parser), cast(Namespace, cfg))

        assert exit_code == 0
        # weights_only is None (unset) and must not shadow the Trainer default.
        trainer.fit.assert_called_once_with(model=model, datamodule=datamodule, ckpt_path="/tmp/phase1.ckpt")

    def test_validate_dispatch_forwards_ckpt_path(self) -> None:
        parser = validate_module.register().parser
        cfg = parser.parse_args([f"--config={_act_config_path()}"])
        trainer = MagicMock()

        with patch.object(
            parser,
            "instantiate",
            return_value=Namespace(
                trainer=trainer,
                model=object(),
                data=object(),
                validate=Namespace(ckpt_path="/tmp/best.ckpt", verbose=None, weights_only=None),
            ),
        ):
            exit_code = validate_module.run(cast(ArgumentParser, parser), cast(Namespace, cfg))

        assert exit_code == 0
        assert trainer.validate.call_args.kwargs["ckpt_path"] == "/tmp/best.ckpt"

    @pytest.mark.parametrize(
        ("method", "policy_name"),
        [
            ("fit", "Pi05"),
            ("validate", "SmolVLA"),
            ("test", "MolmoAct2"),
            ("predict", "XR0"),
        ],
    )
    def test_dispatch_restores_checkpoint_hparams_without_loading_base(
        self,
        tmp_path: Path,
        method: str,
        policy_name: str,
    ) -> None:
        """Use saved hparams while preserving explicit overrides and lazy model init."""
        policy_class = getattr(policies, policy_name)
        checkpoint = tmp_path / "policy.ckpt"
        hparams: dict[str, object] = {
            "chunk_size": 17,
            "n_action_steps": 17,
            "optimizer_lr": 3e-5,
            "dataset_stats": {"action": {"mean": [0.0], "std": [1.0], "shape": (1,)}},
        }
        if policy_name in {"XR0", "MolmoAct2"}:
            hparams["input_features"] = [Feature(name="state", shape=(1,), ftype=FeatureType.STATE)]
            hparams["output_features"] = [
                Feature(
                    name="action",
                    shape=(1,),
                    ftype=FeatureType.ACTION,
                    normalization_data=NormalizationParameters(mean=0.0),
                ),
            ]
        torch.save({"hyper_parameters": hparams}, checkpoint)

        spec = _SUBCOMMAND_MODULES[method].register()
        parser = spec.parser
        model_init_args: dict[str, object] = {"optimizer_lr": 7e-6}
        if policy_name == "MolmoAct2":
            model_init_args["norm_tag"] = "libero"
        cfg = parser.parse_object(
            {
                "model": {
                    "class_path": f"physicalai.policies.{policy_name}",
                    "init_args": model_init_args,
                },
                "data": {
                    "class_path": "physicalai.data.lerobot.LeRobotDataModule",
                    "init_args": {"repo_id": "lerobot/pusht"},
                },
                "trainer": {"accelerator": "cpu", "logger": False},
                method: {"ckpt_path": str(checkpoint)},
            },
        )
        loader = (
            patch("physicalai.policies.xr0.policy.resolve_pretrained_path")
            if policy_name == "XR0"
            else patch.object(policy_class, "_from_hf")
        )
        init_method = {
            "MolmoAct2": "initialize_model",
            "SmolVLA": "_load_pretrained_weights",
            "Pi05": "_load_pretrained_weights",
        }.get(
            policy_name,
            "_initialize_model",
        )
        with (
            loader as load_base,
            patch.object(policy_class, init_method) as init_model,
            patch.object(LeRobotDataModule, "__init__", return_value=None),
            patch.object(Trainer, method) as trainer_method,
        ):
            load_base.side_effect = AssertionError("Unexpected attempt to load the pretrained base")
            assert spec.dispatch(parser, cfg) == 0

        load_base.assert_not_called()
        init_model.assert_not_called()
        trainer_method.assert_called_once()
        kwargs = trainer_method.call_args.kwargs
        assert kwargs["ckpt_path"] == str(checkpoint)
        model = kwargs["model"]
<<<<<<< HEAD
        chunk_size = model.chunk_size if policy_name == "MolmoAct2" else model.config.chunk_size
        optimizer_lr = (
            model.optimizer_lr if policy_name in {"MolmoAct2", "SmolVLA", "Pi05"} else model.config.optimizer_lr
        )
=======
        chunk_size = model.chunk_size if policy_name in {"MolmoAct2", "SmolVLA"} else model.config.chunk_size
        optimizer_lr = model.optimizer_lr if policy_name in {"MolmoAct2", "SmolVLA"} else model.config.optimizer_lr
>>>>>>> vs/ref/new_policy_design_svla
        assert chunk_size == hparams["chunk_size"]
        assert optimizer_lr == pytest.approx(7e-6)
        if policy_name in {"SmolVLA", "Pi05"}:
            assert model.model is None

    @pytest.mark.parametrize("method", ["fit", "validate"])
    def test_dispatch_restores_act_policy_config(self, tmp_path: Path, method: str) -> None:
        """Rebuild ACT from its saved config, letting explicit arguments override it."""
        from dataclasses import replace

        from physicalai.policies.act import ACT, ACTConfig
        from physicalai.policies.act.policy import _model_contract  # noqa: PLC2701

        saved = ACTConfig(
            input_features=[
                Feature(
                    name="top",
                    ftype=FeatureType.VISUAL,
                    shape=(3, 64, 64),
                    normalization_data=NormalizationParameters(mean=[0.5] * 3, std=[0.5] * 3),
                ),
                Feature(
                    name="state",
                    ftype=FeatureType.STATE,
                    shape=(2,),
                    normalization_data=NormalizationParameters(mean=[0.0] * 2, std=[1.0] * 2),
                ),
            ],
            output_features=[
                Feature(
                    name="action",
                    ftype=FeatureType.ACTION,
                    shape=(2,),
                    normalization_data=NormalizationParameters(mean=[0.0] * 2, std=[1.0] * 2),
                ),
            ],
            chunk_size=4,
            n_action_steps=2,
            image_size=(64, 64),
            dim_model=32,
            n_heads=4,
            dim_feedforward=64,
            n_encoder_layers=1,
            n_vae_encoder_layers=1,
            pretrained_backbone_weights=None,
            use_imagenet_stats=False,
        )
        policy = ACT.from_config(saved, optimizer_weight_decay=3e-3)
        checkpoint_data: dict[str, object] = {"hyper_parameters": dict(policy.hparams)}
        policy.on_save_checkpoint(checkpoint_data)
        checkpoint = tmp_path / "act.ckpt"
        torch.save(checkpoint_data, checkpoint)

        spec = _SUBCOMMAND_MODULES[method].register()
        cfg = spec.parser.parse_object(
            {
                "model": {
                    "class_path": "physicalai.policies.ACT",
                    "init_args": {"optimizer_lr": 7e-6, "n_action_steps": 3},
                },
                "data": {
                    "class_path": "physicalai.data.lerobot.LeRobotDataModule",
                    "init_args": {"repo_id": "lerobot/pusht"},
                },
                "trainer": {"accelerator": "cpu", "logger": False},
                method: {"ckpt_path": str(checkpoint)},
            },
        )
        with (
            patch.object(LeRobotDataModule, "__init__", return_value=None),
            patch.object(Trainer, method) as trainer_method,
        ):
            assert spec.dispatch(spec.parser, cfg) == 0

        model = trainer_method.call_args.kwargs["model"]
        assert model.model is not None
        assert model.config.n_action_steps == 3
        assert _model_contract(model.config) == _model_contract(replace(saved, n_action_steps=3))
        assert model.optimizer_lr == pytest.approx(7e-6)
        assert model.optimizer_weight_decay == pytest.approx(3e-3)

    def test_dispatch_restores_complete_smolvla_policy_config(self, tmp_path: Path) -> None:
        from physicalai.cli._dispatch import _instantiate_checkpoint_policy
        from physicalai.policies.smolvla import SmolVLA, SmolVLAConfig

        saved = SmolVLAConfig(adapt_to_pi_aloha=True)
        checkpoint = tmp_path / "smolvla.ckpt"
        torch.save(
            {
                "policy_config_version": 1,
                "policy_config": saved.to_dict(),
                "hyper_parameters": {},
            },
            checkpoint,
        )
        restored = object()

        with (
            patch.object(SmolVLA, "from_config", return_value=restored) as from_config,
            patch.object(SmolVLA, "__init__", return_value=None),
        ):
            policy = _instantiate_checkpoint_policy(checkpoint, SmolVLA)

        assert policy is restored
        from_config.assert_called_once()
        assert from_config.call_args.args[0].adapt_to_pi_aloha is True

    def test_fit_dispatch_weights_from_warm_starts_without_resuming(self) -> None:
        """``--weights_from`` must load weights only, replaying --model init_args as overrides."""
        parser = fit_module.register().parser
        cfg = parser.parse_args(
            [
                f"--config={_act_config_path()}",
                "--weights_from=/tmp/phase1.ckpt",
            ],
        )
        trainer = MagicMock()
        datamodule = object()

        class _FakePolicy:
            last_call: tuple[str, dict[str, object]] | None = None

            @classmethod
            def load_from_checkpoint(cls, checkpoint_path: str, **kwargs: object) -> _FakePolicy:
                cls.last_call = (checkpoint_path, kwargs)
                return cls()

        discarded_model = _FakePolicy()

        with patch.object(
            parser,
            "instantiate",
            return_value=Namespace(trainer=trainer, model=discarded_model, data=datamodule),
        ):
            exit_code = fit_module.run(cast(ArgumentParser, parser), cast(Namespace, cfg))

        assert exit_code == 0
        assert _FakePolicy.last_call is not None
        ckpt_path, init_args = _FakePolicy.last_call
        assert ckpt_path == "/tmp/phase1.ckpt"
        assert init_args["map_location"] == "cpu"
        # The model's own class_path/init_args from --config are replayed as overrides.
        assert "chunk_size" in init_args
        warm_started_model = trainer.fit.call_args.kwargs["model"]
        assert isinstance(warm_started_model, _FakePolicy)
        assert warm_started_model is not discarded_model

    def test_fit_dispatch_weights_from_strips_pretrained_path_and_unset_dataset_stats(self) -> None:
        """``--weights_from`` must not shadow the checkpoint's own weights/dataset stats.

        ``dataset_stats`` is filled in by jsonargparse with its class default (``None``)
        when a config omits it, and ``pretrained_name_or_path`` with the base repo.
        Passing either through to ``load_from_checkpoint`` would overwrite the
        checkpoint's saved pretrained path / dataset stats and, for ``dataset_stats``,
        prevent the policy from being built eagerly (regression: see
        ``docs/how-to/training/snapflow_distillation.md``).
        """
        parser = fit_module.register().parser
        cfg = parser.parse_args(
            [
                f"--config={_pi05_snapflow_config_path()}",
                "--weights_from=/tmp/phase1.ckpt",
            ],
        )
        assert cfg.model.init_args.pretrained_name_or_path == "lerobot/pi05_base"
        trainer = MagicMock()
        datamodule = object()

        class _FakePolicy:
            last_call: tuple[str, dict[str, object]] | None = None

            @classmethod
            def load_from_checkpoint(cls, checkpoint_path: str, **kwargs: object) -> _FakePolicy:
                cls.last_call = (checkpoint_path, kwargs)
                return cls()

        with patch.object(
            parser,
            "instantiate",
            return_value=Namespace(trainer=trainer, model=_FakePolicy(), data=datamodule),
        ) as instantiate:
            exit_code = fit_module.run(cast(ArgumentParser, parser), cast(Namespace, cfg))

        assert exit_code == 0
        # The discarded model must not load the pretrained base the checkpoint replaces.
        assert instantiate.call_args.args[0].model.init_args.pretrained_name_or_path is None
        assert _FakePolicy.last_call is not None
        _, init_args = _FakePolicy.last_call
        assert "pretrained_name_or_path" not in init_args
        assert "dataset_stats" not in init_args
        # Real config overrides for the phase-2 handoff must still come through.
        assert init_args["train_expert_only"] is True
        assert init_args["snapflow_enabled"] is True
        assert init_args["compile_model"] is True

    def test_fit_dispatch_without_weights_from_uses_instantiated_model(self) -> None:
        """Without ``--weights_from``, the normally instantiated model must be used untouched."""
        parser = fit_module.register().parser
        cfg = parser.parse_args([f"--config={_act_config_path()}"])
        trainer = MagicMock()
        model = object()
        datamodule = object()

        with patch.object(
            parser,
            "instantiate",
            return_value=Namespace(trainer=trainer, model=model, data=datamodule),
        ):
            exit_code = fit_module.run(cast(ArgumentParser, parser), cast(Namespace, cfg))

        assert exit_code == 0
        trainer.fit.assert_called_once_with(model=model, datamodule=datamodule)

    def test_benchmark_dispatch_calls_benchmark_evaluate(self, tmp_path: Path) -> None:
        parser = benchmark_module.register().parser
        cfg = parser.parse_args(
            [
                f"--config={_libero_config_path()}",
                "--policy=physicalai.policies.ACT",
                f"--output_dir={tmp_path}",
            ],
        )
        fake_policy = object()
        fake_results = MagicMock()
        fake_results.summary.return_value = "summary"
        fake_benchmark = MagicMock()
        fake_benchmark.evaluate.return_value = fake_results
        fake_benchmark.gyms = [MagicMock(), MagicMock()]

        with (
            patch.object(parser, "instantiate", return_value=MagicMock(benchmark=fake_benchmark)),
            patch("physicalai.cli.benchmark.load_policy", return_value=(fake_policy, "cpu")),
            patch("builtins.print"),
        ):
            exit_code = benchmark_module.run(cast(ArgumentParser, parser), cast(Namespace, cfg))

        assert exit_code == 0
        fake_benchmark.evaluate.assert_called_once_with(policy=fake_policy)
        fake_results.to_json.assert_called_once_with(tmp_path / "results.json")
        fake_results.to_csv.assert_called_once_with(tmp_path / "results.csv")
        for gym in fake_benchmark.gyms:
            gym.close.assert_called_once_with()

    def test_export_dispatch_calls_policy_export(self) -> None:
        parser = export_module.register().parser
        cfg = parser.parse_args(
            [
                "--policy=physicalai.policies.ACT",
                "--ckpt_path=checkpoints/best.ckpt",
                "--backend=openvino",
                "--output_dir=exports/act",
            ],
        )
        fake_policy = MagicMock()

        with patch("physicalai.cli.export.load_policy", return_value=(fake_policy, "cpu")):
            exit_code = export_module.run(cast(ArgumentParser, parser), cast(Namespace, cfg))

        assert exit_code == 0
        fake_policy.export.assert_called_once_with("exports/act", backend="openvino")
