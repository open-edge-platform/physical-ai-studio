# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import copy
import tempfile
from dataclasses import replace
from inspect import signature
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
import pytest
import torch
import numpy as np
import lightning

from physicalai.data import Dataset, Feature, FeatureType, NormalizationParameters, Observation
from physicalai.data.observation import IMAGES
from physicalai.inference.preprocessors.resize import ResizePreprocessor
from physicalai.policies import ACT, ACTConfig
from physicalai.policies.act.model import ACT as ACTModel
from physicalai.policies.act.preprocessor import ACTPreprocessor


def _act_from_features(stats: dict[str, Any], **kwargs: Any) -> ACT:
    """Construct test policies using explicit feature metadata."""
    features = [
        Feature(
            name=stat["name"], ftype=FeatureType(stat["type"]), shape=tuple(stat["shape"]),
            normalization_data=NormalizationParameters(mean=stat["mean"], std=stat["std"]),
        )
        for stat in stats.values()
    ]
    return ACT(
        [feature for feature in features if feature.ftype is not FeatureType.ACTION],
        [feature for feature in features if feature.ftype is FeatureType.ACTION],
        **kwargs,
    )

_STATS_64 = {
    "image": {"mean": [0.0] * 3, "std": [1.0] * 3, "type": "VISUAL", "name": "image", "shape": (3, 64, 64)},
    "state": {"mean": [0.0] * 3, "std": [1.0] * 3, "type": "STATE", "name": "state", "shape": (3,)},
    "action": {"mean": [0.0] * 3, "std": [1.0] * 3, "type": "ACTION", "name": "action", "shape": (3,)},
}


class TestACTolicy:
    """Tests for ACTPolicy and ACTModel."""

    @pytest.fixture
    def policy(self):
        policy = _act_from_features({"image": {"mean": [0.0]*3, "std": [1.0]*3, "type": "VISUAL", "name": "image", "shape": (3, 64, 64)},
                                    "state": {"mean": [0.0]*3, "std": [1.0]*3, "type": "STATE", "name": "state", "shape": (3,)},
                                    "action": {"mean": [0.0]*3, "std": [1.0]*3, "type": "ACTION", "name": "action", "shape": (3,)}},)
        return policy

    @pytest.fixture
    def batch(self):
        bs = 2
        return Observation(
            images=torch.randn(bs, 3, 64, 64),
            state=torch.randn(bs, 3),
            action=torch.randn(bs, 100, 3),  # 'bs' samples, 3 features, 100 action steps
            extra={"action_is_pad": torch.zeros(bs, 100, dtype=torch.bool)}
        )

    def test_initialization(self, policy):
        """Check model and action shape."""
        assert isinstance(policy.model, ACTModel)
        assert policy.model._input_normalizer is not None
        assert policy.model._output_denormalizer is not None

    def test_forward_training_and_eval(self, policy, batch):
        """Forward pass works in training and eval modes."""
        # Training
        policy.model.train()
        loss, loss_dict = policy.model(copy.deepcopy(batch).to_dict())
        assert isinstance(loss, torch.Tensor)
        assert loss >= 0
        assert loss_dict["kld_loss"] >= 0

        # Evaluation
        policy.model.eval()
        actions = policy.model(batch.to_dict())
        assert isinstance(actions, torch.Tensor)
        assert actions.shape == batch.action.shape

    def test_training_step(self, policy, batch):
        policy.model.train()
        loss = policy.training_step(batch, 0)

        assert "loss" in loss
        assert loss["loss"] >= 0

    def test_training_step_call(self, policy, batch):
        policy.model.train()

        with patch.object(policy, "forward", wraps=policy.forward) as mock_forward:
            policy.training_step(batch, 0)
            mock_forward.assert_called_once()

    def test_predict_action_chunk_with_explain(self, policy, batch):
        """Test predict_action_chunk_with_explain method."""
        policy.model.eval()
        actions, explain = policy.model.predict_action_chunk_with_explain(batch.to_dict())

        assert isinstance(actions, torch.Tensor)
        assert actions.shape == batch.action.shape
        assert isinstance(explain, torch.Tensor)
        assert explain.shape[0] == batch.action.shape[0]
        assert explain.shape[1] == 1
        assert explain.shape[2] > 1
        assert explain.shape[3] > 1

    def test_select_action(self, policy, batch):
        """Test select_action returns a single action (uses action queue)."""
        policy.eval()
        actions = policy.select_action(batch)

        assert isinstance(actions, torch.Tensor)
        assert actions.shape[0] == batch.images.shape[0]
        # select_action returns a single action, not a chunk
        assert actions.shape[1] == batch.action.shape[2]

    def test_predict_action_chunk(self, policy, batch):
        """Test predict_action_chunk returns the full action chunk."""
        policy.eval()
        actions = policy.predict_action_chunk(batch)

        assert isinstance(actions, torch.Tensor)
        assert actions.shape[0] == batch.images.shape[0]
        assert actions.shape[1] == policy.model._config.chunk_size
        assert actions.shape[2] == batch.action.shape[2]

    def test_sample_input(self, policy):
        """Test sample_input generation."""
        sample_input = policy.sample_input

        assert isinstance(sample_input, dict)
        assert "state" in sample_input
        assert "images" in sample_input

    def test_save_hyperparameters_ignores_compile_model(self):
        """Test compile_model is excluded from saved hyperparameters."""
        policy = ACT(compile_model=True)
        assert "compile_model" not in policy.hparams

    def test_compile_model_wraps_inference_entrypoint(self):
        """compile_model compiles predict_action_chunk, the path inference actually takes."""
        eager = _act_from_features(_STATS_64, pretrained_backbone_weights=None)
        compiled = _act_from_features(_STATS_64, pretrained_backbone_weights=None, compile_model=True)
        assert not hasattr(vars(eager.model).get("predict_action_chunk"), "_torchdynamo_orig_callable")
        assert hasattr(vars(compiled.model).get("predict_action_chunk"), "_torchdynamo_orig_callable")

    def test_compile_model_matches_eager_output(self):
        """The compiled (channels_last) inference path reproduces the eager actions."""
        torch.manual_seed(0)
        eager = _act_from_features(_STATS_64, pretrained_backbone_weights=None, image_size=(64, 64)).eval()
        torch.manual_seed(0)
        compiled = _act_from_features(
            _STATS_64, pretrained_backbone_weights=None, image_size=(64, 64), compile_model=True
        ).eval()
        compiled.load_state_dict(eager.state_dict())
        gen = torch.Generator().manual_seed(1)
        obs = Observation(images=torch.randn(1, 3, 64, 64, generator=gen), state=torch.randn(1, 3, generator=gen))
        with torch.no_grad():
            expected = eager.predict_action_chunk(obs)
            actual = compiled.predict_action_chunk(obs)
        assert torch.allclose(actual, expected, atol=1e-4)

    @staticmethod
    def _backbone_is_channels_last(policy: ACT) -> bool:
        weight = policy.model._model.backbone.conv1.weight  # noqa: SLF001
        return weight.is_contiguous(memory_format=torch.channels_last) and not weight.is_contiguous()

    def test_compile_model_keeps_default_layout_off_xpu(self, monkeypatch):
        """A CPU model keeps the default memory format, even on a host that has an XPU."""
        monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
        policy = _act_from_features(_STATS_64, pretrained_backbone_weights=None, compile_model=True)
        assert not self._backbone_is_channels_last(policy)

    def test_compile_model_uses_channels_last_on_xpu(self, monkeypatch):
        from physicalai.policies.act.model import ACT as ACTModel  # noqa: N811, PLC0415

        monkeypatch.setattr(ACTModel, "_execution_device_type", lambda _self: "xpu")
        policy = _act_from_features(_STATS_64, pretrained_backbone_weights=None, compile_model=True)
        assert self._backbone_is_channels_last(policy)

    def test_moving_between_device_types_reselects_memory_format(self, monkeypatch):
        from physicalai.policies.act.model import ACT as ACTModel  # noqa: N811, PLC0415

        device = {"type": "cpu"}
        monkeypatch.setattr(ACTModel, "_execution_device_type", lambda _self: device["type"])
        policy = _act_from_features(_STATS_64, pretrained_backbone_weights=None, compile_model=True)
        assert not self._backbone_is_channels_last(policy)

        device["type"] = "xpu"
        policy.model._apply(lambda t: t)  # noqa: SLF001
        assert self._backbone_is_channels_last(policy)

        device["type"] = "cpu"
        policy.model._apply(lambda t: t)  # noqa: SLF001
        assert not self._backbone_is_channels_last(policy)

    def test_memory_format_untouched_without_compile_model(self, monkeypatch):
        from physicalai.policies.act.model import ACT as ACTModel  # noqa: N811, PLC0415

        monkeypatch.setattr(ACTModel, "_execution_device_type", lambda _self: "xpu")
        policy = _act_from_features(_STATS_64, pretrained_backbone_weights=None)
        policy.model._apply(lambda t: t)  # noqa: SLF001
        assert not self._backbone_is_channels_last(policy)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    def test_dtype_change(self, policy, batch, dtype):
        """Test model behavior with different input dtypes."""
        eval_policy = copy.deepcopy(policy)
        eval_policy = eval_policy.to(dtype).eval()

        input_batch = copy.deepcopy(batch).to_dict()
        input_batch["images"] = input_batch["images"].to(dtype)
        input_batch["state"] = input_batch["state"].to(dtype)

        actions = eval_policy.model(input_batch)
        assert isinstance(actions, torch.Tensor)
        assert actions.dtype == dtype

    def test_load_from_checkpoint(self, policy):
        """Test checkpoint save and load preserves model config and weights."""
        # Save checkpoint manually (simulating Lightning checkpoint)
        with tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False) as f:
            checkpoint_path = f.name

        try:
            checkpoint = {"state_dict": policy.state_dict()}
            checkpoint["epoch"] = 0
            checkpoint["global_step"] = 0
            checkpoint["pytorch-lightning_version"] = lightning.__version__
            checkpoint["loops"] = {}
            checkpoint["hparams_name"] = "kwargs"
            checkpoint["hyper_parameters"] = dict(policy.hparams)
            policy.on_save_checkpoint(checkpoint)

            # nosemgrep: trailofbits.python.pickles-in-pytorch.pickles-in-pytorch
            torch.save(checkpoint, checkpoint_path)

            # Load from checkpoint
            loaded_policy = ACT.load_from_checkpoint(checkpoint_path)

            # Verify model type
            assert isinstance(loaded_policy.model, ACTModel)

            # Verify config is preserved
            assert list(loaded_policy.model.config.input_features.keys()) == list(
                policy.model.config.input_features.keys()
            )
            assert list(loaded_policy.model.config.output_features.keys()) == list(
                policy.model.config.output_features.keys()
            )
            assert loaded_policy.model.config.chunk_size == policy.model.config.chunk_size

            # Verify weights are loaded correctly
            orig_params = list(policy.model.parameters())
            loaded_params = list(loaded_policy.model.parameters())
            assert len(orig_params) == len(loaded_params)
            for orig, loaded in zip(orig_params, loaded_params, strict=True):
                assert torch.allclose(orig, loaded), "Weights should match after loading"

        finally:
            import os
            os.unlink(checkpoint_path)

    def test_load_from_exported_checkpoint(self, policy):
        """Test loading from an exported checkpoint."""
        # Export the model
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            export_path = f.name

        try:
            policy.to_torch(export_path)

            # Load from exported checkpoint
            loaded_policy = ACT.load_from_checkpoint(export_path)

            # Verify model type
            assert isinstance(loaded_policy.model, ACTModel)

            # Verify config is preserved
            assert list(loaded_policy.model.config.input_features.keys()) == list(
                policy.model.config.input_features.keys()
            )
            assert list(loaded_policy.model.config.output_features.keys()) == list(
                policy.model.config.output_features.keys()
            )
            assert loaded_policy.model.config.chunk_size == policy.model.config.chunk_size

        finally:
            import os
            os.unlink(export_path)

    def test_configure_optimizers_param_groups(self, policy):
        """Test optimizer parameter groups separation and reference defaults."""
        assert policy.optimizer_lr == 1e-5
        assert policy.optimizer_lr_backbone == 1e-5
        assert policy.optimizer_grad_clip_norm == 10.0

        opt = policy.configure_optimizers()["optimizer"]
        assert len(opt.param_groups) == 2

        # Verify parameter identity split
        backbone_param_ids = {id(p) for n, p in policy.named_parameters() if ".backbone." in n and p.requires_grad}
        other_param_ids = {id(p) for n, p in policy.named_parameters() if ".backbone." not in n and p.requires_grad}

        group0_ids = {id(p) for p in opt.param_groups[0]["params"]}
        group1_ids = {id(p) for p in opt.param_groups[1]["params"]}

        assert group0_ids == other_param_ids
        assert group1_ids == backbone_param_ids
        assert len(group1_ids) > 0
        assert len(group0_ids) > 0

        # Group 0: non-backbone parameters
        assert opt.param_groups[0]["lr"] == 1e-5
        # Group 1: backbone parameters
        assert opt.param_groups[1]["lr"] == 1e-5

        # Verify distinct custom learning rates propagate to each group
        custom_policy = ACT.from_config(
            policy.config,
            optimizer_lr=2e-5,
            optimizer_lr_backbone=5e-6,
        )
        custom_opt = custom_policy.configure_optimizers()["optimizer"]
        assert len(custom_opt.param_groups) == 2
        assert custom_opt.param_groups[0]["lr"] == 2e-5
        assert custom_opt.param_groups[1]["lr"] == 5e-6

    def test_single_camera_input_normalization(self):
        """Single-camera observations with flattened 'images.<name>' keys are normalized."""
        from physicalai.data import FeatureType

        dataset_stats = {
            "observation.images.wrist": {
                "name": "observation.images.wrist",
                "type": FeatureType.VISUAL,
                "shape": (3, 64, 64),
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            },
            "observation.state": {
                "name": "observation.state",
                "type": FeatureType.STATE,
                "shape": (3,),
                "mean": [0.0] * 3,
                "std": [1.0] * 3,
            },
            "action": {
                "name": "action",
                "type": FeatureType.ACTION,
                "shape": (3,),
                "mean": [0.0] * 3,
                "std": [1.0] * 3,
            },
        }
        policy = _act_from_features(dataset_stats)
        batch = {
            "images.wrist": torch.ones(1, 3, 64, 64),
            "state": torch.zeros(1, 3),
            "action": torch.zeros(1, 100, 3),
            "extra.action_is_pad": torch.zeros(1, 100, dtype=torch.bool),
        }
        orig_wrist = batch["images.wrist"].clone()
        normed = policy.model._input_normalizer(dict(batch))
        assert not torch.equal(normed["images.wrist"], orig_wrist)
        expected_ch0 = (1.0 - 0.485) / 0.229
        assert torch.isclose(normed["images.wrist"][0, 0, 0, 0], torch.tensor(expected_ch0), atol=1e-4)

    def test_multi_camera_input_normalization(self):
        """Multi-camera observations with flattened 'images.<name>' keys are normalized."""
        from physicalai.data import FeatureType

        dataset_stats = {
            "observation.images.wrist": {
                "name": "observation.images.wrist",
                "type": FeatureType.VISUAL,
                "shape": (3, 64, 64),
                "mean": [0.5, 0.5, 0.5],
                "std": [0.25, 0.25, 0.25],
            },
            "observation.images.overhead": {
                "name": "observation.images.overhead",
                "type": FeatureType.VISUAL,
                "shape": (3, 64, 64),
                "mean": [0.2, 0.2, 0.2],
                "std": [0.1, 0.1, 0.1],
            },
            "observation.state": {
                "name": "observation.state",
                "type": FeatureType.STATE,
                "shape": (3,),
                "mean": [0.0] * 3,
                "std": [1.0] * 3,
            },
            "action": {
                "name": "action",
                "type": FeatureType.ACTION,
                "shape": (3,),
                "mean": [0.0] * 3,
                "std": [1.0] * 3,
            },
        }
        policy = _act_from_features(dataset_stats, use_imagenet_stats=False)
        batch = {
            "images.wrist": torch.ones(1, 3, 64, 64),
            "images.overhead": torch.ones(1, 3, 64, 64),
            "state": torch.zeros(1, 3),
            "action": torch.zeros(1, 100, 3),
            "extra.action_is_pad": torch.zeros(1, 100, dtype=torch.bool),
        }
        normed = policy.model._input_normalizer(dict(batch))
        expected_wrist = (1.0 - 0.5) / 0.25
        expected_overhead = (1.0 - 0.2) / 0.1
        assert torch.isclose(normed["images.wrist"][0, 0, 0, 0], torch.tensor(expected_wrist), atol=1e-4)
        assert torch.isclose(normed["images.overhead"][0, 0, 0, 0], torch.tensor(expected_overhead), atol=1e-4)

    def test_imagenet_stats_normalization(self):
        """Visual features default to ImageNet mean and std when use_imagenet_stats is True."""
        from physicalai.data import FeatureType
        imagenet_mean = [0.485, 0.456, 0.406]
        imagenet_std = [0.229, 0.224, 0.225]

        dataset_stats = {
            "observation.images.top": {
                "name": "observation.images.top",
                "type": FeatureType.VISUAL,
                "shape": (3, 64, 64),
                "mean": [0.1, 0.2, 0.3],
                "std": [0.01, 0.02, 0.03],
            },
            "observation.state": {
                "name": "observation.state",
                "type": FeatureType.STATE,
                "shape": (3,),
                "mean": [1.0, 2.0, 3.0],
                "std": [0.5, 0.5, 0.5],
            },
            "action": {
                "name": "action",
                "type": FeatureType.ACTION,
                "shape": (3,),
                "mean": [0.0] * 3,
                "std": [1.0] * 3,
            },
        }
        policy = _act_from_features(dataset_stats)
        assert policy.config.use_imagenet_stats is True
        # Visual stats should be overridden to ImageNet values
        camera, state = policy.config.input_features
        assert camera.normalization_data.mean == imagenet_mean
        assert camera.normalization_data.std == imagenet_std
        # State stats should remain intact
        assert state.normalization_data.mean == [1.0, 2.0, 3.0]

        batch = {
            "images.top": torch.ones(1, 3, 64, 64),
            "state": torch.tensor([[1.0, 2.0, 3.0]]),
            "action": torch.zeros(1, 100, 3),
            "extra.action_is_pad": torch.zeros(1, 100, dtype=torch.bool),
        }
        normed = policy.model._input_normalizer(dict(batch))
        expected_top = (1.0 - imagenet_mean[0]) / imagenet_std[0]
        assert torch.isclose(normed["images.top"][0, 0, 0, 0], torch.tensor(expected_top), atol=1e-4)
        assert torch.allclose(normed["state"], torch.zeros(1, 3), atol=1e-4)

        # When use_imagenet_stats is False, empirical stats are preserved
        policy_empirical = _act_from_features(dataset_stats, use_imagenet_stats=False)
        assert policy_empirical.config.use_imagenet_stats is False
        assert policy_empirical.config.input_features[0].normalization_data.mean == [0.1, 0.2, 0.3]
        normed_empirical = policy_empirical.model._input_normalizer(dict(batch))
        expected_top_emp = (1.0 - 0.1) / 0.01
        assert torch.isclose(normed_empirical["images.top"][0, 0, 0, 0], torch.tensor(expected_top_emp), atol=1e-4)


_STATS = {
    "image": {"mean": [0.0] * 3, "std": [1.0] * 3, "type": "VISUAL", "name": "image", "shape": (3, 64, 64)},
    "state": {"mean": [0.0] * 3, "std": [1.0] * 3, "type": "STATE", "name": "state", "shape": (3,)},
    "action": {"mean": [0.0] * 3, "std": [1.0] * 3, "type": "ACTION", "name": "action", "shape": (3,)},
}


class TestACTMultiTask:
    """ACT conditioned on a fixed set of task prompts."""

    TASKS = ["pick", "place"]

    @pytest.fixture
    def policy(self):
        return _act_from_features(_STATS, tasks=self.TASKS, pretrained_backbone_weights=None)

    @staticmethod
    def _obs(task, bs=1):
        torch.manual_seed(0)
        return Observation(images=torch.randn(bs, 3, 64, 64), state=torch.randn(bs, 3), task=task)

    def test_single_task_is_not_conditioned(self):
        policy = _act_from_features(_STATS, tasks=["only"], pretrained_backbone_weights=None)
        assert policy.tasks == []
        assert not hasattr(policy.model._model, "encoder_task_embed")
        assert "task_index" not in [f.name for f in policy.inputs_schema]

    def test_training_step(self, policy):
        bs = 2
        batch = Observation(
            images=torch.randn(bs, 3, 64, 64),
            state=torch.randn(bs, 3),
            action=torch.randn(bs, 100, 3),
            task=["place", "pick"],
            task_index=torch.tensor([7, 7]),  # dataset indices are ignored in favour of the prompts
            extra={"action_is_pad": torch.zeros(bs, 100, dtype=torch.bool)},
        )
        policy.train()
        assert policy.training_step(batch, 0)["loss"] >= 0

    def test_task_changes_prediction(self, policy):
        policy.eval()
        pick = policy.predict_action_chunk(self._obs("pick"))
        place = policy.predict_action_chunk(self._obs("place"))
        assert pick.shape == (1, 100, 3)
        assert not torch.allclose(pick, place)

    def test_unknown_or_missing_task_raises(self, policy):
        policy.eval()
        with pytest.raises(ValueError, match="Unknown task"):
            policy.predict_action_chunk(self._obs("dance"))
        with pytest.raises(ValueError, match="pass `task`"):
            policy.predict_action_chunk(self._obs(None))

    @pytest.fixture
    def unconditioned_policy(self):
        return _act_from_features(
            _STATS, pretrained_backbone_weights=None,
            dim_model=32, n_heads=4, dim_feedforward=64, n_encoder_layers=1, n_vae_encoder_layers=1,
        )

    @pytest.fixture
    def pretrained_dir(self, unconditioned_policy, tmp_path):
        import json
        from safetensors.torch import save_file

        config = unconditioned_policy.config.to_dict()
        features = {key: {"type": stat["type"], "shape": stat["shape"]} for key, stat in _STATS.items()}
        config["output_features"] = {"action": features.pop("action")}
        config["input_features"] = features
        (tmp_path / "config.json").write_text(json.dumps(config))
        save_file(
            {f"model.{key}": value.clone() for key, value in unconditioned_policy.model._model.state_dict().items()},
            tmp_path / "model.safetensors",
        )
        return tmp_path

    @staticmethod
    def _setup(policy, tasks):
        from physicalai.data import Dataset

        dataset = MagicMock(spec=Dataset)
        dataset.tasks = tasks
        dataset.stats = _STATS
        from physicalai.policies.utils.features import features_from_stats
        from physicalai.data import FeatureType

        features = features_from_stats(_STATS)
        dataset.observation_features = {
            feature.name: feature for feature in features if feature.ftype is not FeatureType.ACTION
        }
        dataset.action_features = {
            feature.name: feature for feature in features if feature.ftype is FeatureType.ACTION
        }
        policy.trainer = MagicMock()
        policy.trainer.datamodule.train_dataset = dataset
        with patch("physicalai.policies.act.policy.reformat_dataset_to_match_policy"):
            policy.setup("fit")
        policy.configure_model()

    def test_setup_reads_tasks_from_dataset(self):
        policy = ACT(pretrained_backbone_weights=None)
        self._setup(policy, self.TASKS)
        assert policy.tasks == self.TASKS
        assert policy.hparams["tasks"] == self.TASKS
        assert policy.model._model.encoder_task_embed.num_embeddings == 2

    @pytest.mark.parametrize("tasks", [[], ["only"]])
    @pytest.mark.parametrize("eager", [False, True])
    def test_setup_respects_explicit_unconditioned_tasks(self, tasks, eager):
        policy = (
            _act_from_features(_STATS, tasks=tasks, pretrained_backbone_weights=None)
            if eager else ACT(tasks=tasks, pretrained_backbone_weights=None)
        )
        self._setup(policy, self.TASKS)
        assert policy.tasks == []
        assert policy.hparams["tasks"] == tasks
        assert not hasattr(policy.model._model, "encoder_task_embed")

    @pytest.mark.parametrize("pretrained", [False, True])
    def test_setup_conditions_eager_models_without_losing_weights(self, pretrained, pretrained_dir, unconditioned_policy):
        policy = ACT(pretrained_name_or_path=pretrained_dir) if pretrained else unconditioned_policy
        policy.to(torch.bfloat16)
        backbone = policy.model._model.backbone
        original = {key: value.clone() for key, value in policy.model.state_dict().items()}
        self._setup(policy, self.TASKS)
        assert policy.tasks == self.TASKS
        assert policy.hparams["tasks"] == self.TASKS
        assert policy.model._model.backbone is backbone
        assert policy.model._model.encoder_task_embed.weight.dtype == torch.bfloat16
        for key, value in original.items():
            actual = policy.model.state_dict()[key]
            if key == "_model.encoder_1d_feature_pos_embed.weight":
                assert actual.shape[0] == value.shape[0] + 1
                actual = actual[:-1]
            assert torch.equal(actual, value), key
        # A later setup must not remap already learned task embeddings.
        self._setup(policy, list(reversed(self.TASKS)))
        assert policy.tasks == self.TASKS
        policy.float().eval()
        assert policy.predict_action_chunk(self._obs("place")).shape == (1, 100, 3)

    def test_enabling_task_conditioning_rejects_invalid_transitions(self, unconditioned_policy):
        for n_tasks in (0, 1):
            with pytest.raises(ValueError, match="at least two tasks"):
                unconditioned_policy.model.enable_task_conditioning(n_tasks)
        unconditioned_policy.model.enable_task_conditioning(2)
        with pytest.raises(ValueError, match="unconditioned model"):
            unconditioned_policy.model.enable_task_conditioning(2)

    def test_pretrained_loading_adds_task_position_without_changing_existing_weights(self, pretrained_dir, unconditioned_policy):
        policy = ACT(pretrained_name_or_path=pretrained_dir, tasks=self.TASKS)
        actual = policy.model._model.state_dict()
        for key, value in unconditioned_policy.model._model.state_dict().items():
            loaded = actual[key]
            if key == "encoder_1d_feature_pos_embed.weight":
                assert loaded.shape[0] == value.shape[0] + 1
                loaded = loaded[:-1]
            assert torch.equal(loaded, value), key
        assert policy.model._model.encoder_task_embed.num_embeddings == 2

    def test_pretrained_config_matches_loaded_normalizers(self, tmp_path):
        import json

        from safetensors.torch import save_file

        stats = copy.deepcopy(_STATS)
        stats["image"].update(mean=[0.2, 0.3, 0.4], std=[0.5, 0.6, 0.7])
        stats["state"].update(mean=[1.0, -2.0, 3.0], std=[0.5, 1.5, 2.0])
        stats["action"].update(mean=[-1.0, 2.0, 0.5], std=[0.25, 0.75, 1.25])
        source = _act_from_features(
            stats,
            pretrained_backbone_weights=None,
            dim_model=32,
            n_heads=4,
            dim_feedforward=64,
            n_encoder_layers=1,
            n_vae_encoder_layers=1,
        ).eval()
        artifact_config = source.config.to_dict()
        input_features = {
            feature.name: {"type": feature.ftype.value, "shape": feature.shape}
            for feature in source.config.input_features
        }
        output_features = {
            feature.name: {"type": feature.ftype.value, "shape": feature.shape}
            for feature in source.config.output_features
        }
        artifact_config["input_features"] = input_features
        artifact_config["output_features"] = output_features
        (tmp_path / "config.json").write_text(json.dumps(artifact_config), encoding="utf-8")
        save_file({key: value.clone().contiguous() for key, value in source.model.state_dict().items()}, tmp_path / "model.safetensors")

        loaded = ACT(pretrained_name_or_path=tmp_path).eval()
        for loaded_features, source_features in (
            (loaded.config.input_features, source.config.input_features),
            (loaded.config.output_features, source.config.output_features),
        ):
            for loaded_feature, source_feature in zip(loaded_features, source_features, strict=True):
                assert loaded_feature.name == source_feature.name
                np.testing.assert_allclose(
                    loaded_feature.normalization_data.mean,
                    source_feature.normalization_data.mean,
                )
                np.testing.assert_allclose(
                    loaded_feature.normalization_data.std,
                    source_feature.normalization_data.std,
                )

        reconstructed = ACT.from_config(loaded.config).eval()
        reconstructed.model.load_state_dict(loaded.model.state_dict())
        observation = TestACTMultiTask._obs("pick")
        with torch.inference_mode():
            torch.testing.assert_close(
                reconstructed.predict_action_chunk(observation),
                loaded.predict_action_chunk(observation),
            )

    def test_discovered_tasks_survive_checkpoint_round_trip(self, unconditioned_policy, tmp_path):
        self._setup(unconditioned_policy, self.TASKS)
        path = tmp_path / "conditioned.pt"
        unconditioned_policy.to_torch(path)
        loaded = ACT.load_from_checkpoint(path)
        self._setup(loaded, list(reversed(self.TASKS)))
        assert loaded.tasks == self.TASKS
        unconditioned_policy.eval()
        loaded.eval()
        assert torch.equal(
            loaded.predict_action_chunk(self._obs("place")), unconditioned_policy.predict_action_chunk(self._obs("place")),
        )

    @pytest.mark.parametrize("legacy", [False, True])
    def test_restored_unconditioned_checkpoint_does_not_infer_tasks(self, unconditioned_policy, tmp_path, legacy):
        if legacy:
            del unconditioned_policy.hparams["tasks"]
        path = tmp_path / "unconditioned.pt"
        unconditioned_policy.to_torch(path)
        loaded = ACT.load_from_checkpoint(path)
        self._setup(loaded, self.TASKS)
        assert loaded.tasks == []
        assert not hasattr(loaded.model._model, "encoder_task_embed")

    def test_checkpoint_round_trip_keeps_tasks(self, policy, tmp_path):
        path = tmp_path / "act.pt"
        policy.to_torch(path)
        loaded = ACT.load_from_checkpoint(path)
        assert loaded.tasks == self.TASKS
        self._setup(loaded, list(reversed(self.TASKS)))
        assert loaded.tasks == self.TASKS
        loaded.eval()
        policy.eval()
        assert torch.allclose(loaded.predict_action_chunk(self._obs("place")), policy.predict_action_chunk(self._obs("place")))

    def test_resuming_with_reordered_dataset_tasks_keeps_checkpoint_mapping(self, policy):
        # Trainer.fit(ckpt_path=...) runs setup() on the new dataset before restoring the checkpoint.
        checkpoint = {"hyper_parameters": dict(policy.hparams), "state_dict": policy.state_dict()}
        policy.on_save_checkpoint(checkpoint)
        resumed = ACT(pretrained_backbone_weights=None)
        self._setup(resumed, list(reversed(self.TASKS)))
        resumed.on_load_checkpoint(checkpoint)
        resumed.load_state_dict(checkpoint["state_dict"])
        assert resumed.tasks == resumed.hparams["tasks"] == self.TASKS
        resumed.eval()
        policy.eval()
        assert torch.equal(resumed.predict_action_chunk(self._obs("place")), policy.predict_action_chunk(self._obs("place")))

    def test_resuming_with_different_dataset_tasks_raises(self, policy):
        resumed = ACT(pretrained_backbone_weights=None)
        self._setup(resumed, ["pick", "stack"])
        with pytest.raises(ValueError, match="Checkpoint was trained on tasks"):
            checkpoint = {"hyper_parameters": dict(policy.hparams)}
            policy.on_save_checkpoint(checkpoint)
            resumed.on_load_checkpoint(checkpoint)

    @pytest.mark.parametrize("backend", ["onnx", "openvino", "torch"])
    def test_exported_model_takes_the_task_prompt(self, policy, tmp_path, backend):
        import json

        from physicalai.inference import InferenceModel

        policy.eval()
        policy.export(tmp_path, backend)
        manifest = json.loads((tmp_path / "manifest.json").read_text())
        task_specs = [spec for spec in manifest["model"]["preprocessors"] if spec["type"] == "task_index"]
        assert [spec["tasks"] for spec in task_specs] == [self.TASKS]

        obs = self._obs("place")
        model = InferenceModel(tmp_path, backend=backend)
        place, pick = policy.predict_action_chunk(obs).numpy(), policy.predict_action_chunk(self._obs("pick")).numpy()
        for task_index in (None, torch.tensor([0])):
            obs.task_index = task_index
            # Benchmarking sends every observation field, including unset or dataset-specific task indices.
            actions = model.predict_action_chunk(obs.to_numpy().to_dict(flatten=False))
            actions = np.asarray(actions).reshape(1, 100, 3)
            # OpenVINO's CPU plugin runs at lower precision, so compare against the other task, not a tight tolerance.
            assert np.abs(actions - place).max() < 1e-2 < np.abs(actions - pick).max()
        obs.task = ["dance"]
        with pytest.raises(ValueError, match="Unknown task"):
            model.predict_action_chunk(obs.to_numpy().to_dict(flatten=False))


class TestACTConfigLifecycle:
    """Feature-based construction and self-contained checkpoint reconstruction."""

    @pytest.fixture
    def config(self) -> ACTConfig:
        return ACTConfig(
            input_features=[
                Feature(
                    name=name,
                    ftype=FeatureType.VISUAL,
                    shape=(3, 64, 64),
                    normalization_data=NormalizationParameters(mean=[0.2] * 3, std=[0.5] * 3),
                )
                for name in ("images.wrist", "images.front")
            ]
            + [
                Feature(
                    name="state",
                    ftype=FeatureType.STATE,
                    shape=(3,),
                    normalization_data=NormalizationParameters(mean=[1.0] * 3, std=[2.0] * 3),
                )
            ],
            output_features=[
                Feature(
                    name="action",
                    ftype=FeatureType.ACTION,
                    shape=(3,),
                    normalization_data=NormalizationParameters(mean=[-1.0] * 3, std=[0.25] * 3),
                )
            ],
            tasks=["pick", "place"],
            chunk_size=4,
            n_action_steps=2,
            image_size=(64, 64),
            dim_model=32,
            n_heads=4,
            dim_feedforward=64,
            n_encoder_layers=1,
            n_vae_encoder_layers=1,
            latent_dim=8,
            pretrained_backbone_weights=None,
            use_imagenet_stats=False,
        )

    @staticmethod
    def obs() -> Observation:
        return Observation(
            images={"front": torch.ones(2, 3, 64, 64), "wrist": torch.zeros(2, 3, 64, 64)},
            state=torch.zeros(2, 3),
            task=["place", "pick"],
            action=torch.ones(2, 4, 3),
            extra={"action_is_pad": torch.zeros(2, 4, dtype=torch.bool)},
        )

    def test_config_round_trip(self, config: ACTConfig) -> None:
        restored = ACTConfig.from_dict(config.to_dict())
        assert restored == config
        assert [feature.name for feature in restored.input_features] == ["images.wrist", "images.front", "state"]
        assert "optimizer_lr" not in config.to_dict()
        assert "compile_model" not in config.to_dict()
        assert ACT.from_config(restored).config == config

    def test_from_config_keeps_resolved_rgb_stats_with_imagenet_flag(self, config: ACTConfig) -> None:
        config = replace(config, use_imagenet_stats=True)
        assert ACT.from_config(config).config == config

    def test_imagenet_stats_are_not_shared_between_policies(self, config: ACTConfig) -> None:
        first, second = (
            ACT(config.input_features, config.output_features, pretrained_backbone_weights=None) for _ in range(2)
        )
        first.config.input_features[0].normalization_data.mean[0] = 9.0
        assert second.config.input_features[0].normalization_data.mean[0] == 0.485

    def test_constructor_does_not_expose_legacy_loading(self) -> None:
        parameters = signature(ACT).parameters
        assert list(parameters)[:2] == ["input_features", "output_features"]
        assert "dataset_stats" not in parameters
        assert "_checkpoint_restore" not in parameters
        with patch("physicalai.policies.act.policy.get_model_weights", side_effect=AssertionError("No download")):
            assert ACT().model is None

    def test_materialization_is_idempotent(self, config: ACTConfig) -> None:
        policy = ACT.from_config(config)
        model = policy.model
        parameters = tuple(policy.parameters())
        for _ in range(3):
            policy.configure_model()
        assert policy.model is model
        assert all(actual is expected for actual, expected in zip(policy.parameters(), parameters, strict=True))
        policy.config = replace(config, dim_model=64)
        with pytest.raises(ValueError, match="initialized model"):
            policy.configure_model()
        assert policy.model is model

    def test_new_checkpoint_restores_offline(self, config: ACTConfig, tmp_path: Path) -> None:
        policy = ACT.from_config(config, optimizer_lr=2e-5).eval()
        saved_config = replace(config, pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1")
        policy.config = saved_config
        policy._materialized_config = saved_config
        policy.to_torch(tmp_path)
        with (
            patch("physicalai.policies.act.policy.get_model_weights", side_effect=AssertionError("No download")),
            patch("physicalai.policies.act.policy.hf_hub_download", side_effect=AssertionError("No download")),
        ):
            restored = ACT.load_from_checkpoint(tmp_path / "act.pt").eval()
        assert restored.config == saved_config
        assert restored.optimizer_lr == 2e-5
        assert restored._action_queue.maxlen == config.n_action_steps
        assert torch.equal(restored.predict_action_chunk(self.obs()), policy.predict_action_chunk(self.obs()))

    @pytest.mark.parametrize("nested_config", [False, True])
    def test_legacy_metadata_migrates_without_changing_tensors(
        self,
        config: ACTConfig,
        nested_config: bool,
        tmp_path: Path,
    ) -> None:
        policy = ACT.from_config(config).eval()
        legacy = config.to_dict()
        legacy.pop("tasks")
        legacy.update(input_features={}, output_features={})
        stats = {
            feature.name: {
                "name": feature.name,
                "type": feature.ftype.value,
                "shape": feature.shape,
                "mean": feature.normalization_data.mean,
                "std": feature.normalization_data.std,
            }
            for feature in config.input_features + config.output_features
        }
        hparams = {"dataset_stats": stats, "tasks": config.tasks}
        hparams.update({"config": legacy} if nested_config else legacy)
        checkpoint = {
            "state_dict": policy.state_dict(),
            "hyper_parameters": hparams,
            "pytorch-lightning_version": lightning.__version__,
        }
        path = tmp_path / "legacy.ckpt"
        torch.save(checkpoint, path)
        with patch("physicalai.policies.act.policy.get_model_weights", side_effect=AssertionError("No download")):
            restored = ACT.load_from_checkpoint(path).eval()
        assert restored.config == config
        assert torch.equal(restored.predict_action_chunk(self.obs()), policy.predict_action_chunk(self.obs()))

    def test_legacy_stale_stats_sync_with_checkpoint_tensors(self, config: ACTConfig, tmp_path: Path) -> None:
        policy = ACT.from_config(config).eval()
        legacy = config.to_dict()
        legacy.pop("tasks")
        legacy.update(input_features={}, output_features={})
        # Pre-ImageNet camera stats and placeholder state/action stats, unlike the saved tensors.
        stats = {
            feature.name: {
                "name": feature.name,
                "type": feature.ftype.value,
                "shape": feature.shape,
                "mean": [0.9 if feature.ftype is FeatureType.VISUAL else 0.0] * feature.shape[0],
                "std": [1.0] * feature.shape[0],
            }
            for feature in config.input_features + config.output_features
        }
        checkpoint = {
            "state_dict": policy.state_dict(),
            "hyper_parameters": {"dataset_stats": stats, "tasks": config.tasks, "config": legacy},
            "pytorch-lightning_version": lightning.__version__,
        }
        path = tmp_path / "legacy.ckpt"
        torch.save(checkpoint, path)
        restored = ACT.load_from_checkpoint(path).eval()

        for actual, expected in zip(
            restored.config.input_features + restored.config.output_features,
            config.input_features + config.output_features,
            strict=True,
        ):
            np.testing.assert_allclose(actual.normalization_data.mean, expected.normalization_data.mean, rtol=1e-6)
            np.testing.assert_allclose(actual.normalization_data.std, expected.normalization_data.std, rtol=1e-6)
        rebuilt = ACT.from_config(restored.config).model.state_dict()
        for key, value in restored.model.state_dict().items():
            if "normalizer" in key:
                torch.testing.assert_close(rebuilt[key], value)

    def test_invalid_checkpoint_metadata_fails(self, config: ACTConfig) -> None:
        policy = ACT(pretrained_backbone_weights=None)
        with pytest.raises(TypeError, match="dataset_stats"):
            policy.on_load_checkpoint({"hyper_parameters": {"config": {}}})
        with pytest.raises(ValueError, match="policy_config_version"):
            policy.on_load_checkpoint({"policy_config": config.to_dict(), "policy_config_version": 99})
        with pytest.raises(ValueError, match="resolved input and output"):
            policy.on_load_checkpoint({"policy_config": ACTConfig().to_dict(), "policy_config_version": 1})

    def test_unresolved_config_rejected(self) -> None:
        with pytest.raises(ValueError, match="resolved input and output"):
            ACT.from_config(ACTConfig())

    def test_lazy_policy_exposes_full_target_horizon(self) -> None:
        policy = ACT(chunk_size=8, n_action_steps=2, pretrained_backbone_weights=None)
        assert policy.model is None
        with pytest.raises(RuntimeError, match="config is not initialized"):
            _ = policy.config
        assert policy.action_delta_indices == list(range(8))

    def test_export_args_follow_resolved_config(self, config: ACTConfig) -> None:
        policy = ACT(chunk_size=8, n_action_steps=1, image_size=(32, 32), pretrained_backbone_weights=None)
        lazy_args = policy.extra_export_args["onnx"]
        assert lazy_args.preprocessors_specs[1].image_resolution == (32, 32)
        assert lazy_args.postprocessors_specs[0].n_action_steps == 1

        policy.config = config
        resolved_args = policy.extra_export_args["onnx"]
        assert resolved_args.preprocessors_specs[1].image_resolution == config.image_size
        assert resolved_args.postprocessors_specs[0].n_action_steps == config.n_action_steps

    @pytest.mark.parametrize("provided", ["input", "output"])
    def test_partial_features_keep_metadata_during_setup(self, config: ACTConfig, provided: str) -> None:
        policy = ACT(
            input_features=config.input_features if provided == "input" else None,
            output_features=config.output_features if provided == "output" else None,
            pretrained_backbone_weights=None,
            use_imagenet_stats=False,
        )
        with pytest.raises(RuntimeError, match="config is not initialized"):
            _ = policy.config
        dataset = MagicMock(spec=Dataset)
        dataset.tasks = []
        dataset.observation_features = {
            feature.name: replace(feature, normalization_data=None) for feature in config.input_features
        }
        dataset.action_features = {
            feature.name: replace(feature, normalization_data=None) for feature in config.output_features
        }
        policy.trainer = MagicMock()
        policy.trainer.datamodule.train_dataset = dataset
        with patch("physicalai.policies.act.policy.reformat_dataset_to_match_policy"):
            policy.setup("fit")
        if provided == "input":
            assert policy.config.input_features == config.input_features
        else:
            assert policy.config.output_features == config.output_features

    @pytest.mark.parametrize("stage", ["fit", "validate"])
    def test_lazy_setup_resolves_config_before_materialization(self, config: ACTConfig, stage: str) -> None:
        policy = ACT(
            chunk_size=config.chunk_size,
            n_action_steps=config.n_action_steps,
            image_size=config.image_size,
            dim_model=config.dim_model,
            n_heads=config.n_heads,
            dim_feedforward=config.dim_feedforward,
            n_encoder_layers=config.n_encoder_layers,
            n_vae_encoder_layers=config.n_vae_encoder_layers,
            latent_dim=config.latent_dim,
            pretrained_backbone_weights=None,
            use_imagenet_stats=False,
        )
        dataset = MagicMock(spec=Dataset)
        dataset.tasks = config.tasks
        dataset.observation_features = {feature.name: feature for feature in config.input_features}
        dataset.action_features = {feature.name: feature for feature in config.output_features}
        policy.trainer = MagicMock()
        policy.trainer.datamodule.train_dataset = dataset
        with patch("physicalai.policies.act.policy.reformat_dataset_to_match_policy"):
            policy.setup(stage)
        assert policy.config == config
        policy.configure_model()
        model = policy.model
        assert model is not None
        with patch("physicalai.policies.act.policy.reformat_dataset_to_match_policy"):
            policy.setup(stage)
        policy.configure_model()
        assert policy.model is model

    def test_lazy_materialization_preserves_eval_mode(self, config: ACTConfig) -> None:
        policy = ACT(pretrained_backbone_weights=None).eval()
        policy.config = config
        policy.configure_model()
        assert not policy.model.training
        assert not policy._preprocessor.training

    def test_save_rejects_stale_config(self, config: ACTConfig) -> None:
        policy = ACT.from_config(config)
        policy.config = replace(config, chunk_size=8)
        with pytest.raises(ValueError, match="initialized model"):
            policy.on_save_checkpoint({})

    @pytest.mark.parametrize("mutation", ["tasks", "normalization"])
    def test_in_place_config_mutation_is_detected_before_save(self, config: ACTConfig, mutation: str) -> None:
        policy = ACT.from_config(config)
        materialized_config = policy._materialized_config
        if mutation == "tasks":
            policy.config.tasks.reverse()
        else:
            policy.config.input_features[0].normalization_data.mean[0] = 9.0
        assert policy._materialized_config == materialized_config
        with pytest.raises(ValueError, match="initialized model"):
            policy.on_save_checkpoint({})

    def test_dataset_mismatch_does_not_replace_model(self, config: ACTConfig) -> None:
        policy = ACT.from_config(config)
        model = policy.model
        dataset = MagicMock(spec=Dataset)
        dataset.observation_features = {feature.name: feature for feature in reversed(config.input_features)}
        dataset.action_features = {feature.name: feature for feature in config.output_features}
        policy.trainer = MagicMock()
        policy.trainer.datamodule.train_dataset = dataset
        with pytest.raises(ValueError, match="training dataset features"):
            policy.setup("fit")
        assert policy.model is model

    def test_lerobot_feature_names_match_dataset_adapter_names(self, config: ACTConfig) -> None:
        lerobot_names = {"images.wrist": "observation.images.wrist", "images.front": "observation.images.front"}
        lerobot_names["state"] = "observation.state"
        policy = ACT.from_config(
            replace(
                config,
                input_features=[replace(f, name=lerobot_names[f.name]) for f in config.input_features],
            ),
        )
        model = policy.model
        dataset = MagicMock(spec=Dataset)
        dataset.observation_features = {
            f.name: f for f in (replace(f, name=f.name.removeprefix("images.")) for f in config.input_features)
        }
        dataset.action_features = {f.name: f for f in config.output_features}
        policy.trainer = MagicMock()
        policy.trainer.datamodule.train_dataset = dataset
        with patch("physicalai.policies.act.policy.reformat_dataset_to_match_policy"):
            policy.setup("fit")
        assert policy.model is model

    def test_validate_setup_resolves_features_and_action_horizon(self, config: ACTConfig) -> None:
        policy = ACT(chunk_size=4, n_action_steps=2, pretrained_backbone_weights=None)
        dataset = MagicMock(spec=Dataset)
        dataset.tasks = []
        dataset.observation_features = {feature.name: feature for feature in config.input_features}
        dataset.action_features = {feature.name: feature for feature in config.output_features}
        policy.trainer = MagicMock()
        policy.trainer.datamodule.train_dataset = dataset
        with patch("physicalai.policies.act.policy.reformat_dataset_to_match_policy") as reformat:
            policy.setup("validate")
        reformat.assert_called_once_with(policy, policy.trainer.datamodule)
        assert [f.name for f in policy.config.input_features] == [f.name for f in config.input_features]
        assert [f.name for f in policy.config.output_features] == [f.name for f in config.output_features]

    def test_one_lightning_training_step(self, config: ACTConfig) -> None:
        from torch.utils.data import DataLoader

        batch = self.obs()

        class Data(lightning.LightningDataModule):
            def __init__(self) -> None:
                super().__init__()
                self.train_dataset = MagicMock(spec=Dataset)
                self.train_dataset.observation_features = {feature.name: feature for feature in config.input_features}
                self.train_dataset.action_features = {feature.name: feature for feature in config.output_features}
                self.train_dataset.tasks = config.tasks

            def train_dataloader(self) -> DataLoader:
                return DataLoader([batch], batch_size=None)

        policy = ACT(
            chunk_size=4,
            n_action_steps=2,
            image_size=(64, 64),
            dim_model=32,
            n_heads=4,
            dim_feedforward=64,
            n_encoder_layers=1,
            n_vae_encoder_layers=1,
            latent_dim=8,
            pretrained_backbone_weights=None,
            use_imagenet_stats=False,
        )
        trainer = lightning.Trainer(
            accelerator="cpu",
            devices=1,
            max_steps=1,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            limit_val_batches=0,
        )
        trainer.fit(policy, datamodule=Data())
        assert trainer.global_step == 1
        assert policy.config == config
        assert torch.isfinite(policy.predict_action_chunk(batch)).all()


class TestACTPreprocessor:
    """Tests for ACTPreprocessor."""

    @staticmethod
    def _img(b: int = 2, c: int = 3, h: int = 480, w: int = 640) -> torch.Tensor:
        return torch.rand(b, c, h, w)

    def test_default_resolution(self):
        pre = ACTPreprocessor()
        assert pre.image_resolution == (512, 512)

    def test_custom_resolution(self):
        pre = ACTPreprocessor(image_resolution=(224, 224))
        assert pre.image_resolution == (224, 224)

    def test_resize_max_pads_small_image_to_target(self):
        """Images smaller than the target are scaled up and padded to the exact target size."""
        img = self._img(h=64, w=64)
        out = ACTPreprocessor._resize_with_ar_pad(img, target_width=128, target_height=128)
        assert out.shape == (img.shape[0], img.shape[1], 128, 128)

    def test_resize_max_reduces_oversized_image(self):
        """Oversized images are downscaled and padded to the exact target size."""
        img = self._img(h=480, w=640)
        out = ACTPreprocessor._resize_with_ar_pad(img, target_width=320, target_height=240)
        assert out.shape[2] == 240
        assert out.shape[3] == 320

    def test_resize_max_preserves_aspect_ratio(self):
        """Aspect ratio of the image content is maintained, with the remainder zero-padded."""
        img = self._img(h=400, w=200)  # 2:1 height:width
        out = ACTPreprocessor._resize_with_ar_pad(img, target_width=100, target_height=100)
        # Output is exactly the target size.
        assert out.shape[2] == 100
        assert out.shape[3] == 100
        # Content scaled to 100x50 (2:1) and centred, so side columns are zero padding.
        assert torch.all(out[:, :, :, :25] == 0)
        assert torch.all(out[:, :, :, 75:] == 0)

    def test_resize_max_fits_exactly(self):
        """An image exactly at the target size is returned at the target size."""
        img = self._img(h=128, w=128)
        out = ACTPreprocessor._resize_with_ar_pad(img, target_width=128, target_height=128)
        assert out.shape[2] == 128
        assert out.shape[3] == 128

    def test_resize_max_raises_on_wrong_ndim(self):
        """Non-4D tensors raise ValueError."""
        img_3d = torch.rand(3, 64, 64)
        with pytest.raises(ValueError, match="b,c,h,w"):
            ACTPreprocessor._resize_with_ar_pad(img_3d, target_width=64, target_height=64)

    # ------------------------------------------------------------------
    # forward – flat batch with images as a direct tensor
    # ------------------------------------------------------------------

    def test_forward_flat_tensor_images_resized(self):
        """Images stored as a flat tensor under the IMAGES key are resized."""
        pre = ACTPreprocessor(image_resolution=(64, 64))
        batch = {IMAGES: self._img(h=128, w=128), "state": torch.rand(2, 3)}
        out = pre(batch)
        assert out[IMAGES].shape[2] <= 64
        assert out[IMAGES].shape[3] <= 64

    def test_forward_flat_tensor_images_small_padded_to_target(self):
        """Small images are scaled up and padded to the target resolution."""
        pre = ACTPreprocessor(image_resolution=(256, 256))
        img = self._img(h=64, w=64)
        batch = {IMAGES: img}
        out = pre(batch)
        assert out[IMAGES].shape == (img.shape[0], img.shape[1], 256, 256)

    def test_forward_does_not_mutate_input(self):
        """forward() operates on a copy and does not mutate the original batch."""
        pre = ACTPreprocessor(image_resolution=(64, 64))
        img = self._img(h=256, w=256)
        batch = {IMAGES: img}
        original_shape = img.shape
        pre(batch)
        assert batch[IMAGES].shape == original_shape

    def test_forward_non_square_resolution_preserves_height_width_order(self):
        """A non-square image_resolution=(height, width) is not swapped through forward()."""
        pre = ACTPreprocessor(image_resolution=(240, 320))
        batch = {IMAGES: self._img(h=480, w=640)}
        out = pre(batch)
        assert out[IMAGES].shape[2] == 240
        assert out[IMAGES].shape[3] == 320

    # ------------------------------------------------------------------
    # forward – nested dict images (multiple cameras)
    # ------------------------------------------------------------------

    def test_forward_dict_images_all_cameras_resized(self):
        """All camera images inside a dict are resized."""
        pre = ACTPreprocessor(image_resolution=(64, 64))
        batch = {
            IMAGES: {
                "top": self._img(h=256, w=256),
                "wrist": self._img(h=480, w=640),
            }
        }
        out = pre(batch)
        for key in ("top", "wrist"):
            assert out[IMAGES][key].shape[2] <= 64
            assert out[IMAGES][key].shape[3] <= 64

    def test_forward_dict_images_preserves_other_keys(self):
        """Non-image keys in the batch are preserved unchanged."""
        pre = ACTPreprocessor(image_resolution=(64, 64))
        state = torch.rand(2, 8)
        batch = {
            IMAGES: {"top": self._img(h=128, w=128)},
            "state": state,
        }
        out = pre(batch)
        assert torch.equal(out["state"], state)

    # ------------------------------------------------------------------
    # forward – flattened observation dict (images.camera keys)
    # ------------------------------------------------------------------

    def test_forward_flat_keys_images_resized(self):
        """Images stored under flat 'images.camera' keys are resized."""
        pre = ACTPreprocessor(image_resolution=(64, 64))
        batch = {
            "images.top": self._img(h=256, w=256),
            "images.wrist": self._img(h=128, w=128),
            "state": torch.rand(2, 3),
        }
        out = pre(batch)
        assert out["images.top"].shape[2] <= 64
        assert out["images.top"].shape[3] <= 64
        assert out["images.wrist"].shape[2] <= 64
        assert out["images.wrist"].shape[3] <= 64

    def test_forward_flat_keys_is_pad_skipped(self):
        """Keys containing 'is_pad' are not treated as images and are left untouched."""
        pre = ACTPreprocessor(image_resolution=(64, 64))
        pad_tensor = torch.zeros(2, 100, dtype=torch.bool)
        batch = {
            "images.top": self._img(h=128, w=128),
            "images.top_is_pad": pad_tensor,
        }
        out = pre(batch)
        # is_pad tensor should be identical (not passed through _resize_max)
        assert torch.equal(out["images.top_is_pad"], pad_tensor)

    # ------------------------------------------------------------------
    # cross-implementation consistency – torch vs numpy resize
    # ------------------------------------------------------------------

    def test_resize_matches_numpy_resize_preprocessor(self):
        """Torch ACTPreprocessor resize matches the numpy ResizePreprocessor.

        Both implementations resize while preserving aspect ratio and zero-pad to
        the target resolution. The torch path uses ``F.interpolate`` (bilinear)
        and the numpy path uses ``cv2.resize`` (bilinear), so a small tolerance
        accounts for differences between the two interpolation backends.
        """
        resolution = (256, 256)
        img = self._img(b=1, h=480, w=640)

        torch_pre = ACTPreprocessor(image_resolution=resolution)
        numpy_pre = ResizePreprocessor(image_resolution=resolution)

        torch_out = torch_pre({IMAGES: img})[IMAGES]
        numpy_out = numpy_pre({IMAGES: img.numpy()})[IMAGES]

        assert torch_out.shape == numpy_out.shape
        assert np.mean(np.abs(torch_out.numpy() - numpy_out)) < 1e-2
