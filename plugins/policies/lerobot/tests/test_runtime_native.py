# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native LeRobot Runtime adapter trust-boundary tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from physicalai_lerobot_policy_plugin.runtime import native
from physicalai_lerobot_policy_plugin.runtime.native import (
    LeRobotResetCallback,
    LeRobotRuntimeAdapter,
    _to_lerobot_batch,  # ruff: ignore[import-private-name]
)


def test_legacy_reset_callback_reexport_resolves_lazily() -> None:
    import physicalai_lerobot_policy_plugin.runtime as runtime_pkg

    assert runtime_pkg.LeRobotResetCallback is LeRobotResetCallback
    assert native.LeRobotResetCallback is LeRobotResetCallback


def test_uint8_channel_last_camera_frames_become_unit_float_channel_first() -> None:
    """Match LeRobot's own camera preprocessing: uint8 HWC -> float32 CHW in [0, 1]."""
    frame = np.arange(6 * 5 * 3, dtype=np.uint8).reshape(6, 5, 3) * 2

    batch = _to_lerobot_batch({"images": {"top": frame}}, "cpu")

    image = batch["observation.images.top"]
    assert isinstance(image, torch.Tensor)
    assert image.dtype == torch.float32
    assert image.shape == (3, 6, 5)
    expected = torch.from_numpy(frame).permute(2, 0, 1).to(torch.float32) / 255
    torch.testing.assert_close(image, expected, rtol=0, atol=0)


@pytest.mark.parametrize("key", ["image", "images.wrist", "observation.images.top"])
def test_every_image_key_form_scales_uint8_frames(key: str) -> None:
    """Flat, dotted and native image keys all get the same uint8 conversion."""
    frame = np.full((2, 3, 3), 255, dtype=np.uint8)

    batch = _to_lerobot_batch({key: frame}, "cpu")

    (image,) = batch.values()
    assert isinstance(image, torch.Tensor)
    assert image.dtype == torch.float32
    assert torch.equal(image, torch.ones(3, 2, 3))


def test_float_camera_frames_keep_their_unit_scale() -> None:
    """Float frames are already in LeRobot's [0, 1] range and must not be rescaled."""
    frame = np.linspace(0, 1, 2 * 3 * 3, dtype=np.float64).reshape(3, 2, 3)

    batch = _to_lerobot_batch({"images": {"top": frame}}, "cpu")

    image = batch["observation.images.top"]
    assert isinstance(image, torch.Tensor)
    assert image.dtype == torch.float32
    torch.testing.assert_close(image, torch.from_numpy(frame).to(torch.float32))


def test_non_uint8_integer_camera_frames_are_rejected() -> None:
    """Integer frames other than uint8 have no defined [0, 1] scale, so fail loudly."""
    frame = np.zeros((2, 3, 3), dtype=np.uint16)

    with pytest.raises(TypeError, match=r"uint16.*observation\.images\.depth"):
        _to_lerobot_batch({"images": {"depth": frame}}, "cpu")


@pytest.mark.parametrize("dtype", [np.float64, np.float16, np.int64])
def test_numeric_state_is_float32(dtype: type[np.generic]) -> None:
    """Match LeRobot's ``.float()`` on state so float32 policies never see float64 or ints."""
    state = np.array([1, -2, 3], dtype=dtype)

    batch = _to_lerobot_batch({"state": state, "observation.environment_state": state}, "cpu")

    for key in ("observation.state", "observation.environment_state"):
        value = batch[key]
        assert isinstance(value, torch.Tensor)
        assert value.dtype == torch.float32
        torch.testing.assert_close(value, torch.tensor([1.0, -2.0, 3.0]))


def test_uint8_camera_actions_match_native_float_preprocessing(tmp_path: Path) -> None:
    """A real ACT package gives the same actions for raw uint8 frames as for LeRobot's float frames.

    Before uint8 scaling, LeRobot's normalizer cast its image statistics to uint8 and
    produced different (wrapped) values, so this compares full pre/post-processing.
    """
    from lerobot.configs import FeatureType, PolicyFeature  # ruff: ignore[import-outside-top-level]
    from lerobot.policies import make_pre_post_processors  # ruff: ignore[import-outside-top-level]
    from lerobot.policies.act.configuration_act import ACTConfig  # ruff: ignore[import-outside-top-level]
    from lerobot.policies.act.modeling_act import ACTPolicy  # ruff: ignore[import-outside-top-level]

    torch.manual_seed(0)
    config = ACTConfig(
        input_features={
            "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        device="cpu",
        chunk_size=2,
        n_action_steps=2,
        n_encoder_layers=1,
        n_decoder_layers=1,
        n_heads=2,
        dim_model=16,
        dim_feedforward=32,
        use_vae=False,
        pretrained_backbone_weights=None,
    )
    dataset_stats = {
        "observation.images.top": {
            "mean": torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1),
            "std": torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1),
        },
        "observation.state": {"mean": torch.zeros(2), "std": torch.ones(2)},
        "action": {"mean": torch.zeros(2), "std": torch.ones(2)},
    }
    native_dir = tmp_path / "pretrained_model"
    native_dir.mkdir()
    policy = ACTPolicy(config)
    preprocessor, postprocessor = make_pre_post_processors(policy_cfg=config, dataset_stats=dataset_stats)
    policy.save_pretrained(native_dir)
    preprocessor.save_pretrained(native_dir)
    postprocessor.save_pretrained(native_dir)

    rng = np.random.default_rng(0)
    camera_frame = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    camera_state = np.array([0.25, -0.5], dtype=np.float64)
    native_observation = {
        "observation.images.top": torch.from_numpy(camera_frame).permute(2, 0, 1).to(torch.float32) / 255,
        "observation.state": torch.from_numpy(camera_state).to(torch.float32),
    }

    adapter = LeRobotRuntimeAdapter(device="cpu")
    adapter.load(native_dir)
    policy.eval()
    expected_chunk = []
    for _ in range(2):
        with torch.inference_mode():
            expected_chunk.append(postprocessor(policy.select_action(preprocessor(native_observation))).numpy()[0])
    runtime_chunk = adapter.predict({"images": {"top": camera_frame}, "state": camera_state})["action"]
    assert runtime_chunk.shape == (1, 2, 2)
    np.testing.assert_allclose(runtime_chunk[0], np.stack(expected_chunk), rtol=1e-5, atol=1e-6)

    policy.reset()
    from physicalai.inference.model import InferenceModel  # ruff: ignore[import-outside-top-level]

    from physicalai_lerobot_policy_plugin.engine import LeRobotEngine  # ruff: ignore[import-outside-top-level]

    inf_model = InferenceModel(LeRobotEngine.export(native_dir, tmp_path / "pkg_uint8"), device="cpu")
    for _ in range(3):  # Crosses the 2-step action chunk boundary.
        with torch.inference_mode():
            native_action = postprocessor(policy.select_action(preprocessor(native_observation)))
        runtime_action = inf_model.select_action({"images": {"top": camera_frame}, "state": camera_state})
        np.testing.assert_allclose(runtime_action.reshape(-1), native_action.numpy().reshape(-1), rtol=1e-5, atol=1e-6)


def test_unsafe_package_is_rejected_before_lerobot_loads_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reject unsupported policies and disallowed processor steps before LeRobot parses config.json."""
    from lerobot.configs.policies import PreTrainedConfig  # ruff: ignore[import-outside-top-level]
    from lerobot.policies import factory  # ruff: ignore[import-outside-top-level]

    config_load = Mock(side_effect=AssertionError("PreTrainedConfig.from_pretrained must not run"))
    monkeypatch.setattr(PreTrainedConfig, "from_pretrained", classmethod(config_load))
    get_policy_class = Mock(side_effect=AssertionError("get_policy_class must not run"))
    monkeypatch.setattr(factory, "get_policy_class", get_policy_class)

    bad = tmp_path / "bad-model"
    bad.mkdir()
    (bad / "config.json").write_text('{"type":"../escape"}', encoding="utf-8")
    with pytest.raises(ValueError, match="LeRobot policy type must match"):
        LeRobotRuntimeAdapter().load(bad)

    act = tmp_path / "act-model"
    act.mkdir()
    (act / "config.json").write_text('{"type":"act"}', encoding="utf-8")
    (act / "policy_preprocessor.json").write_text(
        '{"name":"pre","steps":[{"class":"os.system"}]}',
        encoding="utf-8",
    )
    (act / "policy_postprocessor.json").write_text('{"name":"post","steps":[]}', encoding="utf-8")
    with pytest.raises(ValueError, match="disallowed processor class"):
        LeRobotRuntimeAdapter().load(act)

    config_load.assert_not_called()
    get_policy_class.assert_not_called()


def test_unsafe_peft_adapter_is_rejected_before_lerobot_loads_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reject unsafe or incomplete PEFT adapter checkpoints before LeRobot or PEFT parses them."""
    from lerobot.configs.policies import PreTrainedConfig  # ruff: ignore[import-outside-top-level]
    from lerobot.policies import factory  # ruff: ignore[import-outside-top-level]

    config_load = Mock(side_effect=AssertionError("PreTrainedConfig.from_pretrained must not run"))
    monkeypatch.setattr(PreTrainedConfig, "from_pretrained", classmethod(config_load))
    get_policy_class = Mock(side_effect=AssertionError("get_policy_class must not run"))
    monkeypatch.setattr(factory, "get_policy_class", get_policy_class)

    peft_dir = tmp_path / "unsafe-peft"
    peft_dir.mkdir()
    (peft_dir / "config.json").write_text('{"type":"act","use_peft":true}', encoding="utf-8")
    (peft_dir / "policy_preprocessor.json").write_text('{"name":"pre","steps":[]}', encoding="utf-8")
    (peft_dir / "policy_postprocessor.json").write_text('{"name":"post","steps":[]}', encoding="utf-8")
    (peft_dir / "adapter_model.safetensors").write_bytes(b"weights")
    (peft_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "base_model_name_or_path": "../outside"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"cannot contain '\.\.'"):
        LeRobotRuntimeAdapter().load(peft_dir)

    (peft_dir / "adapter_config.json").write_text(
        json.dumps({
            "peft_type": "LORA",
            "base_model_name_or_path": "org/repo",
            "auto_mapping": {"base_model_class": "Popen", "parent_library": "subprocess"},
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disallowed auto_mapping"):
        LeRobotRuntimeAdapter().load(peft_dir)

    config_load.assert_not_called()
    get_policy_class.assert_not_called()


def _create_tiny_act_base(
    base_dir: Path,
    *,
    visual_keys: tuple[str, ...] = ("observation.images.top",),
    chunk_size: int = 2,
    n_action_steps: int = 2,
    temporal_ensemble_coeff: float | None = None,
) -> tuple[Any, Any, Any]:
    from lerobot.configs import FeatureType, PolicyFeature  # ruff: ignore[import-outside-top-level]
    from lerobot.policies import make_pre_post_processors  # ruff: ignore[import-outside-top-level]
    from lerobot.policies.act.configuration_act import ACTConfig  # ruff: ignore[import-outside-top-level]
    from lerobot.policies.act.modeling_act import ACTPolicy  # ruff: ignore[import-outside-top-level]

    torch.manual_seed(0)
    input_features = {k: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32)) for k in visual_keys}
    input_features["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(2,))
    config = ACTConfig(
        input_features=input_features,
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        device="cpu",
        chunk_size=chunk_size,
        n_action_steps=n_action_steps,
        temporal_ensemble_coeff=temporal_ensemble_coeff,
        n_encoder_layers=1,
        n_decoder_layers=1,
        n_heads=2,
        dim_model=16,
        dim_feedforward=32,
        use_vae=False,
        pretrained_backbone_weights=None,
    )
    img_stat = {
        "mean": torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1),
        "std": torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1),
    }
    dataset_stats = {
        **dict.fromkeys(visual_keys, img_stat),
        "observation.state": {"mean": torch.zeros(2), "std": torch.ones(2)},
        "action": {"mean": torch.zeros(2), "std": torch.ones(2)},
    }
    base_dir.mkdir(parents=True, exist_ok=True)
    base_policy = ACTPolicy(config)
    preprocessor, postprocessor = make_pre_post_processors(policy_cfg=config, dataset_stats=dataset_stats)
    base_policy.save_pretrained(base_dir)
    preprocessor.save_pretrained(base_dir)
    postprocessor.save_pretrained(base_dir)
    return base_policy, preprocessor, postprocessor


@pytest.mark.parametrize("hf_snapshot_base", [False, True])
def test_peft_lora_checkpoint_packages_loads_and_matches_native_actions(
    tmp_path: Path,
    *,
    hf_snapshot_base: bool,
) -> None:
    """Package and load a PEFT/LoRA checkpoint without model.safetensors and match native PeftModel actions."""
    from lerobot.configs.policies import PreTrainedConfig  # ruff: ignore[import-outside-top-level]
    from lerobot.policies.act.modeling_act import ACTPolicy  # ruff: ignore[import-outside-top-level]
    from physicalai.engine import Engine  # ruff: ignore[import-outside-top-level]

    from physicalai_lerobot_policy_plugin.engine import LeRobotEngine  # ruff: ignore[import-outside-top-level]

    base_dir = tmp_path / "base_ckpt"
    base_policy, preprocessor, postprocessor = _create_tiny_act_base(base_dir)
    if hf_snapshot_base:
        blobs = tmp_path / "hf" / "models--org--act" / "blobs"
        snap = blobs.parent / "snapshots" / "01234567"
        blobs.mkdir(parents=True)
        snap.mkdir(parents=True)
        for idx, src in enumerate(sorted(base_dir.iterdir())):
            (blobs / f"b{idx}").write_bytes(src.read_bytes())
            (snap / src.name).symlink_to(Path(f"../../blobs/b{idx}"))
        base_dir = snap

    loaded_base = ACTPolicy.from_pretrained(base_dir, config=PreTrainedConfig.from_pretrained(base_dir))
    peft_policy = loaded_base.wrap_with_peft(
        peft_cli_overrides={"method_type": "LORA", "r": 4, "target_modules": ["action_head", "linear1"]},
    )
    with torch.no_grad():
        for name, param in peft_policy.named_parameters():
            if "lora_B" in name:
                param.fill_(0.5)

    adapter_dir = tmp_path / "peft_run" / "checkpoints" / "last" / "pretrained_model"
    adapter_dir.mkdir(parents=True)
    peft_policy.save_pretrained(adapter_dir)
    peft_policy.config.save_pretrained(adapter_dir)
    preprocessor.save_pretrained(adapter_dir)
    postprocessor.save_pretrained(adapter_dir)
    assert not (adapter_dir / "model.safetensors").exists()

    pkg = LeRobotEngine.export(tmp_path / "peft_run", tmp_path / "peft_pkg", backend="native")
    packaged_dir = pkg / "act.lerobot" / "pretrained_model"
    assert (packaged_dir / "adapter_config.json").is_file()
    assert (packaged_dir / "adapter_model.safetensors").is_file()
    assert not (packaged_dir / "model.safetensors").exists()

    adapter = LeRobotRuntimeAdapter(device="cpu")
    adapter.load(pkg / "act.lerobot")
    model = Engine.load(pkg, device="cpu")

    rng = np.random.default_rng(7)
    camera_frame = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    camera_state = np.array([0.25, -0.5], dtype=np.float64)
    native_obs = {
        "observation.images.top": torch.from_numpy(camera_frame).permute(2, 0, 1).to(torch.float32) / 255,
        "observation.state": torch.from_numpy(camera_state).to(torch.float32),
    }

    peft_policy.eval()
    base_policy.eval()
    for component in (peft_policy, base_policy, adapter, model):
        component.reset()

    reset_step = 2
    for step in range(4):
        if step == reset_step:
            for component in (peft_policy, adapter, model):
                component.reset()
        with torch.inference_mode():
            expected_action = postprocessor(peft_policy.select_action(preprocessor(native_obs))).numpy()
            base_action = postprocessor(base_policy.select_action(preprocessor(native_obs))).numpy()
        if step % 2 == 0:
            adapter_chunk = adapter.predict({"images": {"top": camera_frame}, "state": camera_state})["action"]
            assert adapter_chunk.shape == (1, 2, 2)
            np.testing.assert_allclose(adapter_chunk[0, 0], expected_action[0], rtol=1e-5, atol=1e-6)
        runtime_action = model.select_action({"images": {"top": camera_frame}, "state": camera_state})
        np.testing.assert_allclose(runtime_action.reshape(-1), expected_action.reshape(-1), rtol=1e-5, atol=1e-6)
        assert not np.allclose(runtime_action.reshape(-1), base_action.reshape(-1), atol=1e-4)


def test_single_camera_routing_and_multicam_strictness(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    from physicalai.inference.model import InferenceModel  # ruff: ignore[import-outside-top-level]

    from physicalai_lerobot_policy_plugin.engine import LeRobotEngine  # ruff: ignore[import-outside-top-level]

    rng = np.random.default_rng(1)
    hwc = rng.integers(0, 256, size=(1, 32, 32, 3), dtype=np.uint8)
    chw = rng.random((1, 3, 32, 32), dtype=np.float32)
    state = np.array([[0.1, -0.2]], dtype=np.float32)

    pusht_dir = tmp_path / "pusht" / "pretrained_model"
    _create_tiny_act_base(pusht_dir, visual_keys=("observation.image",), chunk_size=5, n_action_steps=3)
    model = InferenceModel(LeRobotEngine.export(pusht_dir, tmp_path / "pkg_pusht"), device="cpu")
    assert model.chunk_size == 3
    with pytest.raises(ValueError, match=r"has 5 values.*trained on 2"):
        model.predict_action_chunk({"images": hwc, "state": np.zeros((1, 5), dtype=np.float32)})
    assert model.predict_action_chunk({"images": hwc, "state": state}).shape == (3, 2)
    with caplog.at_level("INFO"):
        assert model.predict_action_chunk({"images": {"top": chw}, "state": state, "task": ["Push"]}).shape == (3, 2)
        assert model.predict_action_chunk({"images": {"top": chw}, "state": state, "task": ["Push"]}).shape == (3, 2)
    assert sum("Aliasing single visual observation" in r.getMessage() for r in caplog.records) == 1
    with pytest.raises(KeyError, match="Expected visual observation"):
        model.predict_action_chunk({"images": {"top": chw, "wrist": chw}, "state": state})

    two_dir = tmp_path / "two" / "pretrained_model"
    _create_tiny_act_base(two_dir, visual_keys=("observation.images.image", "observation.images.image2"), chunk_size=4)
    two_model = InferenceModel(LeRobotEngine.export(two_dir, tmp_path / "pkg_two"), device="cpu")
    rev = {"images.image2": hwc, "images.image": hwc, "state": state}
    assert [k for k in two_model._order_cameras(rev) if k.startswith("images.")] == ["images.image", "images.image2"]
    assert two_model.predict_action_chunk(rev).shape == (2, 2)
    with pytest.raises(KeyError, match="cannot map unambiguously"):
        two_model.predict_action_chunk({"images": hwc, "state": state})
    with pytest.raises(KeyError, match="Expected visual observation"):
        two_model.predict_action_chunk({"images": {"image": hwc, "wrong": hwc}, "state": state})

    # Non-plural direct VISUAL key (e.g. observation.image_left) is forwarded and uint8-scaled;
    # state-only policies (expected_visual_keys=()) ignore unused bare `images`.
    direct = _to_lerobot_batch(
        {"observation.image_left": np.full((8, 8, 3), 255, dtype=np.uint8), "state": state},
        "cpu",
        expected_visual_keys=("observation.image_left",),
    )
    assert direct["observation.image_left"].shape == (3, 8, 8)
    assert torch.allclose(direct["observation.image_left"], torch.ones(3, 8, 8))
    state_only = _to_lerobot_batch({"images": hwc, "state": state}, "cpu", expected_visual_keys=())
    assert set(state_only) == {"observation.state"}

    # Configured synthetic empty_camera_<n> slots are excluded while real cameras remain strict.
    from types import SimpleNamespace

    from physicalai_lerobot_policy_plugin.runtime.native import _expected_visual_keys

    cfg_1cam_empty = SimpleNamespace(
        empty_cameras=1,
        image_features={"observation.images.top": object(), "observation.images.empty_camera_0": object()},
    )
    assert _expected_visual_keys(cfg_1cam_empty) == ("observation.images.top",)
    aliased = _to_lerobot_batch(
        {"images": {"wrist": hwc[0]}, "state": state},
        "cpu",
        expected_visual_keys=_expected_visual_keys(cfg_1cam_empty),
    )
    assert list(aliased) == ["observation.state", "observation.images.top"]

    cfg_2cam_empty = SimpleNamespace(
        empty_cameras=1,
        image_features={
            "observation.images.top": object(),
            "observation.images.empty_camera_0": object(),
            "observation.images.empty_camera_5": object(),
        },
    )
    assert _expected_visual_keys(cfg_2cam_empty) == ("observation.images.top", "observation.images.empty_camera_5")


def test_native_adapter_chunking_vs_stateful_and_2d_postprocessor(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from lerobot.configs import FeatureType, PolicyFeature  # ruff: ignore[import-outside-top-level]
    from lerobot.policies import make_pre_post_processors  # ruff: ignore[import-outside-top-level]
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig  # ruff: ignore[import-outside-top-level]
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy  # ruff: ignore[import-outside-top-level]
    from lerobot.policies.xvla.processor_xvla import XVLARotation6DToAxisAngleProcessorStep  # ruff: ignore[import-outside-top-level]
    from lerobot.processor import PolicyProcessorPipeline  # ruff: ignore[import-outside-top-level]
    from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action  # ruff: ignore[import-outside-top-level]
    from physicalai.inference.model import InferenceModel  # ruff: ignore[import-outside-top-level]

    from physicalai_lerobot_policy_plugin.engine import LeRobotEngine  # ruff: ignore[import-outside-top-level]
    from physicalai_lerobot_policy_plugin.runtime.native import _postprocessor_supports_3d

    frame, state = np.zeros((1, 64, 64, 3), dtype=np.uint8), np.array([[0.1, -0.2]], dtype=np.float32)

    te_dir = tmp_path / "te" / "pretrained_model"
    _create_tiny_act_base(
        te_dir, visual_keys=("observation.image",), chunk_size=4, n_action_steps=1, temporal_ensemble_coeff=0.01
    )
    te_pkg = LeRobotEngine.export(te_dir, tmp_path / "pkg_te")
    te_adapter = LeRobotRuntimeAdapter(device="cpu")
    te_adapter.load(te_pkg / "act.lerobot")
    assert te_adapter._supports_chunk_predict is False
    assert te_adapter.predict({"images": frame, "state": state})["action"].shape == (1, 1, 2)
    assert InferenceModel(te_pkg, device="cpu").chunk_size == 1

    diff_dir = tmp_path / "diff" / "pretrained_model"
    diff_dir.mkdir(parents=True)
    diff_cfg = DiffusionConfig(
        input_features={
            "observation.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        device="cpu",
        n_obs_steps=2,
        horizon=8,
        n_action_steps=4,
        down_dims=(16, 32),
        num_train_timesteps=4,
        num_inference_steps=2,
        pretrained_backbone_weights=None,
    )
    diff_stats = {
        "observation.image": {"mean": torch.zeros(3, 1, 1), "std": torch.ones(3, 1, 1)},
        "observation.state": {"min": -torch.ones(2), "max": torch.ones(2)},
        "action": {"min": -torch.ones(2), "max": torch.ones(2)},
    }
    diff_pre, diff_post = make_pre_post_processors(policy_cfg=diff_cfg, dataset_stats=diff_stats)
    for part in (DiffusionPolicy(diff_cfg), diff_pre, diff_post):
        part.save_pretrained(diff_dir)
    diff_pkg = LeRobotEngine.export(diff_dir, tmp_path / "pkg_diff")
    diff_adapter = LeRobotRuntimeAdapter(device="cpu")
    diff_adapter.load(diff_pkg / "diffusion.lerobot")
    assert diff_adapter._supports_chunk_predict is False
    assert diff_adapter.predict({"images": frame, "state": state})["action"].shape == (1, 1, 2)
    assert InferenceModel(diff_pkg, device="cpu").chunk_size == 1

    xvla_post = PolicyProcessorPipeline(
        steps=[XVLARotation6DToAxisAngleProcessorStep()],
        to_transition=policy_action_to_transition,
        to_output=transition_to_policy_action,
    )
    xvla_cfg = SimpleNamespace(action_feature=SimpleNamespace(shape=(10,)))
    assert _postprocessor_supports_3d(xvla_post, config=xvla_cfg, device="cpu") is False
    assert _postprocessor_supports_3d(diff_post, config=diff_cfg, device="cpu") is True
    assert (
        _postprocessor_supports_3d(
            lambda a: a if a.ndim == 2 else (_ for _ in ()).throw(ValueError("2D")), config=diff_cfg, device="cpu"
        )
        is False
    )

    # Fatal/OOM errors during 3D probe must propagate (both directly and during deferred predict()).
    for exc in (
        MemoryError("host oom"),
        torch.OutOfMemoryError("oom"),
        RuntimeError("CUDA out of memory. Tried to allocate 2.00 MiB"),
        KeyError("missing"),
    ):
        with pytest.raises(type(exc)):
            _postprocessor_supports_3d(
                lambda _a, e=exc: (_ for _ in ()).throw(e),
                config=diff_cfg,
                device="cpu",
            )
        err_adapter = LeRobotRuntimeAdapter(device="cpu")
        err_adapter._policy = SimpleNamespace(predict_action_chunk=lambda _b: torch.zeros(1, 3, 2))
        err_adapter._preprocessor = lambda b: b
        err_adapter._postprocessor = lambda _a, e=exc: (_ for _ in ()).throw(e)
        err_adapter._config = SimpleNamespace(action_feature=SimpleNamespace(shape=(2,)))
        err_adapter._n_action_steps = 3
        err_adapter._chunk_probe_pending = True
        with pytest.raises(type(exc)):
            err_adapter.predict({"state": state})

    # Relative + Absolute paired processors require preprocessor state first; deferred probe allows
    # load() to succeed and keeps full chunk prediction active once predict() runs preprocessor first.
    from lerobot.processor.relative_action_processor import (  # ruff: ignore[import-outside-top-level]
        AbsoluteActionsProcessorStep,
        RelativeActionsProcessorStep,
    )
    from physicalai.engine import Engine  # ruff: ignore[import-outside-top-level]

    rel_dir = tmp_path / "rel_act" / "pretrained_model"
    rel_policy, rel_pre, rel_post = _create_tiny_act_base(
        rel_dir, visual_keys=("observation.image",), chunk_size=4, n_action_steps=3
    )
    rel_step = RelativeActionsProcessorStep(enabled=True)
    abs_step = AbsoluteActionsProcessorStep(enabled=True, relative_step=rel_step)
    rel_pre.steps.insert(2, rel_step)
    rel_post.steps.insert(1, abs_step)
    rel_pre.save_pretrained(rel_dir)
    rel_post.save_pretrained(rel_dir)

    rel_pkg = LeRobotEngine.export(rel_dir, tmp_path / "pkg_rel")
    rel_model = Engine.load(rel_pkg, device="cpu")
    assert rel_model.chunk_size == 3
    rel_adapter = LeRobotRuntimeAdapter(device="cpu")
    rel_adapter.load(rel_pkg / "act.lerobot")

    rel_img = np.zeros((1, 32, 32, 3), dtype=np.uint8)
    rel_state_a = np.array([[1.25, -0.75]], dtype=np.float32)
    rel_state_b = np.array([[10.0, 20.0]], dtype=np.float32)
    rel_policy.eval()
    with torch.inference_mode():
        native_in_a = {
            "observation.image": torch.zeros((3, 32, 32), dtype=torch.float32),
            "observation.state": torch.from_numpy(rel_state_a[0]),
        }
        expected_a = rel_post(rel_policy.predict_action_chunk(rel_pre(native_in_a))[:, :3, :]).numpy()
    out_a = rel_model.predict_action_chunk({"images": rel_img, "state": rel_state_a})
    assert out_a.shape == (3, 2)
    np.testing.assert_allclose(out_a, expected_a[0], rtol=1e-5, atol=1e-5)

    adapter_out_a = rel_adapter.predict({"images": rel_img, "state": rel_state_a})["action"]
    assert adapter_out_a.shape == (1, 3, 2)
    assert rel_adapter._supports_chunk_predict is True
    np.testing.assert_allclose(adapter_out_a[0], out_a, rtol=1e-5, atol=1e-5)

    rel_adapter.reset()
    rel_pre.reset()
    rel_post.reset()
    with torch.inference_mode():
        native_in_b = {
            "observation.image": torch.zeros((3, 32, 32), dtype=torch.float32),
            "observation.state": torch.from_numpy(rel_state_b[0]),
        }
        expected_b = rel_post(rel_policy.predict_action_chunk(rel_pre(native_in_b))[:, :3, :]).numpy()
    adapter_out_b = rel_adapter.predict({"images": rel_img, "state": rel_state_b})["action"]
    np.testing.assert_allclose(adapter_out_b[0], expected_b[0], rtol=1e-5, atol=1e-5)
    assert not np.allclose(adapter_out_b[0], adapter_out_a[0], atol=1.0)

    # Diffusion with n_obs_steps=1, n_action_steps=4 (no chunk_size) falls back to select_action()
    # returning (1, 1, 2); manifest chunk_size must match actual output steps (1, not 4).
    diff1_dir = tmp_path / "diff_nobs1" / "pretrained_model"
    diff1_dir.mkdir(parents=True)
    diff1_cfg = DiffusionConfig(
        input_features={
            "observation.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        device="cpu",
        n_obs_steps=1,
        horizon=8,
        n_action_steps=4,
        down_dims=(16, 32),
        num_train_timesteps=4,
        num_inference_steps=2,
        pretrained_backbone_weights=None,
    )
    diff1_pre, diff1_post = make_pre_post_processors(policy_cfg=diff1_cfg, dataset_stats=diff_stats)
    for part in (DiffusionPolicy(diff1_cfg), diff1_pre, diff1_post):
        part.save_pretrained(diff1_dir)
    diff1_pkg = LeRobotEngine.export(diff1_dir, tmp_path / "pkg_diff_nobs1")
    diff1_model = InferenceModel(diff1_pkg, device="cpu")
    diff1_out = diff1_model.predict_action_chunk({"images": frame, "state": state})
    assert diff1_model.chunk_size == 1
    assert diff1_out.shape == (1, 2)
    diff1_adapter = LeRobotRuntimeAdapter(device="cpu")
    diff1_adapter.load(diff1_pkg / "diffusion.lerobot")
    assert diff1_adapter.predict({"images": frame, "state": state})["action"].shape[1] == diff1_model.chunk_size

    # Adapter slices chunks to chunk_inference_spec().execution_steps when shorter than config.n_action_steps.
    from physicalai_lerobot_policy_plugin.runtime.native import _stateless_chunk_steps

    class _ShortExecPolicy:
        def chunk_inference_spec(self) -> Any:
            return SimpleNamespace(execution_steps=3)

        def predict_action_chunk(self, batch: dict[str, object]) -> torch.Tensor:
            del batch
            return torch.arange(10, dtype=torch.float32).reshape(1, 5, 2)

    short_cfg = SimpleNamespace(
        n_obs_steps=1,
        n_action_steps=5,
        temporal_ensemble_coeff=None,
        action_feature=SimpleNamespace(shape=(2,)),
    )
    assert _stateless_chunk_steps(_ShortExecPolicy(), short_cfg) == 3
    adapter = LeRobotRuntimeAdapter(device="cpu")
    adapter._policy, adapter._preprocessor, adapter._postprocessor = _ShortExecPolicy(), lambda b: b, lambda a: a
    adapter._config = short_cfg
    adapter._n_action_steps = _stateless_chunk_steps(adapter._policy, short_cfg)
    adapter._chunk_probe_pending = adapter._n_action_steps is not None
    assert adapter.predict({"state": state})["action"].shape == (1, 3, 2)
    assert adapter._supports_chunk_predict is True
