# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the DM0.5 policy.

Fast, self-contained tests with tiny backbones and a fake tokenizer; nothing is
downloaded from the Hugging Face Hub.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import openvino
import pytest
import torch
from safetensors.torch import save_file

from physicalai.data.constants import NOISE, TOKENIZED_PROMPT, TOKENIZED_PROMPT_MASK
from physicalai.data.observation import ACTION, IMAGES, STATE, TASK, Observation
from physicalai.export import ExportBackend
from physicalai.policies import get_physicalai_policy_class
from physicalai.policies.dm05 import DM05, DM05Config, DM05Model
from physicalai.policies.dm05 import policy as dm05_policy
from physicalai.policies.dm05.inference import DM05InferencePreprocessor
from physicalai.policies.dm05.model import _rms_norm, make_dm05_backbone_configs  # noqa: PLC2701
from physicalai.policies.dm05.preprocessor import (
    IMAGE_TOKEN,
    DM05Preprocessor,
    build_dm05_prompt,
    camera_label,
    default_prompt_length,
    discretize_state,
    stats_to_features,
    task_list,
)
from physicalai.policies.dm05.pretrained_utils import (
    build_dataset_stats,
    camera_keys,
    pretrained_config_overrides,
    remap_key,
    resolve_pretrained_dir,
)

_TINY_BACKBONE = {
    "vlm_hidden_size": 64,
    "vlm_intermediate_size": 128,
    "expert_hidden_size": 32,
    "expert_intermediate_size": 64,
    "num_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "vision_hidden_size": 32,
    "vision_intermediate_size": 64,
    "vision_num_layers": 1,
    "vision_num_heads": 2,
    "image_size": 28,
    "patch_size": 14,
    "mm_tokens_per_image": 1,
}
_IMAGE_TOKEN_ID = 262144
_ACTION_DIM = 7


class _FakeTokenizer:
    """Maps each image placeholder to the Gemma3 image token and other characters to small ids."""

    def __call__(self, prompts: list[str], **_: Any) -> dict[str, list[list[int]]]:  # noqa: ANN401
        input_ids = []
        for prompt in prompts:
            ids = [2]
            for i, chunk in enumerate(prompt.split(IMAGE_TOKEN)):
                if i:
                    ids.append(_IMAGE_TOKEN_ID)
                ids.extend(3 + ord(c) % 50 for c in chunk[:4])
            input_ids.append(ids)
        return {"input_ids": input_ids}


def _stats(*, cameras: tuple[str, ...] = ("front", "wrist")) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {
        "observation.state": {
            "name": "observation.state",
            "shape": (8,),
            "type": "STATE",
            "q01": [-1.0] * 8,
            "q99": [1.0] * 8,
        },
        ACTION: {
            "name": ACTION,
            "shape": (_ACTION_DIM,),
            "type": "ACTION",
            "q01": [-2.0] * _ACTION_DIM,
            "q99": [2.0] * _ACTION_DIM,
        },
    }
    for camera in cameras:
        key = f"observation.images.{camera}"
        stats[key] = {"name": key, "shape": (3, 32, 32), "type": "VISUAL"}
    return stats


def _tiny_model() -> DM05Model:
    vlm_config, expert_config = make_dm05_backbone_configs(**_TINY_BACKBONE)
    model = DM05Model(vlm_config, expert_config, action_dim=_ACTION_DIM, dtype=torch.float32).eval()
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn(param.shape, generator=generator) * 0.02)
    return model


def _model_batch(batch_size: int = 1) -> dict[str, torch.Tensor]:
    tokens = torch.tensor([[2, 5, _IMAGE_TOKEN_ID, 6, _IMAGE_TOKEN_ID, 7, 0, 0]]).repeat(batch_size, 1)
    return {
        TOKENIZED_PROMPT: tokens,
        TOKENIZED_PROMPT_MASK: tokens != 0,
        IMAGES: torch.rand(2, batch_size, 3, 28, 28) * 2 - 1,
        NOISE: torch.randn(batch_size, 10, 32),
    }


@pytest.fixture
def tiny_policy(monkeypatch: pytest.MonkeyPatch) -> DM05:
    def tiny_configs(**kwargs: Any) -> Any:  # noqa: ANN401
        return make_dm05_backbone_configs(**{**kwargs, **_TINY_BACKBONE})

    monkeypatch.setattr(dm05_policy, "make_dm05_backbone_configs", tiny_configs)
    monkeypatch.setattr(dm05_policy, "_load_tokenizer", lambda _: _FakeTokenizer())
    return DM05(dataset_stats=_stats(), dtype="float32", image_resolution=(28, 28), tokenizer_max_length=32)


class TestDM05Config:
    def test_defaults(self) -> None:
        config = DM05Config()
        assert (config.chunk_size, config.n_action_steps, config.max_action_dim) == (10, 10, 32)
        assert config.image_resolution == (448, 448)

    @pytest.mark.parametrize(
        "kwargs",
        [{"dtype": "float16"}, {"chunk_size": 0}, {"n_action_steps": 11}, {"variant": "unknown"}],
    )
    def test_invalid_values_raise(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            DM05Config(**kwargs)


class TestPrompt:
    def test_matches_upstream_layout(self) -> None:
        prompt = build_dm05_prompt("pick up the bowl", ["Front image: ", "Wrist image: "], image_seq_length=2)
        image = f"\n\n<start_of_image>{IMAGE_TOKEN * 2}<end_of_image>\n\n"
        assert prompt == (
            "<start_of_turn>user\nOverall speed: 0.5\nTask: pick up the bowl.\nFront image:"
            f"{image}Wrist image:{image}<end_of_turn>\n<start_of_turn>model\n"
        )

    def test_appends_state_bins(self) -> None:
        prompt = build_dm05_prompt("Stack.", ["Head image: "], image_seq_length=1, state_bins=np.array([0, 255]))
        assert "Task: Stack.\n" in prompt
        assert "States: 0 255" in prompt

    def test_camera_label(self) -> None:
        assert camera_label("observation.images.wrist") == "Left wrist image: "
        assert camera_label("side_cam") == "Side cam image: "

    def test_default_prompt_length(self) -> None:
        assert [default_prompt_length(n) for n in (1, 2, 3)] == [384, 640, 960]

    def test_discretize_state(self) -> None:
        bins = discretize_state(np.array([-2.0, -1.0, 0.0, 1.0, 3.0]))
        assert bins.tolist() == [0, 0, 127, 255, 255]

    def test_task_list(self) -> None:
        assert task_list(None, 2, "default") == ["default", "default"]
        assert task_list("a", 2, "default") == ["a", "a"]
        assert task_list(["a", "b"], 2, "default") == ["a", "b"]
        assert task_list("  ", 1, "default") == ["default"]
        assert task_list(["a", ""], 2, "default") == ["a", "default"]
        with pytest.raises(ValueError, match="broadcast"):
            task_list(["a", "b"], 3, "default")


class TestPreprocessors:
    def _preprocessor(self, **kwargs: Any) -> DM05Preprocessor:  # noqa: ANN401
        return DM05Preprocessor(
            _FakeTokenizer(),
            ["front", "wrist"],
            features=stats_to_features(_stats()),
            image_resolution=(28, 28),
            image_seq_length=1,
            **{"max_token_len": 32, **kwargs},
        )

    def test_outputs(self) -> None:
        batch = {f"{IMAGES}.front": torch.rand(2, 3, 20, 32), f"{IMAGES}.wrist": torch.rand(2, 3, 32, 32)}
        out = self._preprocessor()({**batch, TASK: ["a", "b"], NOISE: torch.zeros(2, 10, 32)})
        assert out[TOKENIZED_PROMPT].shape == (2, 32)
        assert out[TOKENIZED_PROMPT].dtype == torch.long
        assert out[TOKENIZED_PROMPT_MASK].dtype == torch.bool
        assert (out[TOKENIZED_PROMPT] == _IMAGE_TOKEN_ID).sum(dim=1).tolist() == [2, 2]
        assert out[IMAGES].shape == (2, 2, 3, 28, 28)
        assert out[IMAGES].min() >= -1.0
        assert out[IMAGES].max() <= 1.0
        # Letterboxing pads the short side with black (-1 after rescaling).
        assert torch.all(out[IMAGES][0, :, :, 0] == -1.0)
        assert NOISE in out

    def test_prompt_too_long_raises(self) -> None:
        batch = {f"{IMAGES}.front": torch.rand(1, 3, 28, 28), f"{IMAGES}.wrist": torch.rand(1, 3, 28, 28)}
        with pytest.raises(ValueError, match="tokenizer_max_length"):
            self._preprocessor(max_token_len=8)(batch)

    @pytest.mark.parametrize("size", [16, 32])
    def test_runtime_preprocessor_matches_torch_images(self, size: int) -> None:
        # Smooth images: cv2 INTER_AREA and torch antialiased bilinear differ only on high frequencies.
        ramp = torch.linspace(0, 1, size)
        smooth = (ramp[None, :] * ramp[:, None]).expand(1, 3, size, size)
        images = {"front": smooth[..., : size * 5 // 8, :], "wrist": smooth.flip(-1)}
        torch_out = self._preprocessor()({f"{IMAGES}.{k}": v for k, v in images.items()})[IMAGES]
        runtime = DM05InferencePreprocessor(["front", "wrist"], image_resolution=(28, 28), noise_shape=(10, 32), seed=0)
        out = runtime({f"{IMAGES}.{k}": v.numpy() for k, v in images.items()})
        assert out[IMAGES].shape == (2, 1, 3, 28, 28)
        assert out[IMAGES].dtype == np.float32
        assert np.abs(out[IMAGES] - torch_out.numpy()).max() < 0.05
        assert out[NOISE].shape == (1, 10, 32)
        assert out[TASK][0].count(IMAGE_TOKEN) == 2 * 256
        assert f"{IMAGES}.front" not in out


class TestDM05Model:
    def test_shapes_and_determinism(self) -> None:
        model = _tiny_model()
        batch = _model_batch(batch_size=2)
        actions = model(batch)
        assert actions.shape == (2, 10, _ACTION_DIM)
        assert actions.dtype == torch.float32
        assert torch.isfinite(actions).all()
        torch.testing.assert_close(model(batch), actions)

    def test_training_mode_raises(self) -> None:
        model = _tiny_model().train()
        with pytest.raises(NotImplementedError, match="inference-only"):
            model(_model_batch())

    def test_rescaled_rms_norm_matches_gemma3(self) -> None:
        from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm

        norm = Gemma3RMSNorm(16)
        torch.nn.init.normal_(norm.weight)
        x = torch.randn(2, 3, 16) * 1e5
        torch.testing.assert_close(_rms_norm(norm, x / 64, input_scale=64), norm(x))
        torch.testing.assert_close(_rms_norm(norm, x, output_scale=1 / 64), norm(x) / 64)

    def test_incompatible_expert_raises(self) -> None:
        vlm_config, expert_config = make_dm05_backbone_configs(**_TINY_BACKBONE)
        expert_config.num_hidden_layers = 3
        with pytest.raises(ValueError, match="num_hidden_layers"):
            DM05Model(vlm_config, expert_config, action_dim=_ACTION_DIM)


class TestPretrainedUtils:
    def test_remap_key(self) -> None:
        assert remap_key("model.model.vlm.model.vision_tower.vision_model.encoder.x") == "vlm.vision_tower.encoder.x"
        assert remap_key("model.model.vlm.model.language_model.norm.weight") == "vlm.language_model.norm.weight"
        assert remap_key("model.model.vlm.lm_head.weight") == "vlm.language_model.embed_tokens.weight"
        assert remap_key("model.model.action_in_proj.bias") == "action_in_proj.bias"

    def test_hub_download_requires_commit_sha(self) -> None:
        with pytest.raises(ValueError, match="commit SHA"):
            resolve_pretrained_dir("someone/dm05_custom", revision="main")

    def test_rejects_unsafe_state_file(self, tmp_path: Path) -> None:
        pipeline = {"steps": [{"state_file": "../outside.safetensors"}]}
        (tmp_path / "policy_preprocessor.json").write_text(json.dumps(pipeline))
        with pytest.raises(ValueError, match="Unsafe"):
            build_dataset_stats(tmp_path, {"input_features": {}, "output_features": {}})

    def test_reads_lerobot_checkpoint_layout(self, tmp_path: Path) -> None:
        hf_config = {
            "type": "dm05",
            "chunk_size": 8,
            "n_action_steps": 4,
            "max_action_dim": 32,
            "diffusion_steps": 5,
            "image_resolution": [448, 448],
            "add_state": True,
            "use_relative_actions": False,
            "core_config": {"action_config": {"hidden_size": 1024}},
            "normalization_mapping": {"STATE": "QUANTILES", "ACTION": "QUANTILES", "VISUAL": "IDENTITY"},
            "input_features": {
                "observation.state": {"type": "STATE", "shape": [3]},
                "observation.images.front": {"type": "VISUAL", "shape": [3, 64, 64]},
            },
            "output_features": {"action": {"type": "ACTION", "shape": [2]}},
        }
        for name, key, dim in (("preprocessor", "observation.state", 3), ("postprocessor", "action", 2)):
            state_file = f"policy_{name}_normalizer.safetensors"
            save_file({f"{key}.q01": -torch.ones(dim), f"{key}.q99": torch.ones(dim)}, tmp_path / state_file)
            steps = [{"registry_name": "dm05_tokenizer_processor", "config": {"default_task": "Do it."}}]
            steps.append({"state_file": state_file})
            (tmp_path / f"policy_{name}.json").write_text(json.dumps({"steps": steps}))

        stats = build_dataset_stats(tmp_path, hf_config)
        assert stats["observation.state"]["q99"] == [1.0, 1.0, 1.0]
        assert stats[ACTION]["shape"] == (2,)
        assert stats["observation.images.front"]["type"] == "VISUAL"
        overrides = pretrained_config_overrides(tmp_path, hf_config)
        assert overrides["chunk_size"] == 8
        assert overrides["n_action_steps"] == 4
        assert overrides["num_inference_steps"] == 5
        assert overrides["add_state"] is True
        assert overrides["default_task"] == "Do it."

        assert overrides["camera_names"] == ("front",)

        hf_config["use_relative_actions"] = True
        with pytest.raises(ValueError, match="relative"):
            pretrained_config_overrides(tmp_path, hf_config)


    def test_camera_keys_follow_image_keys(self) -> None:
        cameras: dict[str, dict[str, Any]] = {f"observation.images.{name}": {} for name in ("front", "left", "right")}
        hf_config: dict[str, Any] = {"input_features": cameras}
        assert camera_keys(hf_config) == list(cameras)
        hf_config["image_keys"] = ["observation.images.right", "observation.images.front"]
        assert camera_keys(hf_config) == ["observation.images.right", "observation.images.front"]
        hf_config["image_keys"] = ["observation.images.top"]
        with pytest.raises(ValueError, match="not declared"):
            camera_keys(hf_config)


class TestDM05Policy:
    def test_discovery(self) -> None:
        assert get_physicalai_policy_class("dm05") is DM05

    def test_camera_order_and_default_prompt_length(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            dm05_policy,
            "make_dm05_backbone_configs",
            lambda **kwargs: make_dm05_backbone_configs(**{**kwargs, **_TINY_BACKBONE}),
        )
        monkeypatch.setattr(dm05_policy, "_load_tokenizer", lambda _: _FakeTokenizer())
        policy = DM05(dataset_stats=_stats(), dtype="float32", image_resolution=(28, 28), camera_names=("wrist", "front"))
        assert policy.camera_names == ["wrist", "front"]
        assert policy.config.tokenizer_max_length == default_prompt_length(2)
        with pytest.raises(ValueError, match="camera_names"):
            DM05(dataset_stats=_stats(), image_resolution=(28, 28), camera_names=("top",), tokenizer_max_length=32)

    def test_requires_checkpoint_or_stats(self) -> None:
        with pytest.raises(ValueError, match="dataset_stats"):
            DM05()

    def test_predict_and_select_action(self, tiny_policy: DM05) -> None:
        observation = Observation(
            images={"front": torch.rand(2, 3, 32, 32), "wrist": torch.rand(2, 3, 32, 32)},
            state=torch.randn(2, 8),
            task=["a", "b"],
        )
        assert tiny_policy.camera_names == ["front", "wrist"]
        assert tiny_policy.predict_action_chunk(observation).shape == (2, 10, _ACTION_DIM)
        assert tiny_policy.select_action(observation).shape == (2, _ACTION_DIM)
        with pytest.raises(NotImplementedError):
            tiny_policy.training_step(observation, 0)

    def test_export_schema(self, tiny_policy: DM05) -> None:
        assert tiny_policy.get_supported_export_backends() == [ExportBackend.OPENVINO]
        names = [feature.name for feature in tiny_policy.inputs_schema or []]
        assert names == [f"{IMAGES}.front", f"{IMAGES}.wrist", TASK, NOISE]
        assert STATE not in names
        params = tiny_policy.extra_export_args["openvino"]
        assert params.inputs == [TOKENIZED_PROMPT, TOKENIZED_PROMPT_MASK, IMAGES, NOISE]
        assert params.export_tokenizer
        assert [spec.type or spec.class_path for spec in params.preprocessors_specs] == [
            "physicalai.policies.dm05.inference.DM05InferencePreprocessor",
            "ov_tokenizer",
        ]

    def test_openvino_export(
        self,
        tiny_policy: DM05,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        text = openvino.opset13.parameter([1], openvino.Type.string, name="text")
        fake_tokenizer = openvino.Model([openvino.opset13.shape_of(text)], [text])
        monkeypatch.setattr("openvino_tokenizers.convert_tokenizer", lambda *_, **__: fake_tokenizer)

        tiny_policy.export(tmp_path, backend="openvino")

        ov_model = openvino.Core().read_model(tmp_path / "dm05.xml")
        assert [port.get_any_name() for port in ov_model.inputs] == [
            TOKENIZED_PROMPT,
            TOKENIZED_PROMPT_MASK,
            IMAGES,
            NOISE,
        ]
        manifest = json.loads((tmp_path / "manifest.json").read_text())
        assert manifest["policy"]["name"] == "dm05"

        batch = _model_batch()
        batch[TOKENIZED_PROMPT] = torch.nn.functional.pad(batch[TOKENIZED_PROMPT], (0, 24))
        batch[TOKENIZED_PROMPT_MASK] = batch[TOKENIZED_PROMPT] != 0
        expected = tiny_policy.model(batch).numpy()
        compiled = openvino.Core().compile_model(ov_model, "CPU")
        actual = compiled({name: tensor.numpy() for name, tensor in batch.items()})[0]
        np.testing.assert_allclose(actual, expected, atol=1e-4)
