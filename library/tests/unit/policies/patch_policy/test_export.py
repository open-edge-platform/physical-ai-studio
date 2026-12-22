# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Patch Policy export contracts and offline Runtime parity."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from physicalai.capture import Frame
from physicalai.inference.component_factory import instantiate_component, resolve_artifact
from physicalai.inference.manifest import ComponentSpec, Manifest, ObservationHistorySpec
from physicalai.inference.postprocessors.base import Postprocessor
from physicalai.inference.preprocessors.base import Preprocessor
from physicalai.inference.preprocessors.observation_history import StackObservationHistory
from physicalai.runtime import ChunkedActionQueue, PolicySource, SyncExecution

from physicalai import policies
from physicalai.data import Feature, FeatureType, NormalizationParameters, Observation
from physicalai.export import ExportablePolicyMixin, ExportBackend
from physicalai.inference import InferenceModel
from physicalai.policies import patch_policy
from physicalai.policies.patch_policy import policy as policy_module
from physicalai.policies.patch_policy.config import PatchPolicyConfig
from physicalai.policies.patch_policy.export import PatchPolicyExportMixin
from physicalai.policies.patch_policy.model import PatchPolicyModel
from physicalai.policies.patch_policy.policy import PatchPolicy
from physicalai.policies.patch_policy.processors import make_policy_processors


def test_export_mixin_supports_torch_and_openvino() -> None:
    assert issubclass(PatchPolicyExportMixin, ExportablePolicyMixin)
    assert PatchPolicyExportMixin.get_supported_export_backends() == [ExportBackend.TORCH, ExportBackend.OPENVINO]


def test_policy_declares_torch_support_without_building_model() -> None:
    policy = PatchPolicy(encoder_pretrained=False, hidden_dim=4, num_layers=1, num_heads=1)
    assert isinstance(policy, PatchPolicyExportMixin)
    assert policy.model is None
    assert policy.extra_export_args == {}
    assert policy.get_supported_export_backends() == [ExportBackend.TORCH, ExportBackend.OPENVINO]


def test_backend_list_is_not_shared_mutable_state() -> None:
    backends = PatchPolicyExportMixin.get_supported_export_backends()
    backends.append("onnx")
    assert PatchPolicyExportMixin.get_supported_export_backends() == [ExportBackend.TORCH, ExportBackend.OPENVINO]
    assert PatchPolicy.get_supported_export_backends() == [ExportBackend.TORCH, ExportBackend.OPENVINO]


def _run_processors(
    specs: list[ComponentSpec],
    values: dict[str, np.ndarray],
    export_dir: Path,
    base: type,
) -> dict[str, np.ndarray]:
    for spec in specs:
        component = instantiate_component(base, resolve_artifact(spec, export_dir))
        values = component(values)
    return values


@pytest.mark.parametrize("action_head", ["diffusion", "behavior_transformer"])
@pytest.mark.parametrize("clip_sample", [True, False])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize(("batch", "timesteps", "source_size"), [(1, 1, (9, 11)), (2, 3, (4, 5))])
def test_model_only_processors_match_torch(
    tiny_encoder,
    small_config,
    tmp_path,
    action_head,
    clip_sample,
    dtype,
    batch,
    timesteps,
    source_size,
) -> None:
    image_size = (5, 7)
    config = replace(
        small_config,
        action_head=action_head,
        clip_sample=clip_sample,
        n_obs_steps=timesteps,
        action_dim=4,
        input_features=[
            Feature(
                name="observation.images.wrist",
                ftype=FeatureType.VISUAL,
                shape=(3, *source_size),
                normalization_data=NormalizationParameters(mean=[0.1, 0.3, 0.5], std=[0.2, 0.4, 0.8]),
            ),
            Feature(name="images.front", ftype=FeatureType.VISUAL, shape=(3, *source_size)),
        ],
        output_features=[
            Feature(
                name="arm",
                ftype=FeatureType.ACTION,
                shape=(1, 2),
                normalization_data=NormalizationParameters(
                    min=[[-2.0, -0.5]] if clip_sample else [[-2.0, 3.0]],
                    max=[[6.0, 0.5]] if clip_sample else [[6.0, 9.0]],
                    mask=[[True, False]],
                ),
            ),
            Feature(
                name="gripper",
                ftype=FeatureType.ACTION,
                shape=(1,),
                normalization_data=NormalizationParameters(min=[-5.0], max=[5.0])
                if clip_sample
                else NormalizationParameters(min=[-5.0]),
            ),
            Feature(
                name="other",
                ftype=FeatureType.ACTION,
                shape=(1,),
                normalization_data=NormalizationParameters(min=[7.0], max=[7.0]) if clip_sample else None,
            ),
        ],
    )

    class Exporter(PatchPolicyExportMixin):
        @property
        def config(self):
            return config

    exporter = Exporter()
    exporter.model = SimpleNamespace(encoder=tiny_encoder("tiny", "patch", image_size=image_size))
    parameters = exporter.extra_export_args["openvino"]
    preprocessors = [
        ComponentSpec.model_validate(spec.model_dump(mode="json")) for spec in parameters.preprocessors_specs
    ]
    postprocessors = [
        ComponentSpec.model_validate(spec.model_dump(mode="json")) for spec in parameters.postprocessors_specs
    ]
    torch_preprocessor, torch_postprocessor = make_policy_processors(config, image_size)
    rng = np.random.default_rng(42)
    images = {name: rng.random((batch, timesteps, 3, *source_size), dtype=np.float32) for name in ("front", "wrist")}
    if dtype == np.uint8:
        images = {name: (image * 255).astype(dtype) for name, image in images.items()}
    actual = _run_processors(preprocessors, {"images": images}, tmp_path, Preprocessor)
    expected = torch_preprocessor({"images": {name: torch.from_numpy(image) for name, image in images.items()}})

    assert list(actual) == list(expected) == ["images.wrist", "images.front"]
    for key in expected:
        assert actual[key].shape == (batch, timesteps, 3, *image_size)
        assert actual[key].dtype == np.float32
        np.testing.assert_allclose(actual[key], expected[key].numpy(), rtol=1e-5, atol=2e-6)

    actions = rng.uniform(-1, 1, (batch, config.chunk_size, config.action_dim)).astype(np.float32)
    actual_actions = _run_processors(postprocessors, {"action": actions.copy()}, tmp_path, Postprocessor)["action"]
    expected_actions = torch_postprocessor(torch.from_numpy(actions)).numpy()
    assert actual_actions.shape == (batch, config.n_action_steps, config.action_dim)
    np.testing.assert_allclose(actual_actions, expected_actions, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(actual_actions[..., 1], actions[:, : config.n_action_steps, 1])
    if not clip_sample:
        np.testing.assert_array_equal(actual_actions[..., 2:], actions[:, : config.n_action_steps, 2:])
    if action_head == "behavior_transformer":
        np.testing.assert_array_equal(actual_actions, actions[:, : config.n_action_steps])


def test_torch_export_round_trip_is_offline(tiny_encoder, small_config, tmp_path, monkeypatch) -> None:
    torch.manual_seed(42)
    policy = PatchPolicy.from_config(small_config, encoder_pretrained=False).cpu().eval()
    images = np.random.default_rng(42).integers(0, 256, (2, small_config.n_obs_steps, 3, 7, 9), dtype=np.uint8)
    with torch.inference_mode():
        expected = policy.predict_action_chunk(Observation(images={"front": torch.from_numpy(images)})).numpy()

    export_dir = tmp_path / "export"
    policy.to_torch(export_dir)
    manifest = Manifest.load(export_dir)
    assert manifest.policy.name == "patch_policy"
    assert manifest.model.artifacts == {"torch": "patch_policy.pt"}
    assert (export_dir / manifest.model.artifacts["torch"]).is_file()
    assert manifest.model.observation_history == ObservationHistorySpec(
        n_obs_steps=small_config.n_obs_steps,
        stride=1,
    )
    assert manifest.model.preprocessors[0].type == "stack_observation_history"
    assert manifest.model.preprocessors[1].flat_params["n_obs_steps"] == small_config.n_obs_steps
    assert not manifest.model.postprocessors
    assert not (export_dir / "stats.safetensors").exists()
    assert manifest.model.input_features[0].init_args["shape"] == [small_config.n_obs_steps, 3, 4, 4]
    assert manifest.model.output_features[0].init_args["shape"] == [
        small_config.n_action_steps,
        small_config.action_dim,
    ]

    def forbid_download(*args, **kwargs):
        raise AssertionError("Torch export restoration must not download encoder artifacts")

    monkeypatch.setattr(policy_module, "resolve_encoder_artifacts", forbid_download)
    restored = InferenceModel(export_dir, backend="torch", device="cpu")
    actual = restored({"images.front": images})["action"]
    assert actual.shape == expected.shape == (2, small_config.n_action_steps, small_config.action_dim)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(restored({"images.front": images})["action"], actual)


@pytest.mark.parametrize("backend", ["torch", "openvino"])
def test_task_prompts_are_exported_and_matched_to_direct_inference(tiny_encoder, small_config, tmp_path, backend):
    if backend == "openvino":
        pytest.importorskip("openvino")
    tasks = ["push the T", "sort conveyor items"]
    config = replace(small_config, tasks=tasks, use_random_input_noise=False)
    policy = PatchPolicy.from_config(config, encoder_pretrained=False).cpu().eval()
    images = np.random.default_rng(42).integers(0, 256, (1, config.n_obs_steps, 3, 7, 9), dtype=np.uint8)
    expected = policy.predict_action_chunk(
        Observation(images={"front": torch.from_numpy(images)}, task="sort conveyor items")
    ).numpy()

    policy.export(tmp_path, backend=backend)
    manifest = Manifest.load(tmp_path)
    task_feature = manifest.model.input_features[-1].init_args
    assert task_feature["name"] == "task_index"
    assert task_feature["dtype"] == "int64"
    task_specs = [spec for spec in manifest.model.preprocessors if spec.type == "task_index"]
    assert [spec.flat_params["tasks"] for spec in task_specs] == [tasks]

    device = "CPU" if backend == "openvino" else "cpu"
    with InferenceModel(tmp_path, backend=backend, device=device) as model:
        values = {"images.front": images, "task": "sort conveyor items", "task_index": np.array([[0]], dtype=np.int64)}
        actual = model(values)["action"]
        tolerance = 2e-3 if backend == "openvino" else 1e-5
        np.testing.assert_allclose(actual, expected, rtol=tolerance, atol=tolerance)
        with pytest.raises(ValueError, match="Unknown task"):
            model({**values, "task": "dance"})


def test_unconfigured_torch_export_fails(tmp_path) -> None:
    policy = PatchPolicy(encoder_pretrained=False)
    export_dir = tmp_path / "unconfigured"
    with pytest.raises(RuntimeError, match="before the policy is configured"):
        policy.to_torch(export_dir)


@pytest.mark.parametrize("action_head", ["diffusion", "behavior_transformer"])
def test_openvino_export_matches_torch(tiny_encoder, small_config, tmp_path, action_head) -> None:
    ov = pytest.importorskip("openvino")
    config = replace(small_config, action_head=action_head, n_obs_steps=3, use_random_input_noise=False)
    policy = PatchPolicy.from_config(config, encoder_pretrained=False).eval()
    images = np.random.default_rng(42).integers(0, 256, (1, config.n_obs_steps, 3, 7, 9), dtype=np.uint8)
    expected = policy.predict_action_chunk(Observation(images={"front": torch.from_numpy(images)})).numpy()

    policy.export(tmp_path, backend="openvino")
    manifest = Manifest.load(tmp_path)
    assert manifest.model.artifacts == {"openvino": "patch_policy.xml"}
    assert manifest.model.observation_history == ObservationHistorySpec(
        n_obs_steps=config.n_obs_steps,
        stride=1,
    )
    graph = ov.Core().read_model(tmp_path / "patch_policy.xml")
    assert graph.input(0).get_names() == {"images.front"}
    assert graph.output(0).get_names() == {"action"}
    with InferenceModel(tmp_path, device="CPU", INFERENCE_PRECISION_HINT="f32") as model:
        actual = model({"images.front": images})["action"]
        np.testing.assert_array_equal(model({"images.front": images})["action"], actual)
        assert sum(spec.type == "stack_observation_history" for spec in model.manifest.model.preprocessors) == 1
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


def test_openvino_policy_source_collects_observation_history(tiny_encoder, small_config, tmp_path, monkeypatch) -> None:
    pytest.importorskip("openvino")
    config = replace(
        small_config,
        action_head="behavior_transformer",
        n_obs_steps=3,
        use_random_input_noise=False,
    )
    policy = PatchPolicy.from_config(config, encoder_pretrained=False).eval()
    images = np.random.default_rng(42).integers(0, 256, (1, config.n_obs_steps, 3, 7, 9), dtype=np.uint8)
    policy.export(tmp_path, backend="openvino")

    with InferenceModel(tmp_path, device="CPU", INFERENCE_PRECISION_HINT="f32") as model:
        received_inputs: list[dict[str, np.ndarray]] = []
        predict_action_chunk = model.predict_action_chunk

        def record_and_predict(observation: dict) -> np.ndarray:
            received_inputs.append(StackObservationHistory()(observation))
            return predict_action_chunk(observation)[:1]

        monkeypatch.setattr(model, "predict_action_chunk", record_and_predict)
        source = PolicySource(
            model,
            execution=SyncExecution(request_threshold=1.0),
            action_queue=ChunkedActionQueue(),
        )
        robot_observation = SimpleNamespace(state=np.empty(0, dtype=np.float32), images=None)
        source.connect(bus=MagicMock(), session_id="patch-policy-history")
        try:
            for index in range(config.n_obs_steps):
                frame = Frame(images[0, index].transpose(1, 2, 0), timestamp=float(index), sequence=index)
                action = source.update(robot_observation, {"front": frame}, step=index)
                indices = [max(0, index - offset) for offset in reversed(range(config.n_obs_steps))]
                window = images[:, indices]
                reference = policy.predict_action_chunk(Observation(images={"front": torch.from_numpy(window)})).numpy()
                np.testing.assert_allclose(received_inputs[-1]["images"], window.transpose(0, 1, 3, 4, 2))
                np.testing.assert_allclose(action, reference[0, 0], rtol=1e-4, atol=1e-5)
        finally:
            source.disconnect()


def test_package_exports_policy_config_and_model_classes() -> None:
    assert patch_policy.__all__ == ["PatchPolicy", "PatchPolicyConfig", "PatchPolicyModel"]
    assert patch_policy.PatchPolicy is PatchPolicy
    assert patch_policy.PatchPolicyConfig is PatchPolicyConfig
    assert patch_policy.PatchPolicyModel is PatchPolicyModel
    assert policies.PatchPolicy is PatchPolicy
    assert policies.PatchPolicyConfig is PatchPolicyConfig
    assert policies.PatchPolicyModel is PatchPolicyModel
    assert policies.get_physicalai_policy_class("patch_policy") is PatchPolicy
