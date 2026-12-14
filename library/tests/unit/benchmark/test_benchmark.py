# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for Benchmark, LiberoBenchmark, and BenchmarkResults."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch

from physicalai.benchmark.gyms import Benchmark, BenchmarkResults, LiberoBenchmark, PushTBenchmark, TaskResult
from physicalai.benchmark.gyms.robocasa.robocasa import RoboCasaBenchmark


@pytest.fixture
def mock_gym():
    """Mock gym with required attributes."""
    gym = MagicMock()
    gym.task_suite_name, gym.task_id, gym.task_name = "test", 0, "Test"
    return gym


@pytest.fixture
def eval_result():
    """Mock evaluate_policy return value."""
    return {
        "aggregated": {"pc_success": 80.0, "avg_sum_reward": 0.8, "avg_episode_length": 50.0, "avg_fps": 30.0},
        "per_episode": [],
    }


@pytest.fixture
def sample_results():
    """BenchmarkResults with 2 tasks."""
    results = BenchmarkResults()
    results.task_results.append(TaskResult("task_0", "Task Zero", 10, 60.0, 0.5, 100.0, 25.0))
    results.task_results.append(TaskResult("task_1", "Task One", 10, 80.0, 0.7, 120.0, 30.0))
    return results


class TestTaskResult:
    def test_to_dict(self):
        result = TaskResult("t0", "Test", 10, 75.0, 0.5, 100.0)
        assert result.to_dict()["task_id"] == "t0"
        assert "per_episode_data" in result.to_dict(include_per_episode=True)


class TestBenchmarkResults:
    def test_empty(self):
        r = BenchmarkResults()
        assert r.n_tasks == 0 and r.aggregate_success_rate == 0.0 and "timestamp" in r.metadata

    def test_aggregates(self, sample_results):
        assert (sample_results.n_tasks, sample_results.n_episodes) == (2, 20)
        assert sample_results.aggregate_success_rate == 70.0
        assert sample_results.aggregate_reward == 0.6

    def test_summary(self, sample_results):
        assert "task_0" in sample_results.summary() and "70.0%" in sample_results.summary()

    def test_json_roundtrip(self, sample_results, tmp_path):
        path = tmp_path / "r.json"
        sample_results.to_json(path)
        assert BenchmarkResults.from_json(path).aggregate_success_rate == 70.0

    def test_csv_export(self, sample_results, tmp_path):
        path = tmp_path / "r.csv"
        sample_results.to_csv(path)
        assert "task_0" in path.read_text()


class TestBenchmark:
    def test_init(self):
        b = Benchmark(gyms=[MagicMock(), MagicMock()], num_episodes=10, max_steps=100)
        assert len(b.gyms) == 2 and b.num_episodes == 10

    def test_empty_gyms_raises(self):
        with pytest.raises(ValueError, match="At least one gym"):
            Benchmark(gyms=[], num_episodes=10)

    def test_repr(self):
        b = Benchmark(gyms=[MagicMock()], num_episodes=20, max_steps=300)
        assert "gyms=1" in repr(b) and "num_episodes=20" in repr(b)

    def test_evaluate(self, mock_gym, eval_result):
        benchmark = Benchmark(gyms=[mock_gym], num_episodes=5, max_steps=100)
        with patch("physicalai.benchmark.gyms.benchmark.evaluate_policy", return_value=eval_result):
            results = benchmark.evaluate(MagicMock())
        assert results.n_tasks == 1 and results.overall_success_rate == 80.0


class TestLiberoBenchmark:
    def test_init(self):
        with patch("physicalai.gyms.create_libero_gyms", return_value=[MagicMock() for _ in range(10)]):
            b = LiberoBenchmark(task_suite="libero_10", num_episodes=20)
        assert b.task_suite == "libero_10" and len(b.gyms) == 10 and b.max_steps == 520

    def test_task_ids_subset(self):
        with patch("physicalai.gyms.create_libero_gyms", return_value=[MagicMock() for _ in range(3)]):
            b = LiberoBenchmark(task_suite="libero_spatial", task_ids=[0, 1, 2])
        assert b.task_ids == [0, 1, 2] and len(b.gyms) == 3

    def test_repr(self):
        with patch("physicalai.gyms.create_libero_gyms", return_value=[MagicMock()]):
            assert "libero_10" in repr(LiberoBenchmark(task_suite="libero_10"))


class TestRoboCasaBenchmark:
    @pytest.fixture(autouse=True)
    def _require_robocasa(self) -> None:
        pytest.importorskip("robocasa")
        pytest.importorskip("robosuite")

    def test_robocasa_benchmark_default_construction(self):
        b = RoboCasaBenchmark()
        assert b.task == "atomic_seen"
        assert b.num_episodes == 20
        assert len(b.gyms) == 18
        assert b.max_steps is None

    def test_robocasa_benchmark_empty_task_raises(self):
        with pytest.raises(ValueError, match="at least one RoboCasa task name"):
            RoboCasaBenchmark(task="")

    def test_robocasa_benchmark_max_steps_defaults_to_none(self):
        """Benchmark-level max_steps stays None; each gym resolves its own task horizon."""
        for group in (
            "atomic_seen",
            "composite_seen",
            "composite_unseen",
            "pretrain50",
            "pretrain100",
            "pretrain200",
            "pretrain300",
        ):
            b = RoboCasaBenchmark(task=group)
            assert b.max_steps is None, f"group={group}"

    def test_robocasa_benchmark_gyms_resolve_per_task_horizon(self):
        """Atomic tasks have varying registry horizons, not a single flat cap."""
        b = RoboCasaBenchmark(task="atomic_seen")
        horizons = {gym.get_max_episode_steps() for gym in b.gyms}
        assert len(horizons) > 1

    def test_robocasa_benchmark_repr_includes_task(self):
        b = RoboCasaBenchmark()
        r = repr(b)
        assert r.startswith("RoboCasaBenchmark(")
        assert "task='atomic_seen'" in r
        assert "max_steps=None" in r

    def test_robocasa_benchmark_sets_task_id_on_gyms(self):
        b = RoboCasaBenchmark()
        gym = b.gyms[0]
        assert gym.task_id == gym.task
        assert gym.task_suite_name == "atomic_seen"


class TestWrapPolicy:
    """Tests for _wrap_policy with InferenceModel input."""

    def test_wraps_inference_model_into_policy(self):
        """Test that _wrap_policy wraps an InferenceModel into a Policy-compatible object."""
        import numpy as np

        from physicalai.benchmark.gyms.benchmark import _wrap_policy
        from physicalai.inference.model import InferenceModel
        from physicalai.policies.base import Policy

        mock_model = MagicMock(spec=InferenceModel)
        mock_model.policy_name = "test_policy"
        mock_model.select_action.return_value = np.array([1.0, 2.0, 3.0])

        wrapped = _wrap_policy(mock_model)

        assert isinstance(wrapped, Policy)
        assert wrapped.name == "test_policy"

        obs = MagicMock()
        np_obs = MagicMock()
        np_obs.to_dict.return_value = {"image": np.zeros((3, 224, 224))}
        obs.to_numpy.return_value = np_obs

        action = wrapped.select_action(obs)

        mock_model.select_action.assert_called_once()
        assert isinstance(action, torch.Tensor)
        assert torch.equal(action, torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))

    def test_rejects_batched_observation_with_clear_value_error(self):
        """_wrap_policy fails fast when observation.batch_size > 1."""
        from physicalai.benchmark.gyms.benchmark import _wrap_policy
        from physicalai.data import Observation
        from physicalai.inference.model import InferenceModel

        mock_model = MagicMock(spec=InferenceModel)
        mock_model.policy_name = "test_policy"
        wrapped = _wrap_policy(mock_model)

        batched_obs = Observation(
            images={"top": torch.rand(8, 3, 96, 96)},
            state=torch.rand(8, 2),
        )

        with pytest.raises(
            ValueError,
            match=r"single-environment gyms \(num_envs=1\).*batch_size=8.*Set num_envs=1",
        ):
            wrapped.select_action(batched_obs)

        mock_model.select_action.assert_not_called()

    def test_propagates_reset_to_inference_model(self):
        """_wrap_policy propagates reset() to the underlying InferenceModel."""
        from physicalai.benchmark.gyms.benchmark import _wrap_policy
        from physicalai.inference.model import InferenceModel

        mock_model = MagicMock(spec=InferenceModel)
        mock_model.policy_name = "test_policy"
        _wrap_policy(mock_model).reset()

        mock_model.reset.assert_called_once_with()

    @pytest.mark.parametrize(
        ("gym_kind", "expected_cams", "expected_img_shape", "state_dim", "action_dim"),
        [
            ("pusht", ("image",), (1, 3, 96, 96), 2, 2),
            ("libero", ("image", "image2"), (1, 3, 256, 256), 8, 7),
            (
                "robocasa",
                ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"),
                (1, 3, 256, 256),
                16,
                12,
            ),
        ],
    )
    def test_gym_observation_flows_through_wrap_policy_and_benchmark(
        self,
        gym_kind: str,
        expected_cams: tuple[str, ...],
        expected_img_shape: tuple[int, ...],
        state_dim: int,
        action_dim: int,
    ):
        """PushT, Libero, and RoboCasa observations strip None entries and flow through Benchmark.evaluate."""
        import numpy as np

        from physicalai.benchmark.gyms.benchmark import _wrap_policy
        from physicalai.gyms.libero import LiberoGym
        from physicalai.gyms.pusht import PushTGym
        from physicalai.gyms.robocasa import DEFAULT_CAMERAS, RoboCasaGym
        from physicalai.inference.model import InferenceModel

        if gym_kind == "pusht":
            gym = PushTGym(camera_keys=list(expected_cams))
            try:
                obs, _ = gym.reset(seed=42)
            finally:
                gym.close()
        elif gym_kind == "libero":
            stub = LiberoGym.__new__(LiberoGym)
            stub.task_description = "pick up the black bowl"
            obs = stub.to_observation({
                "pixels": {cam: np.zeros((256, 256, 3), dtype=np.uint8) for cam in expected_cams},
                "agent_pos": np.zeros(state_dim, dtype=np.float64),
            })
        else:
            stub = RoboCasaGym.__new__(RoboCasaGym)
            stub.camera_names = list(DEFAULT_CAMERAS)
            stub.task_description = "close the fridge door"
            obs = stub.to_observation({
                "pixels": {cam: np.zeros((256, 256, 3), dtype=np.uint8) for cam in DEFAULT_CAMERAS},
                "agent_pos": np.zeros(state_dim, dtype=np.float32),
            })

        mock_model = MagicMock(spec=InferenceModel)
        mock_model.policy_name = f"{gym_kind}_plugin"
        mock_model.select_action.return_value = np.zeros(action_dim, dtype=np.float32)

        action = _wrap_policy(mock_model).select_action(obs)
        assert isinstance(action, torch.Tensor)
        assert action.shape == (action_dim,)

        sent = mock_model.select_action.call_args.args[0]
        assert set(sent.keys()) == {"images", "state", "task"}
        assert all(v is not None for v in sent.values())
        assert isinstance(sent["task"], list) and all(isinstance(t, str) for t in sent["task"])
        assert isinstance(sent["state"], np.ndarray) and sent["state"].shape == (1, state_dim)
        assert set(sent["images"].keys()) == set(expected_cams)
        assert all(isinstance(v, np.ndarray) and v.shape == expected_img_shape for v in sent["images"].values())

        step_actions: list[torch.Tensor] = []

        def _step(step_action: torch.Tensor):
            step_actions.append(step_action)
            return obs, 1.0, True, False, {"is_success": True}

        mock_env = MagicMock()
        mock_env.task_suite_name, mock_env.task_id, mock_env.task_name = gym_kind, 0, gym_kind
        mock_env.task_description = sent["task"][0]
        mock_env.get_max_episode_steps.return_value = 10
        mock_env.reset.return_value = (obs, {"is_success": False})
        mock_env.step.side_effect = _step

        mock_model.reset_mock()
        mock_model.select_action.return_value = np.zeros(action_dim, dtype=np.float32)
        results = Benchmark(gyms=[mock_env], num_episodes=1, max_steps=5).evaluate(
            mock_model,
            continue_on_error=False,
        )
        assert results.overall_success_rate == 100.0
        assert step_actions[0].shape == (action_dim,)
        mock_model.reset.assert_called_once_with()


class TestPushTBenchmark:
    """Tests for PushTBenchmark camera_keys and metadata handling."""

    @pytest.mark.parametrize(
        ("num_envs", "camera_keys", "expected_keys"),
        [
            (1, None, ["top"]),
            (1, ["image"], ["image"]),
            (2, ["image"], ["image"]),
        ],
    )
    def test_camera_keys_forwarded_and_sets_frame_key(
        self,
        num_envs: int,
        camera_keys: list[str] | None,
        expected_keys: list[str],
    ):
        b = PushTBenchmark(num_envs=num_envs, camera_keys=camera_keys)
        try:
            assert b.camera_keys == expected_keys
            assert b.frame_key == expected_keys[0]
            assert b.gyms[0].camera_keys == expected_keys  # type: ignore[attr-defined]
            obs, _ = b.gyms[0].reset(seed=42)
            assert isinstance(obs.images, dict)
            assert list(obs.images.keys()) == expected_keys
        finally:
            for gym in b.gyms:
                gym.close()

    def test_invalid_camera_keys_raises(self):
        with pytest.raises(ValueError, match="must not be empty"):
            PushTBenchmark(camera_keys=[])
        with pytest.raises(TypeError, match="not str"):
            PushTBenchmark(camera_keys="image")  # type: ignore[arg-type]

    def test_build_metadata_uses_actual_seed_and_num_episodes(self):
        b = PushTBenchmark(num_episodes=7, seed=12345)
        try:
            meta = b._build_metadata(MagicMock())
            assert meta["seed"] == 12345
            assert meta["num_episodes"] == 7
        finally:
            for gym in b.gyms:
                gym.close()

    def test_evaluate_pusht_benchmark_with_mock_inference_model(self):
        import numpy as np

        from physicalai.inference.model import InferenceModel

        mock_model = MagicMock(spec=InferenceModel)
        mock_model.policy_name = "lerobot_pusht"
        mock_model.select_action.return_value = np.zeros(2, dtype=np.float32)

        b = PushTBenchmark(num_episodes=2, max_steps=2, seed=777, camera_keys=["image"])
        try:
            results = b.evaluate(mock_model, continue_on_error=False)
        finally:
            for gym in b.gyms:
                gym.close()

        assert results.metadata["seed"] == 777
        assert results.metadata["num_episodes"] == 2
        assert mock_model.reset.call_count == 2
        assert mock_model.select_action.call_count == 4
        sent = mock_model.select_action.call_args.args[0]
        assert set(sent.keys()) == {"images", "state", "task"}
        assert list(sent["images"].keys()) == ["image"]

    def test_vectorized_pusht_benchmark_rejects_inference_model_with_value_error(self):
        """PushTBenchmark(num_envs=2).evaluate(InferenceModel) fails fast even with default continue_on_error=True."""
        from physicalai.inference.model import InferenceModel

        mock_model = MagicMock(spec=InferenceModel)
        mock_model.policy_name = "lerobot_pusht"

        b = PushTBenchmark(num_envs=2, num_episodes=2, max_steps=2)
        try:
            for kwargs in ({}, {"continue_on_error": False}):
                with pytest.raises(
                    ValueError,
                    match=r"single-environment gyms \(num_envs=1\).*batch_size=2.*Set num_envs=1",
                ):
                    b.evaluate(mock_model, **kwargs)
        finally:
            for gym in b.gyms:
                gym.close()

        mock_model.select_action.assert_not_called()

    def test_benchmark_evaluate_rejects_is_vectorized_gym_with_inference_model(self):
        """Benchmark.evaluate() fails fast when any gym advertises is_vectorized=True."""
        from physicalai.inference.model import InferenceModel

        mock_model = MagicMock(spec=InferenceModel)
        mock_model.policy_name = "test_policy"
        mock_gym = MagicMock()
        mock_gym.is_vectorized = True
        mock_gym.num_envs = 1

        with pytest.raises(
            ValueError,
            match=r"single-environment gyms \(num_envs=1\).*batch_size=>1.*Set num_envs=1",
        ):
            Benchmark(gyms=[mock_gym]).evaluate(mock_model)

        mock_model.select_action.assert_not_called()


class TestPolicyNameExtraction:
    """Tests for policy name extraction."""

    def test_policy_name_extraction_from_inference_model(self):
        """Test that _get_policy_name extracts policy_name from InferenceModel-like objects."""
        from physicalai.benchmark.gyms.benchmark import _get_policy_name

        class MockInferenceModel:
            def __init__(self):
                self.policy_name = "exported_act_policy"

            def select_action(self, observation):
                return torch.zeros(1, 7)

            def reset(self):
                pass

        model = MockInferenceModel()
        assert _get_policy_name(model, 0) == "exported_act_policy"
