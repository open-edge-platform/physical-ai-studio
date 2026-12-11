# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for rollout functionality."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch

from physicalai.gyms import PushTGym, GymnasiumGym
from physicalai.eval import rollout


@pytest.fixture
def env_pusht():
    """PushT Gym fixture."""
    return PushTGym()


@pytest.fixture
def env_cartpole():
    """CartPole env fixture."""
    return GymnasiumGym("CartPole-v1")


@pytest.fixture
def env_cartpole_vec():
    """Vectorized CartPole env fixture."""
    return GymnasiumGym.vectorize("CartPole-v1", num_envs=3)


def _policy_from_env(env, dummy_policy):
    """Create a dummy policy matching an environment's action space."""
    action = env.sample_action()
    assert action.ndim == 2
    action_shape = tuple(action.shape[1:])
    action_dtype = action.dtype
    action_max = 1 if action_dtype in (torch.int64, torch.int32) else None
    action_min = 0 if action_dtype in (torch.int64, torch.int32) else None
    return dummy_policy.create(
        action_shape=action_shape,
        action_dtype=action_dtype,
        action_max=action_max,
        action_min=action_min,
    )


class TestRollout:
    """Tests for rollout with dynamic action shape."""

    @pytest.mark.parametrize(
        "env_fixture, policy_env_fixture",
        [
            ("env_pusht", "env_pusht"),
            ("env_cartpole", "env_cartpole"),
            ("env_cartpole_vec", "env_cartpole_vec"),
        ]
    )
    def test_rollout_executes_successfully(self, request, dummy_policy, env_fixture, policy_env_fixture):
        env = request.getfixturevalue(env_fixture)
        policy_env = request.getfixturevalue(policy_env_fixture)

        policy = _policy_from_env(policy_env, dummy_policy)

        result = rollout(env=env, policy=policy, seed=42, max_steps=5, return_observations=False)

        assert "episode_length" in result
        assert "sum_reward" in result
        assert "max_reward" in result

    @pytest.mark.parametrize(
        "env_fixture",
        ["env_pusht", "env_cartpole", "env_cartpole_vec"],
    )
    def test_rollout_return_types(self, request, dummy_policy, env_fixture):
        """Rollout returns correct types."""
        env = request.getfixturevalue(env_fixture)

        policy = _policy_from_env(env, dummy_policy)

        result = rollout(env=env, policy=policy, seed=42, max_steps=5, return_observations=False)

        assert isinstance(result["episode_length"], int)
        assert isinstance(result["sum_reward"], (float, torch.Tensor))

    @pytest.mark.parametrize(
        ("recorder_frame_key", "expected_frame_key"),
        [(None, "wrist"), ("top", "top")],
    )
    def test_video_recorder_frame_key(
        self,
        env_pusht,
        dummy_policy,
        recorder_frame_key,
        expected_frame_key,
    ) -> None:
        """Video recording uses an explicit key or falls back to the rollout key."""
        policy = _policy_from_env(env_pusht, dummy_policy)
        video_recorder = MagicMock(frame_key=recorder_frame_key, caption=None)

        with patch("physicalai.eval.rollout.functional._collect_frame", return_value=None) as collect_frame:
            rollout(
                env=env_pusht,
                policy=policy,
                seed=42,
                max_steps=1,
                frame_key="wrist",
                video_recorder=video_recorder,
            )

        assert collect_frame.call_args.args[1] == expected_frame_key


# ============================================================================ #
# _collect_frame Tests                                                         #
# ============================================================================ #


class TestCollectFrame:
    """Tests for _collect_frame handling of different image types."""

    def test_collect_frame_tensor_single_camera(self) -> None:
        """Test _collect_frame with a single-camera Tensor observation."""
        from physicalai.data import Observation
        from physicalai.eval.rollout.functional import _collect_frame

        # Single camera: images is a Tensor [1, C, H, W]
        images = torch.rand(1, 3, 96, 96)
        obs = Observation(state=torch.randn(1, 4), images=images)
        frame = _collect_frame(obs, "camera")

        assert frame is not None
        assert frame.shape == (96, 96, 3)  # H, W, C after permute

    def test_collect_frame_ndarray_single_camera(self) -> None:
        """Test _collect_frame with a single-camera numpy ndarray observation."""
        import numpy as np

        from physicalai.data import Observation
        from physicalai.eval.rollout.functional import _collect_frame

        images = np.random.rand(1, 3, 96, 96).astype(np.float32)
        obs = Observation(state=torch.randn(1, 4), images=images)
        frame = _collect_frame(obs, "camera")

        assert frame is not None
        assert frame.shape == (96, 96, 3)

    def test_collect_frame_dict_multi_camera(self) -> None:
        """Test _collect_frame with a dict of images (multiple cameras)."""
        from physicalai.data import Observation
        from physicalai.eval.rollout.functional import _collect_frame

        images = {
            "top": torch.rand(1, 3, 64, 64),
            "wrist": torch.rand(1, 3, 64, 64),
        }
        obs = Observation(state=torch.randn(1, 4), images=images)

        frame = _collect_frame(obs, "top")
        assert frame is not None
        assert frame.shape == (64, 64, 3)

    def test_collect_frame_dict_missing_key(self) -> None:
        """Test _collect_frame returns None for missing key in dict."""
        from physicalai.data import Observation
        from physicalai.eval.rollout.functional import _collect_frame

        images = {"top": torch.rand(1, 3, 64, 64)}
        obs = Observation(state=torch.randn(1, 4), images=images)

        frame = _collect_frame(obs, "nonexistent")
        assert frame is None

    def test_collect_frame_no_images(self) -> None:
        """Test _collect_frame returns None when images is None."""
        from physicalai.data import Observation
        from physicalai.eval.rollout.functional import _collect_frame

        obs = Observation(state=torch.randn(1, 4), images=None)
        frame = _collect_frame(obs, "camera")
        assert frame is None

    def test_collect_frame_unsupported_type(self) -> None:
        """Test _collect_frame returns None for unsupported image type."""
        from physicalai.data import Observation
        from physicalai.eval.rollout.functional import _collect_frame

        obs = Observation(state=torch.randn(1, 4), images="not_an_image")
        frame = _collect_frame(obs, "camera")
        assert frame is None


# ============================================================================ #
# episode_index / rollout_idx forwarding Tests                                 #
# ============================================================================ #


class _SpyGym:
    """Minimal Gym that records the kwargs passed to ``reset``.

    Terminates every episode after a single step so rollouts stay tiny.
    """

    def __init__(self, batch_size: int = 1, action_dim: int = 2) -> None:
        self.reset_calls: list[dict] = []
        self.max_steps = 100
        self._batch_size = batch_size
        self._action_dim = action_dim

    def _obs(self):
        from physicalai.data import Observation

        return Observation(state=torch.zeros(self._batch_size, 4))

    def reset(self, *, seed=None, episode_index=0, **_kwargs):
        self.reset_calls.append({"seed": seed, "episode_index": episode_index})
        return self._obs(), {}

    def step(self, _action):
        reward = torch.zeros(self._batch_size)
        terminated = torch.ones(self._batch_size, dtype=torch.bool)  # end after 1 step
        truncated = torch.zeros(self._batch_size, dtype=torch.bool)
        info = {"is_success": True}
        return self._obs(), reward, terminated, truncated, info

    def close(self) -> None:
        pass

    def sample_action(self) -> torch.Tensor:
        return torch.zeros(self._batch_size, self._action_dim)

    def to_observation(self, raw_obs):
        return raw_obs


class TestEpisodeIndexForwarding:
    """Tests that rollout_idx flows through as env.reset(episode_index=...)."""

    def test_setup_rollout_forwards_rollout_idx(self, dummy_policy) -> None:
        """setup_rollout passes rollout_idx as episode_index to env.reset."""
        from physicalai.eval.rollout.functional import setup_rollout

        env = _SpyGym()
        setup_rollout(env, dummy_policy, seed=1, max_steps=5, rollout_idx=7)

        assert env.reset_calls == [{"seed": 1, "episode_index": 7}]

    def test_rollout_forwards_rollout_idx(self, dummy_policy) -> None:
        """rollout forwards rollout_idx down to env.reset."""
        from physicalai.eval import rollout

        env = _SpyGym()
        rollout(env=env, policy=dummy_policy, seed=0, max_steps=1, rollout_idx=3)

        assert env.reset_calls[0]["episode_index"] == 3

    def test_rollout_default_rollout_idx_is_zero(self, dummy_policy) -> None:
        """rollout defaults episode_index to 0 when rollout_idx is omitted."""
        from physicalai.eval import rollout

        env = _SpyGym()
        rollout(env=env, policy=dummy_policy, seed=0, max_steps=1)

        assert env.reset_calls[0]["episode_index"] == 0

    def test_evaluate_policy_increments_episode_index(self, dummy_policy) -> None:
        """evaluate_policy resets with episode_index 0, 1, 2 across episodes."""
        from physicalai.eval.rollout.functional import evaluate_policy

        env = _SpyGym()
        evaluate_policy(env, dummy_policy, n_episodes=3, start_seed=100, max_steps=1)

        episode_indices = [call["episode_index"] for call in env.reset_calls]
        assert episode_indices == [0, 1, 2]

    def test_evaluate_policy_episode_index_aligned_with_seed(self, dummy_policy) -> None:
        """episode_index stays aligned with seed offset (guards off-by-one)."""
        from physicalai.eval.rollout.functional import evaluate_policy

        env = _SpyGym()
        start_seed = 100
        evaluate_policy(env, dummy_policy, n_episodes=3, start_seed=start_seed, max_steps=1)

        for call in env.reset_calls:
            assert call["episode_index"] == call["seed"] - start_seed

    def test_evaluate_policy_episode_index_without_seed(self, dummy_policy) -> None:
        """episode_index still increments when start_seed is None."""
        from physicalai.eval.rollout.functional import evaluate_policy

        env = _SpyGym()
        evaluate_policy(env, dummy_policy, n_episodes=3, start_seed=None, max_steps=1)

        episode_indices = [call["episode_index"] for call in env.reset_calls]
        seeds = [call["seed"] for call in env.reset_calls]
        assert episode_indices == [0, 1, 2]
        assert seeds == [None, None, None]

    def test_evaluate_policy_vectorized_indexes_rollouts_not_episodes(self, dummy_policy) -> None:
        """With a batched env one rollout covers all episodes -> single reset at index 0."""
        from physicalai.eval.rollout.functional import evaluate_policy

        env = _SpyGym(batch_size=3)
        evaluate_policy(env, dummy_policy, n_episodes=3, start_seed=0, max_steps=1)

        episode_indices = [call["episode_index"] for call in env.reset_calls]
        assert episode_indices == [0]


class _ActionRecordingGym(_SpyGym):
    """Minimal Gym that records the exact tensor passed into ``step``."""

    def __init__(self, batch_size: int = 1, action_dim: int = 1) -> None:
        super().__init__(batch_size=batch_size, action_dim=action_dim)
        self.step_actions: list[torch.Tensor] = []

    def step(self, action):
        self.step_actions.append(action)
        return super().step(action)


class TestActionShapeGuard:
    """Tests for run_rollout_loop action batch-dimension squeeze guard."""

    @pytest.mark.parametrize(
        ("batch_size", "policy_device", "raw_action", "expected_step_shape", "expected_result_shape"),
        [
            (1, None, torch.tensor([0.5]), (1,), (1, 1)),
            (1, torch.device("cpu"), torch.tensor([[0.5]]), (1,), (1, 1, 1)),
            (1, None, torch.tensor([0.1, 0.2, 0.3]), (3,), (1, 3)),
            (3, torch.device("cpu"), torch.zeros(3, 1), (3, 1), (1, 3, 1)),
        ],
        ids=["1d-single-dim", "2d-single-batch", "1d-multi-dim", "batched"],
    )
    def test_step_action_shape_guard(
        self,
        batch_size: int,
        policy_device: torch.device | None,
        raw_action: torch.Tensor,
        expected_step_shape: tuple[int, ...],
        expected_result_shape: tuple[int, ...],
    ) -> None:
        """run_rollout_loop squeezes (1, D) -> (D,) without collapsing 1-D (1,) to scalar."""
        policy = MagicMock()
        policy.device = policy_device
        policy.select_action.return_value = raw_action

        env = _ActionRecordingGym(batch_size=batch_size, action_dim=raw_action.shape[-1])
        result = rollout(env=env, policy=policy, seed=0, max_steps=1)

        assert env.step_actions[0].shape == expected_step_shape
        assert env.step_actions[0].ndim == len(expected_step_shape)
        assert result["action"].shape == expected_result_shape

    def test_wrapped_inference_model_1d_action_flows_through_rollout(self) -> None:
        """Wrapped InferenceModel returning shape (1,) preserves (1,) in env.step()."""
        import numpy as np

        from physicalai.benchmark.gyms.benchmark import _wrap_policy
        from physicalai.inference.model import InferenceModel

        mock_model = MagicMock(spec=InferenceModel)
        mock_model.policy_name = "one_dim_policy"
        mock_model.select_action.return_value = np.array([0.25], dtype=np.float32)

        env = _ActionRecordingGym(batch_size=1, action_dim=1)
        result = rollout(env=env, policy=_wrap_policy(mock_model), seed=0, max_steps=1)

        assert env.step_actions[0].ndim == 1
        assert env.step_actions[0].shape == (1,)
        assert torch.allclose(env.step_actions[0], torch.tensor([0.25], dtype=torch.float32))
        assert result["action"].shape == (1, 1)
