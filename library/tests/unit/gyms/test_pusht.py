# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit Tests - PushT Gym."""

import numpy as np
import pytest
import torch

from physicalai.data.observation import Observation
from physicalai.gyms import PushTGym
from tests.unit.gyms.base import BaseTestGym


class TestPushTGym(BaseTestGym):
    """
    Tests the specific implementation of the PushTGym wrapper.
    """

    def setup_env(self):
        """Sets up the PushTGym environment for testing."""
        self.env = PushTGym()

    def test_pushtgym_default_parameters(self):
        """
        Tests if PushTGym initializes with the correct default parameters.
        """
        # The env is already created by the setup_env fixture
        assert self.env._env.spec.id == "gym_pusht/PushT-v0"

    def test_pushtgym_custom_parameters(self):
        """
        Tests if PushTGym can be initialized with custom parameters.
        """
        self.env.close()
        self.env = PushTGym(
            obs_type="state",
        )

    def test_convert_raw_observation_with_pixels_and_state(self):
        """Test PushTGym.convert_raw_observation() with typical PushT observation."""
        raw_obs = {
            "pixels": (np.random.rand(1, 480, 640, 3) * 255).astype(np.uint8),
            "agent_pos": np.array([[0.5, 0.3]], dtype=np.float32),
        }

        obs = PushTGym.convert_raw_to_observation(raw_obs)

        assert isinstance(obs, Observation)
        assert obs.images is not None
        assert obs.state is not None
        assert isinstance(obs.images, dict)
        assert "top" in obs.images
        assert obs.images["top"].shape == (1, 3, 480, 640)  # Batched, CHW
        assert obs.state.shape == (1, 2)  # Batched state  # type: ignore[attr-defined]
        assert obs.images["top"].dtype == torch.float32
        assert torch.max(obs.images["top"]) <= 1.0

    def test_to_observation_delegates_to_static_method(self):
        """Test that instance method delegates to static method."""
        raw_obs = {
            "pixels": np.random.rand(64, 64, 3).astype(np.float32),
            "agent_pos": np.array([0.1, 0.2], dtype=np.float32),
        }

        # Both methods should produce same result
        static_result = PushTGym.convert_raw_to_observation(raw_obs)
        instance_result = self.env.to_observation(raw_obs)

        assert isinstance(static_result, Observation)
        assert isinstance(instance_result, Observation)
        assert static_result.images["top"].shape == instance_result.images["top"].shape  # type: ignore[attr-defined]
        assert static_result.state.shape == instance_result.state.shape  # type: ignore[attr-defined]


def test_state_only_obs():
    """Test we can convert with only position."""
    raw_obs = {"agent_pos": np.array([[0.4, 0.7]], dtype=np.float32)}
    obs = PushTGym.convert_raw_to_observation(raw_obs)

    assert obs.images is None
    assert obs.state.shape == (1, 2)


def test_pixels_only_obs():
    """Test that we can convert only pixels"""
    raw_obs = {"pixels": np.random.rand(1, 32, 32, 3).astype(np.float32)}
    obs = PushTGym.convert_raw_to_observation(raw_obs)

    assert isinstance(obs.images, dict)
    assert obs.images["top"].shape == (1, 3, 32, 32)
    assert obs.state is None


class TestPushTGymCameraKeys:
    """Tests for configurable camera_keys on PushTGym."""

    @pytest.mark.parametrize(("camera_keys", "expected"), [(None, ["top"]), (["image"], ["image"])])
    def test_camera_keys_propagates_through_reset_and_step(self, camera_keys, expected):
        """camera_keys defaults to ['top'] and propagates through reset() and step()."""
        gym = PushTGym(camera_keys=camera_keys)
        try:
            assert gym.camera_keys == expected
            obs, _ = gym.reset(seed=42)
            assert isinstance(obs.images, dict) and list(obs.images.keys()) == expected
            assert obs.images[expected[0]].shape == (1, 3, 96, 96)
            assert obs.state is not None and obs.state.shape == (1, 2)
            assert isinstance(obs.task, list)

            step_obs, *_ = gym.step(gym.sample_action())
            assert isinstance(step_obs.images, dict) and list(step_obs.images.keys()) == expected
        finally:
            gym.close()

    @pytest.mark.parametrize(("bad_keys", "exc", "match"), [([], ValueError, "must not be empty"), ("image", TypeError, "not str")])
    def test_invalid_camera_keys_rejected(self, bad_keys, exc, match):
        """Empty list or bare string camera_keys fails fast across all entrypoints."""
        raw_obs = {"pixels": np.zeros((1, 32, 32, 3), dtype=np.float32)}
        with pytest.raises(exc, match=match):
            PushTGym(camera_keys=bad_keys)  # type: ignore[arg-type]
        with pytest.raises(exc, match=match):
            PushTGym.convert_raw_to_observation(raw_obs, camera_keys=bad_keys)  # type: ignore[arg-type]
        with pytest.raises(exc, match=match):
            PushTGym.vectorize("gym_pusht/PushT-v0", num_envs=2, camera_keys=bad_keys)  # type: ignore[arg-type]

    def test_vectorize_forwards_camera_keys(self):
        """PushTGym.vectorize applies custom camera_keys without passing it to gym.make."""
        gym = PushTGym.vectorize(
            "gym_pusht/PushT-v0",
            num_envs=2,
            obs_type="pixels_agent_pos",
            camera_keys=["image"],
        )
        try:
            assert gym.camera_keys == ["image"]
            obs, _ = gym.reset(seed=42)
            assert obs.batch_size == 2
            assert isinstance(obs.images, dict) and list(obs.images.keys()) == ["image"]
        finally:
            gym.close()
