# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PushT Gym Environment."""

from typing import Any

import gym_pusht  # noqa: F401
import torch

from physicalai.data.observation import Observation

from .gymnasium_gym import GymnasiumGym

DEFAULT_TASK_DESCRIPTION = "Push the T-shaped block onto the T-shaped target."


class PushTGym(GymnasiumGym):
    """Convenience wrapper for the PushT Gym environment.

    Examples:
        >>> env = PushTGym()
        >>> obs, info = env.reset()
        >>> action = env.sample_action()
        >>> obs, reward, terminated, truncated, info = env.step(action=action)

    Convert to observation:
        >>> env = PushTGym()
        >>> raw_obs = {
        ...     "pixels": np.random.rand(64,64,3).astype(np.float32),
        ...     "agent_pos": np.array([0.1,0.2], dtype=np.float32),
        ... }
        >>> obs = PushTGym.convert_raw_to_observation(raw_obs)
        or
        >>> obs = env.to_observation(raw_obs)
    """

    def __init__(
        self,
        gym_id: str = "gym_pusht/PushT-v0",
        obs_type: str = "pixels_agent_pos",
        device: str | torch.device = "cpu",
        task_description: str = DEFAULT_TASK_DESCRIPTION,
        camera_keys: list[str] | None = None,
        **gym_kwargs: Any,  # noqa: ANN401
    ) -> None:
        """Initialize the PushT Gym environment.

        Args:
            gym_id: Environment ID for ``gym.make``.
            obs_type: Requested observation type.
            device: Torch device.
            task_description: Language instruction attached to every
                observation (PushT has a single fixed task, unlike
                Libero/RoboCasa which vary per episode).
            camera_keys: Optional camera key names for ``Observation.images``.
                Defaults to ``["top"]``.
            **gym_kwargs: Additional gym keyword arguments.

        Raises:
            TypeError: If ``camera_keys`` is passed as a bare string.
            ValueError: If ``camera_keys`` is empty.
        """
        if isinstance(camera_keys, str):
            msg = "camera_keys must be a list of strings, not str"
            raise TypeError(msg)
        if camera_keys is not None and not camera_keys:
            msg = "camera_keys must not be empty"
            raise ValueError(msg)

        super().__init__(
            gym_id=gym_id,
            obs_type=obs_type,
            device=device,
            **gym_kwargs,
        )
        self.task_description = task_description
        self.camera_keys = list(camera_keys) if camera_keys is not None else ["top"]

    @classmethod
    def vectorize(
        cls,
        gym_id: str,
        num_envs: int,
        *,
        async_mode: bool = False,
        render_mode: str | None = "rgb_array",
        device: str | torch.device = "cpu",
        camera_keys: list[str] | None = None,
        **gym_kwargs: Any,  # noqa: ANN401
    ) -> "PushTGym":
        """Create a vectorized ``PushTGym`` wrapper for parallel environments.

        Args:
            gym_id: Gymnasium environment ID.
            num_envs: Number of environments to create.
            async_mode: Whether to run environments asynchronously.
            render_mode: Render mode for the environment.
            device: Torch device for returned tensors.
            camera_keys: Optional camera key names for ``Observation.images``.
            **gym_kwargs: Additional arguments forwarded to ``gym.make``.

        Returns:
            A vectorized ``PushTGym`` instance.

        Raises:
            TypeError: If ``camera_keys`` is a bare string or the created gym
                is not a ``PushTGym``.
            ValueError: If ``camera_keys`` is empty.
        """
        if isinstance(camera_keys, str):
            msg = "camera_keys must be a list of strings, not str"
            raise TypeError(msg)
        if camera_keys is not None and not camera_keys:
            msg = "camera_keys must not be empty"
            raise ValueError(msg)

        gym = super().vectorize(
            gym_id=gym_id,
            num_envs=num_envs,
            async_mode=async_mode,
            render_mode=render_mode,
            device=device,
            **gym_kwargs,
        )
        if not isinstance(gym, PushTGym):
            msg = f"Expected PushTGym instance, got {type(gym)}"
            raise TypeError(msg)
        if camera_keys is not None:
            gym.camera_keys = list(camera_keys)
        return gym

    def to_observation(
        self,
        raw_obs: dict[str, Any],
    ) -> Observation:
        """Wrap a raw PushT observation into an ``Observation``, with task text.

        Overrides the base (static-dispatch) ``to_observation`` so the
        instance's ``task_description`` can be attached -- mirrors
        ``LiberoGym``/``RoboCasaGym``.

        Args:
            raw_obs: Raw observation dict from the Gymnasium wrapper.

        Returns:
            ``Observation`` with ``images``, ``state``, and ``task`` set.
        """
        obs = self.convert_raw_to_observation(raw_obs=raw_obs, camera_keys=self.camera_keys)
        if self.task_description:
            obs.task = [self.task_description]  # pyrefly: ignore[bad-assignment]
        return obs.to_torch(device=self.device)

    @staticmethod
    def convert_raw_to_observation(
        raw_obs: dict[str, Any],
        camera_keys: list[str] | None = None,
    ) -> Observation:
        """Convert PushT observations into the standardized Observation format.

        Args:
            raw_obs: Normalized (batched) observation dict from GymnasiumWrapper.
                     Expected keys include:
                       - "pixels": np.ndarray[B,H,W,C]
                       - "agent_pos": np.ndarray[B,2]
            camera_keys: Optional camera identifiers.

        Returns:
            Observation: With images in BCHW format and state in [B,dim].

        Raises:
            TypeError: If ``camera_keys`` is passed as a bare string.
            ValueError: If ``camera_keys`` is empty.
        """
        if camera_keys is None:
            camera_keys = ["top"]
        elif isinstance(camera_keys, str):
            msg = "camera_keys must be a list of strings, not str"
            raise TypeError(msg)
        elif not camera_keys:
            msg = "camera_keys must not be empty"
            raise ValueError(msg)

        images: dict[str, torch.Tensor] | torch.Tensor | None = None
        state: torch.Tensor | None = None

        # Images: pixels[B,H,W,C] → [B,C,H,W], float32
        if "pixels" in raw_obs:
            pixels = raw_obs["pixels"]

            if not isinstance(pixels, torch.Tensor):
                pixels = torch.from_numpy(pixels)

            if pixels.dtype not in {torch.float32, torch.float16}:
                original_dtype = pixels.dtype
                pixels = pixels.float()
                if original_dtype == torch.uint8:
                    pixels /= 255.0

            if pixels.ndim == 4 and pixels.shape[-1] in {1, 3, 4}:  # noqa: PLR2004
                pixels = pixels.permute(0, 3, 1, 2)

            images = {camera_keys[0]: pixels}

        # State agent_pos[B,2]
        state_keys = ["agent_pos", "state"]
        for key in state_keys:
            if key in raw_obs:
                state_data = raw_obs[key]

                if not isinstance(state_data, torch.Tensor):
                    state_data = torch.from_numpy(state_data)

                if state_data.dtype != torch.float32:
                    state_data = state_data.float()

                state = state_data
                break

        return Observation(images=images, state=state)  # type: ignore[arg-type]
