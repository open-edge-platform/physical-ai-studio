# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""StarVLA inference worker, importable only inside its isolated framework environment."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
from starvla_worker_common import (
    PACKAGE_CHECKPOINT,
    WORLD_MODELS,
    restore_qwen3_vl_hidden_states,
    restrict_remote_code,
    trained_with_state,
    use_fast_tokenizer,
)

_ACTION_RANK = 3


class Policy:
    """Use upstream model construction and training-time normalization, not host reimplementations."""

    def __init__(self, artifact: Path, descriptor: dict[str, Any], device: str) -> None:
        """Load a data-only checkpoint and check the complete robot mapping.

        Raises:
            ValueError: If model metadata, device, or robot mapping is unsupported.
        """
        restrict_remote_code()
        restore_qwen3_vl_hidden_states()
        import torch
        from deployment.model_server.policy_wrapper import PolicyServerWrapper
        from omegaconf import OmegaConf

        if descriptor.get("checkpoint") != PACKAGE_CHECKPOINT:
            msg = f"Package checkpoint must be {PACKAGE_CHECKPOINT!r}."
            raise ValueError(msg)
        artifact_root = artifact.resolve(strict=True)
        expected_checkpoint = artifact_root / PACKAGE_CHECKPOINT
        checkpoint = expected_checkpoint.resolve(strict=True)
        if checkpoint != expected_checkpoint or not checkpoint.is_file():
            msg = "Invalid checkpoint path or format."
            raise ValueError(msg)
        cfg = OmegaConf.load(artifact / "model" / "config.yaml")
        # The host validated the descriptor's framework and started its environment.
        if cfg.framework.name != descriptor["policy"]:
            msg = "The package's checkpoint config and descriptor name different StarVLA frameworks."
            raise ValueError(msg)
        if device == "auto":
            device = "cuda"
        if not device.startswith("cuda") or not torch.cuda.is_available():
            msg = "StarVLA inference requires CUDA."
            raise ValueError(msg)
        # Upstream picks its VLM, and enables action tokens, by substrings of this folder name.
        folder = descriptor.get("backbone", "Qwen3-VL")
        backbone = (artifact / folder).resolve(strict=True)
        # World-model frameworks load their backbone from framework.world_model.base_wm.
        world_models = {name for name, _pipeline in WORLD_MODELS.values()}
        key = "framework.world_model.base_wm" if folder in world_models else "framework.qwenvl.base_vlm"
        if descriptor.get("fast_tokenizer"):
            use_fast_tokenizer((artifact / descriptor["fast_tokenizer"]).resolve(strict=True))
        self.wrapper = PolicyServerWrapper(
            str(checkpoint),
            device=device,
            unnorm_key=descriptor["unnorm_key"],
            config_overrides=[f"{key}={backbone}"],
        )
        self.processor = self.wrapper.get_norm_processor()
        self.io = descriptor["io"]
        # Feed state only if training did: StarVLA packs it only with include_state.
        self.uses_state = trained_with_state(cfg.datasets.vla_data) and bool(self.processor.state_keys)
        check_mapping(self.io, self.processor, uses_state=self.uses_state)
        # The wrapper deliberately does not infer image order. Check it against training.
        from deployment.model_server.policy_norm_processor import (
            _resolve_robot_type,  # ruff: ignore[import-private-name]  # Pinned wrapper resolution.
        )
        from starVLA.dataloader.gr00t_lerobot.registry import ROBOT_TYPE_CONFIG_MAP

        data_config = ROBOT_TYPE_CONFIG_MAP[_resolve_robot_type(OmegaConf.to_container(cfg), descriptor["unnorm_key"])]
        if list(self.io["cameras"]) != list(data_config.video_keys):
            msg = "Package camera count/order differs from the training DataConfig."
            raise ValueError(msg)
        check_single_step(data_config)

    def predict(self, message: dict[str, Any]) -> dict[str, np.ndarray]:
        """Normalize raw states with training transforms and unnormalize native actions.

        Returns:
            Unnormalized action groups in training DataConfig order.

        Raises:
            TypeError: If a state transform needs an unsupported inference path.
            ValueError: If the model returns invalid action dimensions.
        """
        import torch
        from PIL import Image
        from starVLA.dataloader.gr00t_lerobot.transform.state_action import StateActionToTensor, StateActionTransform

        if "seed" in message:
            seed = int(message["seed"])
            random.seed(seed)
            np.random.seed(seed % 2**32)  # ruff: ignore[numpy-legacy-random]  # Seed upstream's global RNG.
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        example = {
            "image": [Image.fromarray(message["video"][key]) for key in self.io["cameras"]],
            "lang": message["task"],
        }
        if self.uses_state:
            state = {key: np.asarray(value, dtype=np.float32) for key, value in message["state"].items()}
            for transform in self.processor.transform.transforms:
                if not any(key.startswith("state.") for key in transform.apply_to):
                    continue
                if not isinstance(transform, (StateActionToTensor, StateActionTransform)):
                    msg = "Unsupported state transform; add an explicit inference implementation before deploying."
                    raise TypeError(msg)
                state = transform(state)
            example["state"] = np.concatenate([np.asarray(state[key]) for key in self.processor.state_keys], axis=-1)
        with torch.inference_mode():
            actions = self.wrapper.predict_action(examples=[example])["actions"]
        expected_width = sum(self.processor.action_key_dims.values())
        if actions.ndim != _ACTION_RANK or actions.shape[0] != 1 or actions.shape[2] != expected_width:
            msg = "Model returned an invalid action chunk."
            raise ValueError(msg)
        result = {}
        cursor = 0
        for key in self.processor.action_keys:
            width = self.processor.action_key_dims[key]
            result[key] = actions[0, :, cursor : cursor + width]
            cursor += width
        return result


def check_single_step(data_config: Any) -> None:  # ruff: ignore[any-type]  # Upstream DataConfig.
    """Refuse a training DataConfig that feeds the model more than the current observation and state.

    Raises:
        ValueError: If the DataConfig uses an observation or state history.
    """
    for label in ("observation_indices", "state_indices"):
        indices = getattr(data_config, label, None) or [0]  # Some DataConfigs (oxe_bridge) set None.
        if list(indices) != [0]:
            msg = "Observation-history checkpoints are not supported."
            raise ValueError(msg)


def check_mapping(io: dict[str, Any], processor: Any, *, uses_state: bool) -> None:  # ruff: ignore[any-type]
    """Check the package's robot mapping against the checkpoint's training DataConfig.

    A checkpoint trained without proprioceptive state ignores any state mapping; packages
    exported before the plugin followed ``include_state`` still carry one.

    Raises:
        ValueError: If action keys or widths, or the state the checkpoint was trained on, differ.
    """
    labels = [("action", processor.action_key_dims)]
    if uses_state:
        if not io["state"]:
            msg = "The checkpoint was trained with proprioceptive state (include_state); the package maps none."
            raise ValueError(msg)
        labels.append(("state", processor.state_key_dims))
    for label, dimensions in labels:
        widths = {key: end - start for key, (start, end) in io[label].items()}
        if widths != dict(dimensions):
            msg = f"Package {label} keys or widths differ from the checkpoint DataConfig."
            raise ValueError(msg)


class InferenceHandler:
    """Stateful ``physicalai.isolate`` worker handler delegating to :class:`Policy`."""

    def __init__(self) -> None:
        """Start without a loaded policy."""
        self._policy: Policy | None = None

    def load(self, artifact: str, descriptor: dict[str, Any], device: str) -> dict[str, Any]:
        """Load a validated StarVLA package into this worker.

        Returns:
            Empty metadata dictionary on success.
        """
        self._policy = Policy(Path(artifact), descriptor, device)
        return {}

    def predict(
        self,
        video: dict[str, np.ndarray],
        state: dict[str, np.ndarray],
        task: str,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run one prediction and return named action groups.

        Returns:
            Dictionary containing ``"actions"``.

        Raises:
            RuntimeError: If :meth:`load` has not been called.
        """
        if self._policy is None:
            msg = "Load a StarVLA package before predicting."
            raise RuntimeError(msg)
        message: dict[str, Any] = {"video": video, "state": state, "task": task}
        if seed is not None:
            message["seed"] = seed
        return {"actions": self._policy.predict(message)}

    def reset(self) -> dict[str, Any]:
        """Acknowledge an episode reset; upstream ``predict_action`` is stateless.

        Returns:
            Empty dictionary.

        Raises:
            RuntimeError: If :meth:`load` has not been called.
        """
        if self._policy is None:
            msg = "Load a StarVLA package before resetting."
            raise RuntimeError(msg)
        return {}
