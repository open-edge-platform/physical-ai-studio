# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Runtime adapter for native LeRobot policy folders."""

from __future__ import annotations

import inspect
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from physicalai.inference.adapters.base import RuntimeAdapter
from physicalai.inference.adapters.registry import adapter_registry
from physicalai.inference.callbacks.base import Callback

from physicalai_lerobot_policy_plugin.validation import (
    require_supported_policy,
    validate_peft_adapter_config,
    validate_processor_configs,
)

_IMAGE_RANK_2 = 2
_IMAGE_RANK_3 = 3
_IMAGE_RANK_4 = 4
_CHANNEL_COUNTS = {1, 3, 4}


@adapter_registry.register("lerobot", extensions=(".lerobot",))
class LeRobotRuntimeAdapter(RuntimeAdapter):
    """Load and run policies from LeRobot's native ``pretrained_model`` layout."""

    def __init__(self, device: str = "cpu") -> None:
        """Initialize the adapter for LeRobot inference.

        Args:
            device: Torch device string selected by Runtime or the caller.
        """
        super().__init__(device=device)
        self._policy: object | None = None
        self._preprocessor: object | None = None
        self._postprocessor: object | None = None

    def default_device(self) -> str:  # ruff: ignore[no-self-use]
        """Select the native LeRobot default device.

        Returns:
            Device string chosen by LeRobot's device helper.
        """
        from lerobot.utils.device_utils import auto_select_torch_device  # ruff: ignore[import-outside-top-level]

        return str(auto_select_torch_device())

    def load(self, model_path: Path | str) -> None:
        """Load a native policy and its saved LeRobot processors.

        Args:
            model_path: Runtime's LeRobot artifact directory.

        Raises:
            FileNotFoundError: If the artifact, native config, or a processor file is missing.
        """
        model_path = Path(model_path).expanduser()
        if not model_path.is_dir():
            msg = f"LeRobot model directory not found: {model_path}"
            raise FileNotFoundError(msg)
        native_dir = _native_model_directory(model_path)
        # Check the policy type and saved processors before LeRobot parses or imports anything.
        require_supported_policy(_config_policy_type(native_dir / "config.json"))
        validate_processor_configs(native_dir)
        is_peft = (native_dir / "adapter_config.json").exists() or (native_dir / "adapter_config.json").is_symlink()
        if is_peft:
            validate_peft_adapter_config(native_dir)

        from lerobot.configs.policies import PreTrainedConfig  # ruff: ignore[import-outside-top-level]
        from lerobot.policies import make_pre_post_processors  # ruff: ignore[import-outside-top-level]
        from lerobot.policies.factory import get_policy_class  # ruff: ignore[import-outside-top-level]

        config = PreTrainedConfig.from_pretrained(
            native_dir,
            cli_overrides=[f"--device={self.device}"],
        )
        require_supported_policy(getattr(config, "type", None))

        policy_class = get_policy_class(config.type)
        policy = (
            _load_peft_policy(native_dir, config, policy_class)
            if is_peft
            else policy_class.from_pretrained(native_dir, config=config)
        )
        policy.to(self.device).eval()
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=str(native_dir),
            preprocessor_overrides={"device_processor": {"device": self.device}},
        )

        self._policy = policy
        self._preprocessor = preprocessor
        self._postprocessor = postprocessor

    def predict(self, inputs: dict[str, Any]) -> dict[str, np.ndarray]:
        """Run LeRobot preprocessing, stateful action selection, and postprocessing.

        Args:
            inputs: Runtime observation mapping with state, image, and task values.

        Returns:
            Runtime action output as a NumPy array.

        Raises:
            RuntimeError: If the model has not been loaded.
            TypeError: If LeRobot's action selector does not return a tensor.
        """
        if self._policy is None or self._preprocessor is None or self._postprocessor is None:
            msg = "LeRobot model not loaded. Call load() first."
            raise RuntimeError(msg)

        batch = _to_lerobot_batch(inputs, self.device)
        preprocess = self._preprocessor
        select_action = getattr(self._policy, "select_action", None)
        postprocess = self._postprocessor
        if not callable(preprocess) or not callable(select_action) or not callable(postprocess):
            msg = "LeRobot policy and processor pipelines must be callable."
            raise TypeError(msg)
        with torch.inference_mode():
            processed = preprocess(batch)
            action = select_action(processed)
            action = postprocess(action)
        if not isinstance(action, torch.Tensor):
            msg = f"LeRobot select_action() must return a tensor, got {type(action).__name__}."
            raise TypeError(msg)
        action = action.detach().to("cpu")
        if action.dtype == torch.bfloat16:
            action = action.to(torch.float32)
        return {"action": action.numpy()}

    def reset(self) -> None:
        """Reset policy queues/history and LeRobot processor state."""
        for component in (self._policy, self._preprocessor, self._postprocessor):
            reset = getattr(component, "reset", None)
            if callable(reset):
                reset()

    @property
    def input_names(self) -> list[str]:
        """Input names are empty so Runtime passes the structured observation unchanged.

        Raises:
            RuntimeError: If the model has not been loaded.
        """
        if self._policy is None:
            msg = "LeRobot model not loaded. Call load() first."
            raise RuntimeError(msg)
        return []

    @property
    def output_names(self) -> list[str]:
        """Action output name after loading.

        Raises:
            RuntimeError: If the model has not been loaded.
        """
        if self._policy is None:
            msg = "LeRobot model not loaded. Call load() first."
            raise RuntimeError(msg)
        return ["action"]


def _native_model_directory(artifact_path: Path) -> Path:
    """Resolve the packaged native folder while rejecting escaping paths.

    Args:
        artifact_path: Runtime artifact returned by its suffix lookup.

    Returns:
        Resolved LeRobot native model directory.

    Raises:
        FileNotFoundError: If the native model config is missing.
        ValueError: If the model path escapes the artifact directory.
    """
    artifact_parent = artifact_path.parent.resolve(strict=True)
    artifact_root = artifact_path.resolve(strict=True)
    if not artifact_root.is_relative_to(artifact_parent):
        msg = "LeRobot artifact directory escapes its Runtime export directory."
        raise ValueError(msg)
    nested = artifact_path / "pretrained_model"
    if nested.is_symlink():
        msg = "LeRobot pretrained_model directory cannot be a symbolic link."
        raise ValueError(msg)
    nested_ema = artifact_path / "pretrained_model_ema"
    if nested.is_dir():
        native_dir = nested.resolve(strict=True)
    elif not (artifact_root / "config.json").is_file() and (nested_ema.is_dir() or nested_ema.is_symlink()):
        if nested_ema.is_symlink():
            msg = "LeRobot pretrained_model_ema directory cannot be a symbolic link."
            raise ValueError(msg)
        native_dir = nested_ema.resolve(strict=True)
    else:
        native_dir = artifact_root
    if not native_dir.is_relative_to(artifact_root):
        msg = "LeRobot pretrained_model directory escapes its Runtime artifact folder."
        raise ValueError(msg)
    if not native_dir.is_dir() or not (native_dir / "config.json").is_file():
        msg = f"LeRobot config.json not found in {native_dir}."
        raise FileNotFoundError(msg)
    if any(path.is_symlink() for path in native_dir.rglob("*")):
        msg = "LeRobot model folders containing symbolic links are not supported."
        raise ValueError(msg)
    return native_dir


def _load_peft_policy(
    native_dir: Path,
    config: object,
    policy_class: Any,  # ruff: ignore[any-type]
) -> Any:  # ruff: ignore[any-type]
    """Load a PEFT-adapted LeRobot policy from its base model and adapter weights.

    Returns:
        Instantiated ``PeftModel`` wrapping the loaded base policy.

    Raises:
        ModuleNotFoundError: If the ``peft`` package is not installed.
        ValueError: If ``adapter_config.json`` lacks ``base_model_name_or_path``.
    """
    try:
        from peft import PeftConfig, PeftModel  # ruff: ignore[import-outside-top-level]
    except ImportError as exc:
        msg = "Loading a LeRobot PEFT/LoRA checkpoint requires the `peft` package; install `peft` or `lerobot[peft]`."
        raise ModuleNotFoundError(msg) from exc

    peft_config = PeftConfig.from_pretrained(str(native_dir))
    base_model_path = getattr(peft_config, "base_model_name_or_path", None)
    if not isinstance(base_model_path, str) or not base_model_path:
        msg = f"LeRobot PEFT adapter_config.json in {native_dir} is missing 'base_model_name_or_path'."
        raise ValueError(msg)

    base_policy = policy_class.from_pretrained(
        base_model_path,
        config=config,
        revision=getattr(peft_config, "revision", None),
    )
    peft_kwargs: dict[str, Any] = {
        "config": peft_config,
        "is_trainable": False,
    }
    if "strict_adapter_check" in inspect.signature(PeftModel.from_pretrained).parameters:
        peft_kwargs["strict_adapter_check"] = "error"
    return PeftModel.from_pretrained(base_policy, str(native_dir), **peft_kwargs)


def _config_policy_type(config_path: Path) -> object:
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        msg = f"LeRobot {config_path.name} is not valid JSON."
        raise ValueError(msg) from error
    if not isinstance(config, dict):
        msg = f"LeRobot {config_path.name} must contain a JSON object."
        raise TypeError(msg)
    return config.get("type")


def _to_lerobot_batch(inputs: Mapping[str, object], device: str) -> dict[str, object]:
    """Convert Runtime observations to LeRobot's native observation keys.

    Args:
        inputs: Structured Runtime observation mapping.
        device: Target device for tensor inputs.

    Returns:
        LeRobot batch mapping with batched tensors and native key names.

    Raises:
        TypeError: If a camera name is not a string.
    """
    batch: dict[str, object] = {}
    for key, value in inputs.items():
        if key == "images" and isinstance(value, Mapping):
            for camera_name, image in value.items():
                if not isinstance(camera_name, str):
                    msg = "LeRobot camera names must be strings."
                    raise TypeError(msg)
                name = f"observation.images.{camera_name}"
                batch[name] = _to_device_tensor(image, device, image_key=name)
        elif key.startswith("images."):
            name = f"observation.images.{key.removeprefix('images.')}"
            batch[name] = _to_device_tensor(value, device, image_key=name)
        elif key == "state":
            batch["observation.state"] = _to_device_tensor(value, device)
        elif key == "image":
            batch["observation.image"] = _to_device_tensor(value, device, image_key="observation.image")
        elif key == "task":
            batch[key] = _task_batch(value)
        elif key.startswith("observation."):
            image_key = key if key.startswith("observation.image") else None
            batch[key] = _to_device_tensor(value, device, image_key=image_key)
    return batch


def _to_device_tensor(value: object, device: str, *, image_key: str | None = None) -> torch.Tensor:
    """Convert an observation value to a float32 tensor on its target device.

    Mirrors LeRobot's own environment preprocessing (``lerobot.envs.utils.preprocess_observation``):
    uint8 camera frames become float32 in ``[0, 1]`` and numeric state becomes float32. LeRobot's
    saved processors expect exactly that, and its normalizer casts its statistics to the input
    dtype, so raw uint8 or float64 inputs would otherwise give wrong actions or dtype errors.

    Args:
        value: Native NumPy or PyTorch observation value.
        device: Device string passed to PyTorch.
        image_key: LeRobot key of a camera frame, or ``None`` for non-image values.

    Returns:
        Tensor on *device*, before LeRobot's saved batch processor runs.
    """
    tensor = value.to(device) if isinstance(value, torch.Tensor) else torch.as_tensor(value, device=device)
    if image_key is None:
        return tensor.to(torch.float32) if _is_numeric(tensor) else tensor
    return _image_scale(_image_layout(tensor), image_key)


def _is_numeric(tensor: torch.Tensor) -> bool:
    return tensor.dtype != torch.bool and not tensor.is_complex()


def _image_scale(image: torch.Tensor, key: str) -> torch.Tensor:
    """Convert a camera frame to LeRobot's float32 ``[0, 1]`` range.

    Args:
        image: Camera frame as uint8 (0-255) or floating point (already ``[0, 1]``).
        key: LeRobot observation key, used in the error message.

    Returns:
        Float32 image tensor.

    Raises:
        TypeError: If the frame uses an integer dtype other than uint8, which has no defined scale.
    """
    if image.dtype == torch.uint8:
        return image.to(torch.float32).div_(255)
    if image.is_floating_point():
        return image.to(torch.float32)
    msg = f"LeRobot camera frames must be uint8 or floating point in [0, 1], got {image.dtype} for {key!r}."
    raise TypeError(msg)


def _image_layout(image: torch.Tensor) -> torch.Tensor:
    """Normalize image channel order before LeRobot's native batch processor.

    Args:
        image: Image tensor in channel-first or channel-last layout.

    Returns:
        Image tensor in channel-first layout without an added batch dimension.
    """
    if image.ndim == _IMAGE_RANK_2:
        image = image.unsqueeze(0)
    elif image.ndim == _IMAGE_RANK_3:
        if image.shape[0] not in _CHANNEL_COUNTS and image.shape[-1] in _CHANNEL_COUNTS:
            image = image.permute(2, 0, 1)
    elif image.ndim == _IMAGE_RANK_4 and image.shape[1] not in _CHANNEL_COUNTS and image.shape[-1] in _CHANNEL_COUNTS:
        image = image.permute(0, 3, 1, 2)
    return image


def _task_batch(value: object) -> object:
    """Normalize a task string to LeRobot's batch-of-text representation.

    Args:
        value: Runtime task value.

    Returns:
        A task sequence or the unchanged non-text value.
    """
    if isinstance(value, str):
        return [value]
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, str):
        return [value]
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return list(value)
    return value


class LeRobotResetCallback(Callback):
    """Compatibility callback for packages exported before Runtime reset adapters directly."""


__all__ = ["LeRobotResetCallback", "LeRobotRuntimeAdapter"]
