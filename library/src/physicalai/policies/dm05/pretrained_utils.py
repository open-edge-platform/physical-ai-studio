# Copyright 2026 Dexmal and The HuggingFace Inc. team.

# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Load pretrained DM0.5 checkpoints saved by LeRobot.

Handles:
- Resolving a local checkpoint directory or a pinned Hugging Face Hub snapshot
- Reading the policy config, camera names and normalization stats
- Streaming the ``model.safetensors`` weights into :class:`DM05Model`
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from safetensors import safe_open
from safetensors.torch import load_file

from physicalai.data.observation import ACTION

if TYPE_CHECKING:
    from .model import DM05Model

logger = logging.getLogger(__name__)

DEFAULT_REPO_ID = "lerobot/dm05_libero"
DEFAULT_REVISION = "888536eab92669fe8fe36c0049c50563ccb67236"
PROCESSOR_SUBFOLDER = "dm05_processor"

_STATE_KEY = "observation.state"
_IMAGE_PREFIX = "observation.images."
_STAT_FIELDS = ("mean", "std", "q01", "q99", "min", "max")
_HUB_KWARGS = {"cache_dir", "force_download", "proxies", "token", "revision", "local_files_only"}
_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
_DM05_4B_EXPERT_WIDTH = 1024
# Checkpoint prefix -> DM05Model prefix, first match wins. Transformers 5 dropped
# ``vision_tower.vision_model``, and Gemma3 ties the input embedding to ``lm_head``.
_KEY_PREFIXES = (
    ("model.model.vlm.model.vision_tower.vision_model.", "vlm.vision_tower."),
    ("model.model.vlm.model.", "vlm."),
    ("model.model.vlm.lm_head.weight", "vlm.language_model.embed_tokens.weight"),
    ("model.model.", ""),
)


def resolve_pretrained_dir(pretrained_name_or_path: str | Path, **kwargs: object) -> Path:
    """Return a local checkpoint directory, downloading a pinned Hub snapshot if needed.

    Args:
        pretrained_name_or_path: Local directory or Hugging Face repo id.
        **kwargs: ``huggingface_hub.snapshot_download`` options (``cache_dir``,
            ``revision``, ``token``, ``local_files_only``, ...). Other keys are ignored.

    Returns:
        Directory holding ``config.json``, ``model.safetensors``, the processor
        JSON files and the ``dm05_processor`` tokenizer.

    Raises:
        ValueError: If a Hub download has no 40-character commit SHA revision.
    """
    path = Path(pretrained_name_or_path)
    if path.is_dir():
        return path

    from huggingface_hub import snapshot_download  # noqa: PLC0415

    hub_kwargs = {k: v for k, v in kwargs.items() if k in _HUB_KWARGS}
    if hub_kwargs.get("revision") is None and str(pretrained_name_or_path) == DEFAULT_REPO_ID:
        hub_kwargs["revision"] = DEFAULT_REVISION
    revision = hub_kwargs.get("revision")
    if not isinstance(revision, str) or not _COMMIT_SHA.fullmatch(revision):
        msg = (
            f"Downloading {pretrained_name_or_path!r} requires revision=<40-character commit SHA>; "
            f"got {revision!r}. Branch names resolve to HEAD and are not reproducible."
        )
        raise ValueError(msg)
    # Pinned to a commit SHA above; only safetensors and JSON files are fetched.
    local = snapshot_download(  # nosec B615  # pyrefly: ignore[no-matching-overload]
        repo_id=str(pretrained_name_or_path),
        allow_patterns=["config.json", "*.safetensors", "policy_*.json", f"{PROCESSOR_SUBFOLDER}/*.json"],
        **hub_kwargs,
    )
    return Path(local)


def load_json(path: Path) -> dict[str, Any]:
    """Read a JSON object from ``path``.

    Returns:
        The parsed object.

    Raises:
        FileNotFoundError: If the file does not exist.
        TypeError: If the file does not hold a JSON object.
    """
    if not path.is_file():
        msg = f"Missing DM0.5 checkpoint file: {path}"
        raise FileNotFoundError(msg)
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        msg = f"Expected a JSON object in {path}, got {type(data).__name__}."
        raise TypeError(msg)
    return data


def camera_keys(hf_config: dict[str, Any]) -> list[str]:
    """Return the checkpoint's camera feature keys in prompt order.

    Like upstream, ``image_keys`` selects and orders the cameras when set;
    otherwise every ``observation.images.*`` input feature is used, sorted.

    Args:
        hf_config: Parsed LeRobot ``config.json``.

    Returns:
        Keys such as ``["observation.images.front", "observation.images.wrist"]``.

    Raises:
        ValueError: If no camera is configured, or ``image_keys`` is malformed or
            names a camera missing from ``input_features``.
    """
    features = hf_config.get("input_features")
    available = [key for key in features if key.startswith(_IMAGE_PREFIX)] if isinstance(features, dict) else []
    image_keys = hf_config.get("image_keys")
    if image_keys is None or image_keys == []:
        keys = sorted(available)
    elif isinstance(image_keys, list) and all(isinstance(key, str) for key in image_keys):
        if unknown := [key for key in image_keys if key not in available]:
            msg = f"DM0.5 image_keys are not declared in input_features: {unknown}."
            raise ValueError(msg)
        keys = list(image_keys)
    else:
        msg = f"DM0.5 image_keys must be a list of strings, got {type(image_keys).__name__}."
        raise ValueError(msg)
    if not keys:
        msg = "DM0.5 config.json lists no 'observation.images.*' input feature."
        raise ValueError(msg)
    return keys


def _feature_shape(hf_config: dict[str, Any], section: str, key: str) -> tuple[int, ...]:
    features = hf_config.get(section)
    feature = features.get(key) if isinstance(features, dict) else None
    shape = feature.get("shape") if isinstance(feature, dict) else None
    if not isinstance(shape, list) or not all(isinstance(dim, int) and dim > 0 for dim in shape):
        msg = f"config.json {section}[{key!r}] needs a positive integer 'shape', got {shape!r}."
        raise ValueError(msg)
    return tuple(shape)


def _normalizer_stats(checkpoint_dir: Path, pipeline_file: str) -> dict[str, dict[str, list[float]]]:
    pipeline = load_json(checkpoint_dir / pipeline_file)
    steps = pipeline.get("steps")
    if not isinstance(steps, list):
        msg = f"{pipeline_file} has no 'steps' list."
        raise TypeError(msg)
    for step in steps:
        state_file = step.get("state_file") if isinstance(step, dict) else None
        if state_file is None:
            continue
        # The name comes from remote JSON: keep it a plain safetensors file in the checkpoint directory.
        if (
            not isinstance(state_file, str)
            or any(part in state_file for part in ("/", "\\", ".."))
            or not state_file.endswith(".safetensors")
        ):
            msg = f"Unsafe normalizer state_file {state_file!r} in {pipeline_file}."
            raise ValueError(msg)
        grouped: dict[str, dict[str, list[float]]] = {}
        for flat_key, tensor in load_file(str(checkpoint_dir / state_file)).items():
            feature, stat = flat_key.rsplit(".", 1)
            if stat in _STAT_FIELDS:
                grouped.setdefault(feature, {})[stat] = tensor.float().tolist()
        return grouped
    msg = f"{pipeline_file} has no normalizer step with a state_file."
    raise ValueError(msg)


def build_dataset_stats(checkpoint_dir: Path, hf_config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Build the policy's ``dataset_stats`` from a LeRobot DM0.5 checkpoint.

    The action stats come from the postprocessor's unnormalizer and the state
    stats from the preprocessor's normalizer. Each camera gets a stat-free
    ``VISUAL`` entry so the export schema knows its name and shape.

    Args:
        checkpoint_dir: Local checkpoint directory.
        hf_config: Parsed ``config.json``.

    Returns:
        ``{feature_key: {"name", "shape", "type", <stat fields>}}`` for
        ``observation.state``, ``action`` and each camera.

    Raises:
        ValueError: If the action quantile stats are missing.
    """
    state_stats = _normalizer_stats(checkpoint_dir, "policy_preprocessor.json").get(_STATE_KEY, {})
    action_stats = _normalizer_stats(checkpoint_dir, "policy_postprocessor.json").get(ACTION, {})
    if not {"q01", "q99"} <= action_stats.keys():
        msg = "DM0.5 checkpoint has no action q01/q99 stats in policy_postprocessor.json."
        raise ValueError(msg)

    stats: dict[str, dict[str, Any]] = {
        _STATE_KEY: {
            "name": _STATE_KEY,
            "shape": _feature_shape(hf_config, "input_features", _STATE_KEY),
            "type": "STATE",
            **state_stats,
        },
        ACTION: {
            "name": ACTION,
            "shape": _feature_shape(hf_config, "output_features", ACTION),
            "type": "ACTION",
            **action_stats,
        },
    }
    for key in camera_keys(hf_config):
        stats[key] = {"name": key, "shape": _feature_shape(hf_config, "input_features", key), "type": "VISUAL"}
    return stats


def pretrained_config_overrides(checkpoint_dir: Path, hf_config: dict[str, Any]) -> dict[str, Any]:
    """Read the :class:`DM05Config` fields that a checkpoint fixes.

    Args:
        checkpoint_dir: Local checkpoint directory.
        hf_config: Parsed ``config.json``.

    Returns:
        ``DM05Config`` keyword arguments taken from the checkpoint.

    Raises:
        ValueError: If the checkpoint uses relative actions, a normalization
            mode other than quantiles, or an unsupported backbone.
    """
    if hf_config.get("type") != "dm05":
        msg = f"Expected a LeRobot 'dm05' checkpoint, got type {hf_config.get('type')!r}."
        raise ValueError(msg)
    if hf_config.get("use_relative_actions"):
        msg = "DM0.5 checkpoints trained with relative actions are not supported."
        raise ValueError(msg)
    norm_map = hf_config.get("normalization_mapping")
    for feature_type in ("STATE", "ACTION"):
        mode = norm_map.get(feature_type) if isinstance(norm_map, dict) else None
        if mode != "QUANTILES":
            msg = f"DM0.5 supports QUANTILES normalization only; {feature_type} uses {mode!r}."
            raise ValueError(msg)
    core = hf_config.get("core_config")
    action_config = core.get("action_config") if isinstance(core, dict) else None
    expert_width = action_config.get("hidden_size") if isinstance(action_config, dict) else None
    if expert_width != _DM05_4B_EXPERT_WIDTH:
        msg = f"Only the DM0.5-4B backbone is supported; action expert hidden_size is {expert_width!r}."
        raise ValueError(msg)

    overrides: dict[str, Any] = {}
    for source, target in (
        ("chunk_size", "chunk_size"),
        ("n_action_steps", "n_action_steps"),
        ("max_action_dim", "max_action_dim"),
        ("diffusion_steps", "num_inference_steps"),
    ):
        value = hf_config.get(source)
        if isinstance(value, int) and not isinstance(value, bool):
            overrides[target] = value
    resolution = hf_config.get("image_resolution")
    if isinstance(resolution, list) and len(resolution) == 2 and all(isinstance(v, int) for v in resolution):  # noqa: PLR2004
        overrides["image_resolution"] = tuple(resolution)
    if isinstance(hf_config.get("add_state"), bool):
        overrides["add_state"] = hf_config["add_state"]
    overrides["camera_names"] = tuple(key.removeprefix(_IMAGE_PREFIX) for key in camera_keys(hf_config))

    for step in load_json(checkpoint_dir / "policy_preprocessor.json").get("steps", []):
        config = step.get("config") if isinstance(step, dict) else None
        if isinstance(config, dict) and isinstance(config.get("default_task"), str):
            overrides["default_task"] = config["default_task"]
    return overrides


def remap_key(key: str) -> str:
    """Map a LeRobot ``DM05Policy`` state-dict key to a :class:`DM05Model` key.

    Returns:
        The model key.
    """
    for source, target in _KEY_PREFIXES:
        if key.startswith(source):
            return target + key.removeprefix(source)
    return key


def load_dm05_weights(model: DM05Model, weights_file: Path) -> None:
    """Copy checkpoint tensors into ``model`` one at a time.

    Streaming keeps peak memory near one model copy (about 10 GB for DM0.5-4B).

    Args:
        model: Freshly built model.
        weights_file: LeRobot ``model.safetensors``.

    Raises:
        ValueError: If the checkpoint does not cover the model exactly, or a shape differs.
    """
    import torch  # noqa: PLC0415

    params = model.state_dict()
    loaded: set[str] = set()
    unexpected: list[str] = []
    with torch.no_grad(), safe_open(str(weights_file), framework="pt") as f:
        for key in f.keys():  # noqa: SIM118  # safe_open handles are not iterable
            target = remap_key(key)
            if target not in params:
                unexpected.append(key)
                continue
            tensor = f.get_tensor(key)
            if tensor.shape != params[target].shape:
                msg = f"Shape mismatch for {key}: checkpoint {tuple(tensor.shape)}, model {tuple(params[target].shape)}"
                raise ValueError(msg)
            params[target].copy_(tensor)
            loaded.add(target)
    missing = sorted(params.keys() - loaded)
    if missing or unexpected:
        msg = f"DM0.5 checkpoint does not match the model: missing={missing[:10]}, unexpected={unexpected[:10]}."
        raise ValueError(msg)
    logger.info("Loaded %d DM0.5 tensors.", len(loaded))
