# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pure-stdlib StarVLA domain tables and backbone/world-model dispatch predicates.

Shared between host modules and isolated workers; never imports ``physicalai`` or third-party packages.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


# Exact checkpoint path inside a native package; StarVLA's share_tools reads config.yaml and
# dataset_statistics.json from checkpoint.parents[1], so shallower paths would escape model/.
PACKAGE_CHECKPOINT = "model/checkpoints/model.safetensors"

# StarVLA frameworks that support OpenVINO export.
OPENVINO_EXPORT_POLICIES = ("QwenGR00T", "QwenPI", "QwenOFT")

# Files of a FAST action tokenizer folder (physical-intelligence/fast) that QwenFast needs at run time.
FAST_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "processor_config.json")

# Backbones the plugin trains, by config model_type: the substring of the backbone path that makes
# StarVLA load that VLM (its get_vlm_model), which packages also use as the backbone folder's name.
BACKBONES = {"qwen3_vl": "Qwen3-VL", "qwen3_5": "Qwen3.5"}
DEFAULT_BACKBONE = "qwen3_vl"
# The backbone type the host chose this worker environment for; the training worker refuses others.
BACKBONE_VARIABLE = "PHYSICALAI_STARVLA_BACKBONE"

# Backbones StarVLA's path dispatch accepts but its VLA frameworks cannot load, by config model_type.
# StarVLA loads every "Qwen3-VL" path with the dense Qwen3VLForConditionalGeneration (at the pinned
# commit and on starVLA_dev as of 2026-11-26). Given a Qwen3-VL MoE checkpoint, transformers only
# warns: the dense MLP weights stay randomly initialized and the experts and routers are dropped.
UNSUPPORTED_BACKBONES = {
    "qwen3_vl_moe": (
        "Qwen3-VL MoE backbones are not supported: StarVLA loads every Qwen3-VL with its dense model class, "
        "which would drop the experts and leave the MLP weights randomly initialized."
    ),
}

# World-model backbones (StarVLA's WM4A frameworks), by backbone type: the package folder name, which
# carries the substring StarVLA's get_world_model dispatches on (case-insensitively), and the
# diffusers pipeline class the folder's model_index.json names.
WORLD_MODELS = {
    "cosmos_predict2": ("Cosmos-Predict2", "Cosmos2VideoToWorldPipeline"),
    "wan2_2": ("Wan2.2-TI2V", "WanPipeline"),
}
# Wan2.1 folders also name WanPipeline and match StarVLA's "wan2" dispatch, but its Wan wrapper is
# built for Wan2.2-TI2V: it encodes 480x832 frames, which Wan2.1's 8x VAE (z_dim 16) turns into 1,560
# DiT tokens per frame, beyond the wrapper's 1,024-token limit. Wan2.2-TI2V's 16x VAE has z_dim 48.
_WORLD_MODEL_CONFIG = {"wan2_2": ("vae/config.json", "z_dim", 48)}
# The world-model frameworks the plugin trains, and the backbone type each is built for.
WORLD_MODEL_FRAMEWORKS = {
    "CosmoPredict2GR00T": "cosmos_predict2",
    "CosmoPredict2OFT": "cosmos_predict2",
    "CosmoPredict2PI": "cosmos_predict2",
    "WanGR00T": "wan2_2",
    "WanOFT": "wan2_2",
    "WanPI": "wan2_2",
}


def trained_with_state(vla_data: Mapping[str, object]) -> bool:
    """Whether StarVLA's data loader packs proprioceptive state into training samples.

    Mirrors ``starVLA.dataloader.gr00t_lerobot.datasets``: state is packed unless
    ``include_state`` is ``False`` or ``"False"``, and the setting defaults to ``False``.
    ``vla_data`` is the training config's ``datasets.vla_data`` (a dict or an OmegaConf node).

    Returns:
        True when the checkpoint was trained with proprioceptive state.
    """
    return vla_data.get("include_state", False) not in ("False", False)  # ruff: ignore[literal-membership]  # Same test as upstream, any value.


def dispatched_world_model(path: str) -> str | None:
    """Return the world-model type StarVLA's get_world_model loads for a ``base_wm`` path.

    Returns:
        A key of ``WORLD_MODELS``, or ``None`` when StarVLA would load another model.
    """
    name = path.lower()
    if "cosmos-reason2" in name:  # Upstream checks this first; it is a Qwen3-VL model.
        return None
    if "cosmos-predict2" in name:
        return "cosmos_predict2"
    if "wan2" in name or "ti2v" in name:
        return "wan2_2"
    return None


def world_model_problem(folder: Path, kind: str) -> str | None:
    """Say why a local folder is not a world model of ``kind`` StarVLA can load, if it is not one.

    Returns:
        The reason, or ``None`` for a usable folder.
    """
    name, pipeline = WORLD_MODELS[kind]
    index = folder / "model_index.json"
    found = json.loads(index.read_text()).get("_class_name") if index.is_file() else None
    if found != pipeline:
        return f"Use a local, materialized {name} diffusers folder ({pipeline})."
    if kind in _WORLD_MODEL_CONFIG:
        relative, key, value = _WORLD_MODEL_CONFIG[kind]
        config = folder / relative
        if not config.is_file() or json.loads(config.read_text()).get(key) != value:
            return (
                f"StarVLA's Wan wrapper takes Wan2.2-TI2V ({relative} {key}={value}); Wan2.1's 8x VAE gives 1,560 "
                "DiT tokens per 480x832 frame, beyond its 1,024-token limit."
            )
    return None


def dispatched_backbone(path: str) -> str | None:
    """Return the backbone type StarVLA's get_vlm_model loads for a ``base_vlm`` path.

    Upstream picks the VLM by substrings of the path, in a fixed order; this follows that order.

    Returns:
        A key of ``BACKBONES``, or ``None`` when StarVLA would load another VLM.
    """
    if "Qwen2.5-VL" in path or "nora" in path.lower():  # Upstream checks these first.
        return None
    return next((model_type for model_type, name in BACKBONES.items() if name in path), None)


def unsupported_backbone(config: object) -> str | None:
    """Say why StarVLA cannot use a backbone, given its parsed ``config.json``, if it is a known case.

    Returns:
        The reason from ``UNSUPPORTED_BACKBONES``, or ``None``.
    """
    model_type = config.get("model_type") if isinstance(config, dict) else None
    return UNSUPPORTED_BACKBONES.get(model_type) if isinstance(model_type, str) else None


__all__ = [
    "BACKBONES",
    "BACKBONE_VARIABLE",
    "DEFAULT_BACKBONE",
    "FAST_TOKENIZER_FILES",
    "OPENVINO_EXPORT_POLICIES",
    "PACKAGE_CHECKPOINT",
    "UNSUPPORTED_BACKBONES",
    "WORLD_MODELS",
    "WORLD_MODEL_FRAMEWORKS",
    "dispatched_backbone",
    "dispatched_world_model",
    "trained_with_state",
    "unsupported_backbone",
    "world_model_problem",
]
