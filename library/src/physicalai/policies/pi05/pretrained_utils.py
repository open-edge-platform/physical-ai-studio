# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team.

# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Utilities for loading pretrained Pi05 weights from HuggingFace/lerobot format.

Handles:
- Normalization stat extraction (preserves q01/q99 and derives mean/std)
- State dict key remapping (lerobot → Pi05Model)
- Feature shape resolution from config or stats
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from safetensors.torch import load_file

from physicalai.data import Feature, FeatureType, NormalizationParameters
from physicalai.data.observation import ACTION
from physicalai.policies.utils.features import NORMALIZATION_STATS, canonical_feature_name, infer_shape_from_stats

if TYPE_CHECKING:
    import torch

    from physicalai.policies.utils.normalization import NormalizationType

logger = logging.getLogger(__name__)

_SAFE_HUB_SUFFIXES = frozenset({".safetensors", ".json", ".txt", ".md"})
_POLICY_FEATURE_TYPES = frozenset({FeatureType.STATE.value, FeatureType.VISUAL.value, FeatureType.ACTION.value})


class UnsafeHubFilenameError(ValueError):
    """A file name in pretrained metadata could escape the snapshot directory."""


def validate_hub_filename(name: str) -> str:
    """Reject file names read from pretrained metadata that could escape the snapshot directory.

    Returns:
        ``name`` unchanged when it is a plain file name with an allowed extension.

    Raises:
        UnsafeHubFilenameError: If the name contains path separators, ``..``, or a disallowed extension.
    """
    if not name or any(token in name for token in ("/", "\\", "..")) or Path(name).suffix not in _SAFE_HUB_SUFFIXES:
        msg = f"Unsafe file name in pretrained metadata: {name!r}"
        raise UnsafeHubFilenameError(msg)
    return name


def detect_normalization_mode(preprocessor_file: Path) -> str | None:
    """Detect normalization mode from a pretrained preprocessor JSON.

    Reads the ``norm_map`` from each step in the preprocessor config.
    If all entries use ``MEAN_STD``, returns ``"MEAN_STD"``.
    If all entries use ``QUANTILES``, returns ``"QUANTILES"``.
    Otherwise returns ``None`` (caller keeps the default).

    Returns:
        Detected normalization mode string, or None if ambiguous.

    Raises:
        RuntimeError: If the preprocessor file cannot be read or parsed.
    """
    from pathlib import Path as _Path  # noqa: PLC0415

    try:
        with _Path(preprocessor_file).open(encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        msg = f"Failed to read preprocessor file {preprocessor_file}: {e}"
        raise RuntimeError(msg) from e

    modes: set[str] = set()
    for step in data.get("steps", []):
        norm_map = step.get("norm_map") or step.get("config", {}).get("norm_map")
        if norm_map:
            for value in norm_map.values():
                if value != "IDENTITY":
                    modes.add(value)
    if modes == {"MEAN_STD"}:
        return "MEAN_STD"
    if modes == {"QUANTILES"}:
        return "QUANTILES"
    return None


def extract_dataset_stats(
    hf_config: dict[str, Any],
    preprocessor_file: Path | None,
    preprocessor_dir: Path | None,
) -> dict[str, dict[str, Any]]:
    """Build ``dataset_stats`` dict that ``make_pi05_preprocessors`` expects.

    The stats format expected by the preprocessor is:
    ``{feature_name: {"name": str, "shape": tuple, ...stat fields...}}``
    where stat fields include whichever of mean/std, q01/q99, or min/max
    are present in the pretrained model's artifacts.

    The normalization mode (detected from the preprocessor JSON) determines
    which stat fields the normalizer actually uses at runtime.

    Returns:
        Dataset stats dict mapping feature names to stat dicts.

    Raises:
        UnsafeHubFilenameError: If the preprocessor references an unsafe state file name.
    """
    stats: dict[str, dict[str, Any]] = {}

    # Try to extract stats from preprocessor config + state file
    if preprocessor_file is not None and preprocessor_file.exists():
        try:
            with preprocessor_file.open(encoding="utf-8") as f:
                preproc_config = json.load(f)
            stats = parse_preprocessor_stats(preproc_config, hf_config, preprocessor_dir)
            if stats:
                return stats
        except UnsafeHubFilenameError:
            raise
        except Exception:  # noqa: BLE001
            msg = "Could not parse preprocessor file, falling back to config.json"
            logger.debug(msg)

    # Fallback: build minimal stats from config.json features
    return parse_config_features(hf_config)


def pretrained_features(
    hf_config: dict[str, Any],
    preprocessor_file: Path | None,
    preprocessor_dir: Path | None,
    mode: NormalizationType,
) -> list[Feature]:
    """Return a LeRobot Pi0.5 artifact's typed features in ``config.json`` order.

    State and action features carry the statistics ``mode`` reads, taken from the
    preprocessor state file when available and identity statistics otherwise.

    Returns:
        Ordered state, camera and action features with canonical names.

    Raises:
        TypeError: If a feature lacks its type or shape metadata.
    """
    stats = extract_dataset_stats(hf_config, preprocessor_file, preprocessor_dir)
    identity = parse_config_features(hf_config)
    features: list[Feature] = []
    for section in ("input_features", "output_features"):
        for name, info in (hf_config.get(section) or {}).items():
            if not isinstance(info, dict) or not isinstance(info.get("shape"), (list, tuple)):
                msg = f"Pretrained Pi05 feature {name!r} requires type and shape metadata."
                raise TypeError(msg)
            if info.get("type") not in _POLICY_FEATURE_TYPES:
                continue
            feature = Feature(name=name, ftype=FeatureType(info["type"]), shape=tuple(info["shape"]))
            if feature.ftype is not FeatureType.VISUAL:
                stat = stats.get(name) or identity.get(name, {})
                norm = NormalizationParameters(**{key: stat.get(key) for key in NORMALIZATION_STATS[mode]})
                feature = replace(feature, normalization_data=norm)
            features.append(replace(feature, name=canonical_feature_name(feature)))
    return features


def parse_preprocessor_stats(
    preproc_config: dict[str, Any],
    hf_config: dict[str, Any],
    preprocessor_dir: Path | None,
) -> dict[str, dict[str, Any]]:
    """Extract normalization stats from lerobot's policy_preprocessor.json.

    Lerobot stores the stats in a separate safetensors file (referenced
    by ``state_file`` in each pipeline step). The keys are flat:
    ``"observation.state.q01"``, ``"action.q99"``, etc.

    Stats are stored as-is without conversion — the normalization mode
    detected from the preprocessor JSON determines which fields are used.

    Returns:
        Dict mapping feature names to stat dicts.
    """
    stats: dict[str, dict[str, Any]] = {}

    steps = preproc_config.get("steps", [])
    if isinstance(steps, dict):
        steps = list(steps.values())

    for step in steps:
        step_type = step.get("registry_name", step.get("type", step.get("class_name", "")))
        if "normalizer" not in step_type.lower():
            continue

        state_file = step.get("state_file")
        if not state_file or preprocessor_dir is None:
            continue

        state_path = preprocessor_dir / validate_hub_filename(state_file)
        if not state_path.exists():
            msg = f"Normalizer state file not found: {state_path}"
            logger.warning(msg)
            continue

        # Load the flat tensor dict: {"observation.state.q01": tensor, ...}
        tensor_stats = load_file(str(state_path))

        # Group by feature name: "observation.state.q01" → key="observation.state", stat="q01"
        grouped: dict[str, dict[str, list[float]]] = {}
        for flat_key, tensor in tensor_stats.items():
            feat_name, stat_name = flat_key.rsplit(".", 1)
            grouped.setdefault(feat_name, {})[stat_name] = tensor.cpu().tolist()

        # Store all available stats directly — the normalization mode
        # (detected from the preprocessor JSON) determines which fields
        # the normalizer actually uses at runtime.
        for feat_name, feat_stats in grouped.items():
            shape = resolve_feature_shape(feat_name, hf_config, feat_stats)
            ftype = "VISUAL" if "observation.image" in feat_name.lower() else "UNKNOWN"
            entry: dict[str, Any] = {
                "name": feat_name,
                "shape": shape,
                "type": ftype,
            }
            for stat_key in ("mean", "std", "q01", "q99", "min", "max"):
                if stat_key in feat_stats and isinstance(feat_stats[stat_key], list):
                    entry[stat_key] = feat_stats[stat_key]
            # Only include features that have at least one stat field
            if len(entry) > 2:  # noqa: PLR2004
                stats[feat_name] = entry

    return stats


def parse_config_features(hf_config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Build stats from config.json ``input_features``/``output_features``.

    When no preprocessor stats file is available, build identity-like stats
    from feature shapes in the config.

    Returns:
        Dict mapping feature names to stat dicts.
    """
    stats: dict[str, dict[str, Any]] = {}

    for section in ("input_features", "output_features"):
        features = hf_config.get(section, {})
        if not isinstance(features, dict):
            continue
        for feat_name, feat_info in features.items():
            if not isinstance(feat_info, dict):
                continue
            shape = feat_info.get("shape", None)
            if shape is None:
                continue
            shape = tuple(shape)
            dim = shape[0] if shape else 1
            ftype = feat_info.get("type")

            if (
                "state" in feat_name.lower()
                or feat_name == ACTION
                or "action" in feat_name.lower()
                or ftype == "VISUAL"
                or "image" in feat_name.lower()
            ):
                stats[feat_name] = {
                    "name": feat_name,
                    "shape": shape,
                    "type": ftype,
                    "mean": [0.0] * dim,
                    "std": [1.0] * dim,
                    # Identity-equivalent quantile stats so QUANTILES mode works
                    "q01": [-1.0] * dim,
                    "q99": [1.0] * dim,
                }

    return stats


def resolve_feature_shape(feat_name: str, hf_config: dict[str, Any], feat_stats: dict[str, Any]) -> tuple[int, ...]:
    """Resolve shape for a feature, checking config features then stat tensors.

    Returns:
        Tuple representing the feature shape.
    """
    # Check config features
    for section in ("input_features", "output_features"):
        features = hf_config.get(section, {})
        if isinstance(features, dict) and feat_name in features:
            feat_info = features[feat_name]
            if isinstance(feat_info, dict) and "shape" in feat_info:
                return tuple(feat_info["shape"])

    # Infer from stats tensor lengths, falling back to a scalar shape.
    return infer_shape_from_stats(feat_stats) or (1,)


def fix_state_dict_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Fix state dict keys to match Pi05Model architecture.

    Adapted from lerobot's ``Pi05Policy._fix_pytorch_state_dict_keys``.

    Returns:
        State dict with corrected key names.
    """
    fixed: dict[str, torch.Tensor] = {}

    for key, value in state_dict.items():
        new_key = key

        # Strip "model." prefix — HF checkpoint wraps everything
        # under the policy's `self.model`, but we load into Pi05Model directly.
        new_key = new_key.removeprefix("model.")

        # transformers>=5.15 folded SiglipVisionTransformer into SiglipVisionModel,
        # dropping the `.vision_model` level that older checkpoints were saved with.
        new_key = new_key.replace(".vision_tower.vision_model.", ".vision_tower.")

        # Skip adaRMS mismatch keys for expert
        if re.match(
            r"paligemma_with_expert\.gemma_expert\.model\.layers\.\d+\."
            r"(input_layernorm|post_attention_layernorm)\.weight$",
            new_key,
        ):
            # Pi05 expert uses adaRMS — skip plain layernorm weights
            continue

        if re.match(r"paligemma_with_expert\.gemma_expert\.model\.norm\.weight$", new_key):
            continue

        # Rename action_time_mlp_* → time_mlp_*
        if new_key.startswith("action_time_mlp_in."):
            new_key = new_key.replace("action_time_mlp_in.", "time_mlp_in.")
        elif new_key.startswith("action_time_mlp_out."):
            new_key = new_key.replace("action_time_mlp_out.", "time_mlp_out.")

        # Skip state_proj (not used in pi05)
        if new_key.startswith("state_proj."):
            continue

        # Copy lm_head → embed_tokens (weight tying)
        if new_key == "paligemma_with_expert.paligemma.lm_head.weight":
            tied_key = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
            fixed[tied_key] = value.clone()

        fixed[new_key] = value

    return fixed
