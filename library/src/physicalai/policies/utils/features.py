# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared feature helpers for policy preprocessing and postprocessing."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch

from physicalai.data import Feature, FeatureType, NormalizationParameters

if TYPE_CHECKING:
    from collections.abc import Mapping

# Checked in order; the first stat vector present determines the inferred shape.
_SHAPE_INFERENCE_STAT_KEYS = ("mean", "std", "q01", "q99", "min", "max")

FeatureContract = list[tuple[str | None, FeatureType | None, tuple[int, ...] | None]]


def validate_features(features: list[Feature]) -> None:
    """Validate an ordered feature list before model construction.

    Raises:
        ValueError: If names or feature shapes are invalid.
    """
    names = [feature.name for feature in features]
    if any(not name for name in names) or len(names) != len(set(names)):
        msg = "Feature names must be non-empty and unique."
        raise ValueError(msg)
    if any(not feature.shape or any(size <= 0 for size in feature.shape) for feature in features):
        msg = "Features require concrete, positive shapes."
        raise ValueError(msg)


def features_from_stats(stats: Mapping[str, Any]) -> list[Feature]:
    """Translate legacy ``dataset_stats`` metadata without changing its iteration order.

    Returns:
        Ordered features including their mean/std normalization metadata.
    """
    return [
        Feature(
            name=stat["name"],
            ftype=FeatureType(stat["type"]),
            shape=tuple(stat["shape"]),
            normalization_data=NormalizationParameters(mean=stat.get("mean"), std=stat.get("std")),
        )
        for stat in stats.values()
    ]


def canonical_feature_name(feature: Feature) -> str | None:
    """Strip LeRobot column prefixes the same way the LeRobot dataset adapter does.

    Returns:
        The feature name without ``observation.`` and, for cameras, ``images.``/``image.`` prefixes.
    """
    if feature.name is None:
        return None
    name = feature.name.removeprefix("observation.")
    if feature.ftype is FeatureType.VISUAL:
        name = name.removeprefix("images.").removeprefix("image.")
    return name


def feature_contract(features: list[Feature]) -> FeatureContract:
    """Return ordered feature identity, excluding normalization values.

    Returns:
        Ordered canonical feature names, types, and shapes.
    """
    return [(canonical_feature_name(feature), feature.ftype, feature.shape) for feature in features]


def without_normalization(features: list[Feature]) -> list[Feature]:
    """Drop normalization metadata so features compare by identity only.

    Returns:
        Copies of ``features`` without normalization data.
    """
    return [replace(feature, normalization_data=None) for feature in features]


def closest_feature(saved: Feature, actual: Feature) -> Feature:
    """Keep saved statistics unless they differ from the tensors beyond float32 rounding.

    Returns:
        ``saved`` when its mean/std match ``actual``, otherwise ``actual``.
    """
    saved_norm, actual_norm = saved.normalization_data, actual.normalization_data
    if saved_norm is None or actual_norm is None:
        return actual
    for saved_values, actual_values in ((saved_norm.mean, actual_norm.mean), (saved_norm.std, actual_norm.std)):
        if saved_values is None or actual_values is None:
            return actual
        saved_tensor = torch.as_tensor(saved_values, dtype=torch.float32).reshape(-1)
        actual_tensor = torch.as_tensor(actual_values, dtype=torch.float32).reshape(-1)
        if saved_tensor.shape != actual_tensor.shape or not torch.allclose(saved_tensor, actual_tensor):
            return actual
    return saved


def feature_from_normalizer(feature: Feature, key: str, normalizer: Any) -> Feature:  # noqa: ANN401
    """Copy a ``FeatureNormalizeTransform``'s mean/std buffers into the feature metadata.

    Returns:
        The feature with normalization values read from the normalizer.

    Raises:
        RuntimeError: If the normalizer lacks mean or standard deviation buffers.
    """
    buffers = normalizer.buffers_lookup.get(key)
    if buffers is None or "mean" not in buffers or "std" not in buffers:
        msg = f"Normalizer is missing mean/std buffers for feature {feature.name!r}."
        raise RuntimeError(msg)
    mask = buffers["mask"].detach().cpu().reshape(-1).tolist() if "mask" in buffers else None
    normalization = NormalizationParameters(
        mean=buffers["mean"].detach().cpu().reshape(-1).tolist(),
        std=buffers["std"].detach().cpu().reshape(-1).tolist(),
        mask=mask,
    )
    return replace(feature, normalization_data=normalization)


def get_feature_by_type(features: list[Feature], feature_type: FeatureType) -> Feature | None:
    """Return the first feature that matches a given feature type.

    Args:
        features: List of feature definitions.
        feature_type: The feature type to search for.

    Returns:
        Feature | None: The first matching feature, or None if not found.
    """
    for feature in features:
        if feature.ftype == feature_type:
            return feature
    return None


def infer_shape_from_stats(feature: dict[str, Any]) -> tuple[int, ...] | None:
    """Return a feature's shape, inferring it from a stat vector when absent.

    Some dataset-stats sources record an explicit ``"shape"`` key (e.g.
    LeRobot-style config-derived features); others only carry bare
    normalization vectors (e.g. RLDX1's ``extract_dataset_stats``). Callers
    decide their own fallback/error behavior when this returns ``None``.

    Returns:
        ``tuple(feature["shape"])`` if present, else ``(len(values),)`` for the
        first available stat vector, else ``None``.
    """
    if "shape" in feature:
        return tuple(feature["shape"])
    for stat_key in _SHAPE_INFERENCE_STAT_KEYS:
        values = feature.get(stat_key)
        if isinstance(values, (list, tuple)):
            return (len(values),)
    return None
