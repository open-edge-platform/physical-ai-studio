# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared stdlib schema and validators for FLUX 3 Action Runtime packages (``.flux3``)."""

from __future__ import annotations

import math
from collections.abc import Mapping

POLICY_NAME = "flux3_action"
BACKEND = "flux3"
ARTIFACT_DIR = f"{POLICY_NAME}.{BACKEND}"
PACKAGE_FORMAT_VERSION = 1

DEFAULT_SAMPLER: dict[str, str | int | float] = {
    "sampler": "euler",
    "num_inference_steps": 4,
    "sampler_shift": 6.93,
    "guidance_scale": 3.0,
}

SAMPLER_KEYS: frozenset[str] = frozenset({
    "sampler",
    "num_inference_steps",
    "sampler_shift",
    "guidance_scale",
    "guidance_scale_action",
})

_FLOAT_SAMPLER_KEYS: frozenset[str] = frozenset({
    "sampler_shift",
    "guidance_scale",
    "guidance_scale_action",
})
_FRAME_HW_DIMS = 2


def validate_sampler(raw: object) -> dict[str, str | int | float]:
    """Validate a FLUX 3 sampler mapping against the explicit allowlist.

    Args:
        raw: Mapping of sampler settings.

    Returns:
        Validated sampler mapping containing only allowlisted keys.

    Raises:
        TypeError: If *raw* is not a mapping.
        ValueError: If any key is outside :data:`SAMPLER_KEYS` or has an invalid value.
    """
    if not isinstance(raw, Mapping):
        msg = f"FLUX 3 sampler must be a mapping, got {type(raw).__name__}."
        raise TypeError(msg)

    unknown = sorted(repr(key) for key in raw if not isinstance(key, str) or key not in SAMPLER_KEYS)
    if unknown:
        msg = f"Unsupported FLUX 3 sampler key(s) {', '.join(unknown)}; allowed: {sorted(SAMPLER_KEYS)}."
        raise ValueError(msg)

    validated: dict[str, str | int | float] = {}
    for key, value in raw.items():
        if value is None:
            continue
        if key == "sampler":
            if not isinstance(value, str) or not value.strip():
                msg = f"FLUX 3 sampler['sampler'] must be a non-empty string, got {value!r}."
                raise ValueError(msg)
            validated[key] = value
        elif key == "num_inference_steps":
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                msg = f"FLUX 3 sampler['num_inference_steps'] must be a positive integer, got {value!r}."
                raise ValueError(msg)
            validated[key] = value
        elif key in _FLOAT_SAMPLER_KEYS:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                msg = f"FLUX 3 sampler[{key!r}] must be a finite number, got {value!r}."
                raise ValueError(msg)
            validated[key] = float(value)
    return validated


def normalize_cameras(raw: object) -> dict[str, str]:
    """Normalize stream keys to ``images.<stream>`` and strip dataset prefixes.

    Args:
        raw: Mapping from policy stream name to observation camera name or dataset feature.

    Returns:
        Normalized ``{"images.<stream>": "<obs_camera>"}`` dictionary.

    Raises:
        ValueError: If *raw* is empty, not a mapping, or contains invalid camera names.
    """
    if not isinstance(raw, Mapping) or not raw:
        msg = "cameras must map at least one policy stream to a Runtime observation camera name."
        raise ValueError(msg)

    normalized: dict[str, str] = {}
    for stream, obs_camera in raw.items():
        if (
            not isinstance(stream, str)
            or not stream.strip()
            or not isinstance(obs_camera, str)
            or not obs_camera.strip()
        ):
            msg = f"cameras entries must be non-empty strings, got {stream!r}: {obs_camera!r}."
            raise ValueError(msg)
        stream_key = stream if stream.startswith("images.") else f"images.{stream}"
        if not stream_key.removeprefix("images.").strip():
            msg = f"Camera stream name is empty after prefix: {stream!r}."
            raise ValueError(msg)
        camera_name = obs_camera.removeprefix("observation.images.").removeprefix("images.")
        if not camera_name.strip():
            msg = f"Camera observation name for {stream!r} is empty after prefix stripping: {obs_camera!r}."
            raise ValueError(msg)
        if stream_key in normalized:
            msg = f"Duplicate camera stream {stream_key!r} after normalization."
            raise ValueError(msg)
        normalized[stream_key] = camera_name
    return normalized


def validate_frame_hw(raw: object) -> tuple[int, int]:
    """Validate ``frame_hw`` as two positive non-boolean integers ``(height, width)``.

    Args:
        raw: Two-element sequence of positive integers.

    Returns:
        Validated ``(height, width)`` tuple.

    Raises:
        ValueError: If *raw* is not a pair of positive integers.
    """
    if (
        not isinstance(raw, (list, tuple))
        or len(raw) != _FRAME_HW_DIMS
        or not all(isinstance(dim, int) and not isinstance(dim, bool) and dim > 0 for dim in raw)
    ):
        msg = f"frame_hw must be a pair of positive integers, got {raw!r}."
        raise ValueError(msg)
    return (int(raw[0]), int(raw[1]))


def validate_optional_str(value: object, *, label: str) -> str | None:
    """Validate an optional non-empty string field.

    Args:
        value: Candidate string or ``None``.
        label: Field name used in error messages.

    Returns:
        *value* when it is a non-empty string, otherwise ``None``.

    Raises:
        ValueError: If *value* is neither ``None`` nor a non-empty string.
    """
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        msg = f"{label} must be a non-empty string or None, got {value!r}."
        raise ValueError(msg)
    return value


__all__ = [
    "ARTIFACT_DIR",
    "BACKEND",
    "DEFAULT_SAMPLER",
    "PACKAGE_FORMAT_VERSION",
    "POLICY_NAME",
    "SAMPLER_KEYS",
    "normalize_cameras",
    "validate_frame_hw",
    "validate_optional_str",
    "validate_sampler",
]
