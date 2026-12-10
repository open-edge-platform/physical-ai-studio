# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pure Runtime package descriptor reader, constants, and gripper config for GR00T.

Shared between ``runtime.adapter`` and ``engine.packaging`` with zero
``physicalai.engine`` or ``physicalai.isolate`` dependencies.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from physicalai.inference.utils import ModalityIoSpec as IoSpec
from physicalai.inference.utils import contained_path

if TYPE_CHECKING:
    from pathlib import Path

POLICY = "gr00t_n1d7"
BACKEND = "gr00t"
ARTIFACT_SUFFIX = ".gr00t"
ARTIFACT_NAME = f"{POLICY}{ARTIFACT_SUFFIX}"
DESCRIPTOR_NAME = "package.json"
RUN_INFO_NAME = "physicalai_run.json"
FORMAT_NATIVE = "native"
FORMAT_OPENVINO = "openvino"
FORMAT_VERSION = 1


@dataclass(frozen=True)
class BinaryGripper:
    """Send the robot a binary gripper command instead of the model's gripper prediction.

    Runtime applies it to every predicted action: a prediction above *threshold* becomes
    *open_command*, one below it *close_command*. Use it when the model predicts the gripper in a
    different convention than the robot or simulator takes, such as GR00T's released LIBERO
    checkpoints (see :data:`LIBERO_GRIPPER`).

    Attributes:
        threshold: Boundary between closed and open predictions.
        open_command: Command sent for an open prediction.
        close_command: Command sent for a closed prediction.
        key: GR00T action key of the gripper.
    """

    threshold: float
    open_command: float
    close_command: float
    key: str = "gripper"


LIBERO_GRIPPER = BinaryGripper(threshold=0.5, open_command=-1.0, close_command=1.0)
"""GR00T's released LIBERO checkpoints in LIBERO's simulator, as NVIDIA's own evaluation runs them.

The checkpoints learned the gripper from RLDS-converted data, in [0, 1] with 1 = open; LIBERO
takes -1 = open and +1 = close.
"""


def load_descriptor(artifact: Path) -> dict[str, Any]:
    """Read and validate ``package.json`` from a Runtime artifact directory.

    Returns:
        The package descriptor.

    Raises:
        FileNotFoundError: If the descriptor is missing.
        ValueError: If the descriptor is invalid.
    """
    path = artifact / DESCRIPTOR_NAME
    if not path.is_file():
        msg = f"GR00T package descriptor not found: {path}"
        raise FileNotFoundError(msg)
    descriptor = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(descriptor, dict):
        msg = f"Expected a JSON object in {path}."
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error]  # Invalid package content, not a caller type error.
    if descriptor.get("format_version") != FORMAT_VERSION or descriptor.get("policy") != POLICY:
        msg = f"Unsupported GR00T package descriptor in {path}."
        raise ValueError(msg)
    if descriptor.get("format") not in {FORMAT_NATIVE, FORMAT_OPENVINO}:
        msg = f"Unknown GR00T package format {descriptor.get('format')!r}."
        raise ValueError(msg)
    embodiment_tag = descriptor.get("embodiment_tag")
    if not isinstance(embodiment_tag, str) or not embodiment_tag.strip():
        msg = f"GR00T package descriptor in {path} is missing a valid embodiment_tag."
        raise ValueError(msg)
    try:
        contained_path(artifact, descriptor.get("model_dir", ""), kind="dir")
    except ValueError as exc:
        msg = "GR00T package model directory is missing or escapes the artifact."
        raise ValueError(msg) from exc
    environment = descriptor.get("environment")
    if not isinstance(environment, dict) or not isinstance(environment.get("name"), str):
        msg = "GR00T package descriptor does not record its worker environment."
        raise ValueError(msg)  # ruff: ignore[type-check-without-type-error]  # Invalid package content, not a caller type error.
    return descriptor


__all__ = [
    "ARTIFACT_NAME",
    "ARTIFACT_SUFFIX",
    "BACKEND",
    "DESCRIPTOR_NAME",
    "FORMAT_NATIVE",
    "FORMAT_OPENVINO",
    "FORMAT_VERSION",
    "LIBERO_GRIPPER",
    "POLICY",
    "RUN_INFO_NAME",
    "BinaryGripper",
    "IoSpec",
    "load_descriptor",
]
