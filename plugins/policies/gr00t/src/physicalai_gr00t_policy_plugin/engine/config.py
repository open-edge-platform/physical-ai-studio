# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Upstream GR00T ``FinetuneConfig`` plus helpers that map it onto the native CLI.

``FinetuneConfig`` is NVIDIA's own dataclass, vendored verbatim from the pinned
Isaac-GR00T commit (it imports only :mod:`dataclasses`), so the host builds the
exact settings type that upstream ``launch_finetune.py`` parses with ``tyro``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .finetune_config import FinetuneConfig

DEFAULT_BASE_MODEL = "nvidia/GR00T-N1.7-3B"
FINETUNE_CONFIG_REVISION = "3df8b3825d67f755e69141446f4315f281b9b7e6"
"""Isaac-GR00T commit that ``finetune_config.py`` is vendored from."""
FINETUNE_CONFIG_SHA256 = "3f6316bc0212a47f268c75bb598363408c35b04b06cf4c6cf22c01958ed24548"
"""SHA-256 of the vendored ``finetune_config.py``."""

STUDIO_OWNED_FIELDS = frozenset({"dataset_path", "output_dir"})
SCHEMA_TITLE = "GR00T N1.7 fine-tuning"


def to_argv(config: FinetuneConfig) -> list[str]:
    """Render every field as the flags upstream ``tyro.cli(FinetuneConfig)`` parses.

    Booleans become ``--flag``/``--no-flag``, dictionaries ``--flag k1 v1 k2 v2``,
    ``None`` is omitted (every optional field defaults to ``None``), and other
    values ``--flag value``.

    Returns:
        Ordered list of CLI argument tokens.
    """
    argv: list[str] = []
    for item in dataclasses.fields(config):
        value = getattr(config, item.name)
        name = item.name.replace("_", "-")
        if value is None:
            continue
        if isinstance(value, bool):
            argv.append(f"--{name}" if value else f"--no-{name}")
        elif isinstance(value, Mapping):
            argv.append(f"--{name}")
            for key, entry in value.items():
                argv.extend([str(key), str(entry)])
        else:
            argv.extend([f"--{name}", str(value)])
    return argv


def from_settings(settings: Mapping[str, Any], *, dataset: Path, output_dir: Path) -> FinetuneConfig:
    """Build a ``FinetuneConfig`` from Studio settings plus Studio-owned paths.

    Returns:
        A config whose dataset and output paths come from Studio, with
        ``base_model_path`` defaulting to :data:`DEFAULT_BASE_MODEL`.

    Raises:
        ValueError: If *settings* contains unknown or Studio-owned keys, or an
            ``experiment_name`` that is not a plain folder name (upstream nests the
            checkpoint under ``output_dir/experiment_name``).
    """
    known = {item.name for item in dataclasses.fields(FinetuneConfig)}
    owned = sorted(STUDIO_OWNED_FIELDS & set(settings))
    if owned:
        msg = f"GR00T settings cannot override Studio-owned {', '.join(owned)}."
        raise ValueError(msg)
    unknown = sorted(set(settings) - known)
    if unknown:
        msg = f"Unknown GR00T settings: {', '.join(unknown)}."
        raise ValueError(msg)
    name = settings.get("experiment_name")
    if name is not None and (Path(name).name != name or name in {".", ".."}):
        msg = f"GR00T experiment_name must be a plain folder name, not {name!r}."
        raise ValueError(msg)
    values: dict[str, Any] = {"base_model_path": DEFAULT_BASE_MODEL, **settings}
    values["dataset_path"] = str(dataset)
    values["output_dir"] = str(output_dir)
    return FinetuneConfig(**values)


def config_schema() -> dict[str, Any]:
    """Return the JSON schema of the settings :func:`from_settings` accepts.

    Returns:
        ``FinetuneConfig``'s schema without Studio-owned paths, with
        ``base_model_path`` defaulting to :data:`DEFAULT_BASE_MODEL`.
    """
    from pydantic import TypeAdapter  # ruff: ignore[import-outside-top-level]

    schema = TypeAdapter(FinetuneConfig).json_schema()
    properties = schema["properties"]
    for name in STUDIO_OWNED_FIELDS:
        properties.pop(name, None)
    properties["base_model_path"]["default"] = DEFAULT_BASE_MODEL
    schema["required"] = [
        name for name in schema.get("required", []) if name not in STUDIO_OWNED_FIELDS | {"base_model_path"}
    ]
    schema["title"] = SCHEMA_TITLE
    schema["additionalProperties"] = False
    return schema


__all__ = [
    "DEFAULT_BASE_MODEL",
    "FINETUNE_CONFIG_REVISION",
    "FINETUNE_CONFIG_SHA256",
    "FinetuneConfig",
    "config_schema",
    "from_settings",
    "to_argv",
]
