# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""OpenVINO Runtime package writer: converted in the locked export worker, run without StarVLA or torch."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from physicalai.engine import run_job, staged_package
from physicalai.inference.manifest import Manifest, MetadataSpec, ModelSpec, PolicySource, PolicySpec

from physicalai_starvla_policy_plugin import envs
from physicalai_starvla_policy_plugin.models import DEFAULT_BACKBONE, unsupported_backbone
from physicalai_starvla_policy_plugin.runtime import openvino_pipeline as pipeline
from physicalai_starvla_policy_plugin.runtime.descriptor import (
    ARTIFACT,
    OPENVINO_ARTIFACT,
    OPENVINO_BACKEND,
    IoSpec,
    framework_from_config,
    load_openvino_descriptor,
    parse_config_overrides,
)

from .packaging import write_package

if TYPE_CHECKING:
    from collections.abc import Sequence

BACKEND = OPENVINO_BACKEND
WEIGHT_FORMATS = pipeline.WEIGHT_FORMATS


def _check_backbone(config_file: Path) -> None:
    """Refuse a backbone the OpenVINO export cannot convert; a missing config is left to the native export.

    Raises:
        ValueError: If the backbone is not Qwen3-VL, or is a type StarVLA cannot load.
    """
    config = json.loads(config_file.read_text(encoding="utf-8")) if config_file.is_file() else None
    problem = unsupported_backbone(config)
    if problem is not None:
        raise ValueError(problem)
    if config is not None and config.get("model_type") != DEFAULT_BACKBONE:
        msg = "The OpenVINO export supports Qwen3-VL backbones."
        raise ValueError(msg)


def write_openvino_package(
    checkpoint: Path,
    output: Path,
    *,
    backbone: Path,
    io: IoSpec,
    unnorm_key: str,
    weights: str = "fp16",
    image_size: Sequence[int] | None = None,
    interpreter: str | Path | None = None,
    overrides: Sequence[str] = (),
) -> Path:
    """Convert a checkpoint to an OpenVINO Runtime package in the locked export environment.

    The native package is staged first (same validation as a native export), converted on CPU
    by the export worker, and checked there against StarVLA's PyTorch implementation. Only the
    OpenVINO graphs, token embeddings, tokenizer and metadata are kept. ``overrides`` change the
    staged native package's config, which the graphs are built from, and are recorded in the package.

    Returns:
        Completed Runtime package directory.

    Raises:
        ValueError: If options are invalid.
    """
    if weights not in WEIGHT_FORMATS:
        msg = f"weights must be one of {', '.join(WEIGHT_FORMATS)}."
        raise ValueError(msg)
    if image_size is not None and (len(image_size) != 2 or any(type(v) is not int or v <= 0 for v in image_size)):  # ruff: ignore[magic-value-comparison]
        msg = "image_size must be (height, width) in pixels."
        raise ValueError(msg)
    # Refuse bad overrides, other frameworks and backbones before staging a native package, which copies the backbone.
    parse_config_overrides(overrides)
    run_config = checkpoint.expanduser().resolve().parents[1] / "config.yaml"
    if run_config.is_file():
        envs.for_openvino_export(framework_from_config(run_config) or "")
    _check_backbone(Path(backbone).expanduser() / "config.json")
    destination = output.expanduser().resolve()
    with staged_package(output, sources=(checkpoint, backbone)) as staged:
        with tempfile.TemporaryDirectory(prefix=".starvla-openvino-", dir=destination.parent) as temp:
            native = write_package(
                checkpoint,
                Path(temp) / "native",
                backbone=backbone,
                io=io,
                unnorm_key=unnorm_key,
                overrides=overrides,
            )
            native_descriptor = json.loads((native / ARTIFACT / "package.json").read_text())
            policy = native_descriptor["policy"]
            spec = envs.for_openvino_export(policy)
            artifact = staged / OPENVINO_ARTIFACT
            run_job(
                spec.env,
                envs.WORKER_DIR,
                "export",
                handler="starvla_openvino_export",
                kwargs={
                    "artifact": str(native / ARTIFACT),
                    "output": str(artifact),
                    "weights": weights,
                    "image_size": list(image_size) if image_size is not None else None,
                },
                device="cpu",
                interpreter=interpreter,
                extra_env={"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            )
        descriptor_path = artifact / pipeline.DESCRIPTOR
        descriptor = json.loads(descriptor_path.read_text())
        descriptor["export_environment"] = spec.provenance()
        if "config_overrides" in native_descriptor:
            descriptor["config_overrides"] = native_descriptor["config_overrides"]
        descriptor_path.write_text(json.dumps(descriptor, indent=2) + "\n")
        load_openvino_descriptor(artifact)
        Manifest(
            policy=PolicySpec(name=policy, source=PolicySource()),
            model=ModelSpec(artifacts={BACKEND: OPENVINO_ARTIFACT}),
            metadata=MetadataSpec(created_by="physicalai-starvla-policy-plugin"),
        ).save(staged / "manifest.json")
    return destination
