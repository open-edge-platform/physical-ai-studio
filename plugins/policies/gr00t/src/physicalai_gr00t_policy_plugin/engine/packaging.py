# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Write Physical AI Runtime packages and run records for GR00T checkpoints.

Layout::

    <package>/
      manifest.json                 Runtime manifest (backend ``gr00t``)
      gr00t_n1d7.gr00t/
        package.json                format, embodiment, I/O mapping, provenance
        model/                      native checkpoint (format ``native``)
        openvino/                   Robotics AI Suite single IR (format ``openvino``)

Packages contain model data and provenance only. Executable code stays in the
installed plugin and its pinned worker environments.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from physicalai.engine import copy_files, staged_package
from physicalai.inference.manifest import ComponentSpec, Manifest, MetadataSpec, ModelSpec, PolicySource, PolicySpec

from physicalai_gr00t_policy_plugin.runtime.descriptor import (
    ARTIFACT_NAME,
    BACKEND,
    DESCRIPTOR_NAME,
    FORMAT_NATIVE,
    FORMAT_OPENVINO,
    FORMAT_VERSION,
    LIBERO_GRIPPER,
    POLICY,
    RUN_INFO_NAME,
    BinaryGripper,
    IoSpec,
    load_descriptor,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

_CREATED_BY = "physicalai-gr00t-policy-plugin"
_NATIVE_FILES = (
    "config.json",
    "model.safetensors.index.json",
    "model-*.safetensors",
    "model.safetensors",
    "processor_config.json",
    "statistics.json",
    "embodiment_id.json",
    "processor/*.json",
    "experiment_cfg/*.json",
    "experiment_cfg/*.yaml",
    RUN_INFO_NAME,
)
_PROCESSOR_FILES = ("processor_config.json", "statistics.json", "embodiment_id.json")


def read_run(directory: str | Path, *, filename: str = RUN_INFO_NAME) -> dict[str, Any]:
    """Read a training run record JSON file from *directory*, returning ``{}`` if absent.

    Returns:
        Parsed JSON object from ``<directory>/<filename>``, or an empty dictionary.

    Raises:
        TypeError: If the file does not contain a JSON object.
    """
    path = Path(directory).expanduser() / filename
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        msg = f"Expected a JSON object in {path}."
        raise TypeError(msg)
    return data


def record_run(
    directory: str | Path,
    data: Mapping[str, Any],
    *,
    merge: bool = True,
    filename: str = RUN_INFO_NAME,
) -> Path:
    """Write or merge a training run record JSON file in *directory*.

    Returns:
        Path to the written record file.
    """
    root = Path(directory).expanduser()
    record = read_run(root, filename=filename) if merge else {}
    record.update(data)
    target = root / filename
    target.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return target


def read_run_info(checkpoint: Path) -> dict[str, Any]:
    """Read the plugin's training record next to a native checkpoint.

    Returns:
        The training record, or an empty mapping for checkpoints trained elsewhere.
    """
    return read_run(checkpoint, filename=RUN_INFO_NAME)


def write_native_package(
    checkpoint: Path,
    output: Path,
    *,
    io: IoSpec,
    run_info: Mapping[str, Any],
    environment: Mapping[str, Any],
    n_action_steps: int | None = None,
    gripper: BinaryGripper | None = None,
) -> Path:
    """Package a native checkpoint for the plugin's PyTorch Runtime path.

    Args:
        checkpoint: Native GR00T checkpoint.
        output: New package directory.
        io: Runtime I/O mapping.
        run_info: Training record of the checkpoint.
        environment: Provenance of the environment that runs the package.
        n_action_steps: Run only the first *n* actions of each predicted chunk.
        gripper: Binary gripper command to send in place of the gripper prediction.

    Returns:
        The completed package directory.
    """

    def populate(artifact: Path) -> dict[str, Any]:
        model_dir = artifact / "model"
        copy_files(checkpoint, model_dir, _NATIVE_FILES)
        if not (model_dir / "config.json").is_file():
            msg = f"No GR00T config.json found in checkpoint {checkpoint}."
            raise FileNotFoundError(msg)
        return {"format": FORMAT_NATIVE, "model_dir": "model", "environment": dict(environment)}

    return _write_package(
        output,
        io=io,
        run_info=run_info,
        populate=populate,
        postprocessors=_postprocessors(io, n_action_steps, gripper),
        sources=(checkpoint,),
    )


def write_openvino_package(
    export: Callable[[Path], dict[str, Any]],
    output: Path,
    *,
    checkpoint: Path,
    io: IoSpec,
    run_info: Mapping[str, Any],
    environment: Mapping[str, Any],
    n_action_steps: int | None = None,
    gripper: BinaryGripper | None = None,
) -> Path:
    """Package an OpenVINO export produced by *export* into ``openvino/``.

    Args:
        export: Callable that writes the Robotics AI Suite single IR into the
            directory it receives and returns the exporter's record.
        output: New package directory.
        checkpoint: Native checkpoint that was exported.
        io: Runtime I/O mapping.
        run_info: Training record of the checkpoint.
        environment: Provenance of the patched environment that exported and runs the package.
        n_action_steps: Run only the first *n* actions of each predicted chunk.
        gripper: Binary gripper command to send in place of the gripper prediction.

    Returns:
        The completed package directory.
    """
    # Check the options before the export runs: it takes minutes.
    postprocessors = _postprocessors(io, n_action_steps, gripper)

    def populate(artifact: Path) -> dict[str, Any]:
        ov_dir = artifact / "openvino"
        result = export(ov_dir)
        _complete_ov_config(checkpoint, ov_dir / "config")
        xml = sorted(path.name for path in ov_dir.glob("*.xml"))
        return {
            "format": FORMAT_OPENVINO,
            "model_dir": "openvino",
            "environment": dict(environment),
            "export": {
                "ir": xml,
                "precision": result.get("precision"),
                "verification": result.get("verification"),
                "llm_lang_tokens": result.get("llm_lang_tokens"),
            },
        }

    return _write_package(
        output,
        io=io,
        run_info=run_info,
        populate=populate,
        postprocessors=postprocessors,
        sources=(checkpoint,),
    )


def _write_package(
    output: Path,
    *,
    io: IoSpec,
    run_info: Mapping[str, Any],
    populate: Callable[[Path], dict[str, Any]],
    postprocessors: list[dict[str, Any]],
    sources: Iterable[Path] = (),
) -> Path:
    destination = Path(output).expanduser()
    with staged_package(destination, sources=sources) as staged:
        artifact = staged / ARTIFACT_NAME
        artifact.mkdir(parents=True)
        details = populate(artifact)
        descriptor = {
            "format_version": FORMAT_VERSION,
            "policy": POLICY,
            "embodiment_tag": run_info.get("embodiment_tag"),
            "io": io.to_dict(),
            "backbone_source": run_info.get("backbone_source"),
            "backbone_override": bool(run_info.get("backbone_override")),
            "training": dict(run_info),
            **details,
        }
        (artifact / DESCRIPTOR_NAME).write_text(json.dumps(descriptor, indent=2) + "\n", encoding="utf-8")
        Manifest(
            policy=PolicySpec(name=POLICY, source=PolicySource()),
            model=ModelSpec(
                artifacts={BACKEND: ARTIFACT_NAME},
                postprocessors=[ComponentSpec(**spec) for spec in postprocessors],
            ),
            metadata=MetadataSpec(created_by=_CREATED_BY),
        ).save(staged / "manifest.json")
    return destination


def _postprocessors(io: IoSpec, n_action_steps: int | None, gripper: BinaryGripper | None) -> list[dict[str, Any]]:
    """Describe the Runtime postprocessors for the export options, in manifest form.

    Returns:
        ``type`` component descriptions, applied in order.

    Raises:
        ValueError: If *n_action_steps* is not positive, or *gripper* names an action key that is
            not one column of the I/O mapping.
    """
    specs: list[dict[str, Any]] = []
    if gripper is not None:
        bounds = io.action.get(gripper.key)
        if bounds is None or bounds[1] - bounds[0] != 1:
            msg = f"Gripper key {gripper.key!r} is not a single action column of {sorted(io.action)}."
            raise ValueError(msg)
        specs.append({
            "type": "binary_gripper",
            "index": bounds[0],
            "threshold": gripper.threshold,
            "open_command": gripper.open_command,
            "close_command": gripper.close_command,
        })
    if n_action_steps is not None:
        if n_action_steps < 1:
            msg = f"n_action_steps must be positive, got {n_action_steps}."
            raise ValueError(msg)
        # Runtime's own trimmer, declared like the library's ACT, SmolVLA and Pi0.5 exports.
        specs.append({"type": "action_chunk_trimmer", "n_action_steps": n_action_steps})
    return specs


def _complete_ov_config(checkpoint: Path, config_dir: Path) -> None:
    """Add processor files that the Suite exporter only copies from the checkpoint root.

    Fine-tuned checkpoints keep them under ``processor/``; the single-IR loader
    needs them next to ``config.json``.
    """
    config_dir.mkdir(parents=True, exist_ok=True)
    for name in _PROCESSOR_FILES:
        target = config_dir / name
        if target.is_file():
            continue
        for candidate in (checkpoint / name, checkpoint / "processor" / name):
            if candidate.is_file():
                shutil.copy2(candidate, target)
                break


__all__ = [
    "ARTIFACT_NAME",
    "BACKEND",
    "DESCRIPTOR_NAME",
    "FORMAT_NATIVE",
    "FORMAT_OPENVINO",
    "LIBERO_GRIPPER",
    "POLICY",
    "RUN_INFO_NAME",
    "BinaryGripper",
    "IoSpec",
    "load_descriptor",
    "read_run",
    "read_run_info",
    "record_run",
    "write_native_package",
    "write_openvino_package",
]
