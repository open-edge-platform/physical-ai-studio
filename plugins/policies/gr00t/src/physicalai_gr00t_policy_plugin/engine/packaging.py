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
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from physicalai.engine import copy_files, staged_package
from physicalai.inference.data.features import InferenceFeature, InferenceFeatureDtype, InferenceFeatureType
from physicalai.inference.manifest import ComponentSpec, Manifest, MetadataSpec, ModelSpec, PolicySource, PolicySpec

from physicalai_gr00t_policy_plugin.runtime.descriptor import (
    ARTIFACT_NAME,
    BACKEND,
    DESCRIPTOR_NAME,
    FORMAT_NATIVE,
    FORMAT_OPENVINO,
    FORMAT_VERSION,
    POLICY,
    RUN_INFO_NAME,
    BinaryGripper,
    IoSpec,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

_CREATED_BY = "physicalai-gr00t-policy-plugin"
_DEFAULT_IMAGE_SIZE = (256, 256)
_IMAGE_SIZE_RANK = 2
# Upstream EmbodimentTag enum-name -> processor_config.json modality_configs value aliases.
_EMBODIMENT_TAG_ALIASES: dict[str, str] = {
    "xdof": "xdof_relative_eef_relative_joint",
    "xdof_subtask": "xdof_relative_eef_relative_joint_subtask",
    "real_g1": "real_g1_relative_eef_relative_joints",
    "real_r1_pro_sharpa": "real_r1_pro_sharpa_relative_eef",
    "real_r1_pro_sharpa_human": "real_r1_pro_sharpa_relative_eef_human",
    "real_r1_pro_sharpa_maxinsights": "real_r1_pro_sharpa_relative_eef_maxinsights",
    "real_r1_pro_sharpa_mecka": "real_r1_pro_sharpa_relative_eef_mecka",
    "unitree_g1": "unitree_g1_full_body_with_waist_height_nav_cmd",
    "libero_panda": "libero_sim",
}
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
    postprocessors = _postprocessors(io, n_action_steps, gripper)
    input_features, output_features = _manifest_features(
        checkpoint,
        io=io,
        embodiment_tag=run_info.get("embodiment_tag"),
        n_action_steps=n_action_steps,
    )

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
        postprocessors=postprocessors,
        input_features=input_features,
        output_features=output_features,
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
    input_features, output_features = _manifest_features(
        checkpoint,
        io=io,
        embodiment_tag=run_info.get("embodiment_tag"),
        n_action_steps=n_action_steps,
    )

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
        input_features=input_features,
        output_features=output_features,
        sources=(checkpoint,),
    )


def _write_package(
    output: Path,
    *,
    io: IoSpec,
    run_info: Mapping[str, Any],
    populate: Callable[[Path], dict[str, Any]],
    postprocessors: list[dict[str, Any]],
    input_features: Sequence[ComponentSpec] = (),
    output_features: Sequence[ComponentSpec] = (),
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
                input_features=list(input_features),
                output_features=list(output_features),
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
        if isinstance(n_action_steps, bool) or not isinstance(n_action_steps, int) or n_action_steps < 1:
            msg = f"n_action_steps must be positive, got {n_action_steps}."
            raise ValueError(msg)
        # Runtime's own trimmer, declared like the library's ACT, SmolVLA and Pi0.5 exports.
        specs.append({"type": "action_chunk_trimmer", "n_action_steps": n_action_steps})
    return specs


def processor_modality_config(checkpoint: Path, embodiment_tag: object) -> Mapping[str, Any] | None:
    """Read the embodiment's modality config entry from a GR00T checkpoint's ``processor_config.json``.

    Never follows symlinks and supports both exact/lowercase values and canonical upstream
    ``EmbodimentTag`` enum names (for example ``LIBERO_PANDA`` -> ``libero_sim``).

    Returns:
        The matched embodiment modality mapping, or ``None`` when unavailable.
    """
    if not isinstance(embodiment_tag, str) or not embodiment_tag.strip():
        return None
    processor_dir = checkpoint / "processor"
    candidates = [checkpoint / "processor_config.json"]
    if not processor_dir.is_symlink():
        candidates.append(processor_dir / "processor_config.json")
    data = next((parsed for path in candidates if (parsed := _read_checkpoint_json(path))), {})
    processor_kwargs = data.get("processor_kwargs")
    modality_configs = processor_kwargs.get("modality_configs") if isinstance(processor_kwargs, Mapping) else None
    if not isinstance(modality_configs, Mapping):
        return None
    tag = embodiment_tag.strip()
    lowered = tag.lower()
    canonical = _EMBODIMENT_TAG_ALIASES.get(lowered)
    for key in (tag, lowered, canonical):
        if key is not None and isinstance(entry := modality_configs.get(key), Mapping):
            return entry
    return None


def _read_checkpoint_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _positive_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _feature_spec(ftype: str, shape: Sequence[int], name: str, dtype: str) -> ComponentSpec:
    return ComponentSpec.from_class(
        InferenceFeature,
        ftype=InferenceFeatureType(ftype),
        shape=tuple(shape),
        name=name,
        dtype=InferenceFeatureDtype(dtype),
    )


def _image_shape(config: Mapping[str, Any]) -> tuple[int, int, int]:
    target_size = config.get("image_target_size")
    if (
        isinstance(target_size, (list, tuple))
        and len(target_size) == _IMAGE_SIZE_RANK
        and (height := _positive_int(target_size[0])) is not None
        and (width := _positive_int(target_size[1])) is not None
    ):
        return (height, width, 3)
    shortest_edge = _positive_int(config.get("shortest_image_edge"))
    if shortest_edge is not None:
        return (shortest_edge, shortest_edge, 3)
    return (*_DEFAULT_IMAGE_SIZE, 3)


def _action_horizon(
    config: Mapping[str, Any],
    modality_config: Mapping[str, Any] | None,
) -> int | None:
    if modality_config is not None:
        action_cfg = modality_config.get("action")
        delta_indices = action_cfg.get("delta_indices") if isinstance(action_cfg, Mapping) else None
        if (
            isinstance(delta_indices, list)
            and delta_indices
            and all(isinstance(idx, int) and not isinstance(idx, bool) for idx in delta_indices)
        ):
            return len(delta_indices)
    return _positive_int(config.get("action_horizon"))


def _manifest_features(
    checkpoint: Path,
    *,
    io: IoSpec,
    embodiment_tag: object,
    n_action_steps: int | None,
) -> tuple[list[ComponentSpec], list[ComponentSpec]]:
    """Derive Runtime ``input_features`` and ``output_features`` from ``IoSpec`` and checkpoint metadata.

    Returns:
        Tuple of ``(input_features, output_features)`` component specs for ``manifest.json``.
    """
    config = _read_checkpoint_json(checkpoint / "config.json")
    modality_config = processor_modality_config(checkpoint, embodiment_tag)
    image_shape = _image_shape(config)

    inputs: list[ComponentSpec] = [
        _feature_spec("VISUAL", image_shape, f"images.{camera}" if camera else "images", "uint8")
        for camera in dict.fromkeys(io.cameras.values())
    ]
    if io.state_dim > 0:
        inputs.append(_feature_spec("STATE", (io.state_dim,), "state", "float32"))
    # GR00T policies always condition on a language prompt (split_observation requires "task").
    inputs.append(_feature_spec("LANGUAGE", (), "task", "string"))

    outputs: list[ComponentSpec] = []
    if io.action_dim > 0:
        horizon = _action_horizon(config, modality_config)
        if horizon is not None:
            effective_chunk = min(horizon, n_action_steps) if n_action_steps is not None else horizon
            action_shape: tuple[int, ...] = (effective_chunk, io.action_dim)
        elif n_action_steps is not None:
            action_shape = (n_action_steps, io.action_dim)
        else:
            action_shape = (io.action_dim,)
        outputs.append(_feature_spec("ACTION", action_shape, "action", "float32"))
    return inputs, outputs


def _complete_ov_config(checkpoint: Path, config_dir: Path) -> None:
    """Add processor files that the Suite exporter only copies from the checkpoint root.

    Fine-tuned checkpoints keep them under ``processor/``; the single-IR loader
    needs them next to ``config.json``.

    Raises:
        ValueError: If a candidate processor directory or file is a symbolic link.
    """
    config_dir.mkdir(parents=True, exist_ok=True)
    processor_dir = checkpoint / "processor"
    if processor_dir.is_symlink():
        msg = "Checkpoint path processor is a symbolic link; materialize the checkpoint first."
        raise ValueError(msg)
    for name in _PROCESSOR_FILES:
        target = config_dir / name
        if target.is_file():
            continue
        for candidate in (checkpoint / name, processor_dir / name):
            if candidate.is_symlink():
                relative = candidate.relative_to(checkpoint).as_posix()
                msg = f"Checkpoint path {relative} is a symbolic link; materialize the checkpoint first."
                raise ValueError(msg)
            if candidate.is_file():
                shutil.copy2(candidate, target)
                break


__all__ = [
    "processor_modality_config",
    "read_run",
    "record_run",
    "write_native_package",
    "write_openvino_package",
]
