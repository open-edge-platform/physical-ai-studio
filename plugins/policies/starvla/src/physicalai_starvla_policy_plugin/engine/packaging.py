# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native StarVLA Runtime package writer (Studio side)."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from physicalai.engine import staged_package
from physicalai.inference.manifest import Manifest, MetadataSpec, ModelSpec, PolicySource, PolicySpec
from physicalai.inference.utils import contained_path

from physicalai_starvla_policy_plugin import envs
from physicalai_starvla_policy_plugin.models import (
    BACKBONES,
    FAST_TOKENIZER_FILES,
    PACKAGE_CHECKPOINT,
    WORLD_MODEL_FRAMEWORKS,
    WORLD_MODELS,
    unsupported_backbone,
    world_model_problem,
)
from physicalai_starvla_policy_plugin.runtime.descriptor import (
    ACTION_MARKER,
    ARTIFACT,
    BACKEND,
    FAST_DIR,
    WORLD_MODEL_FOLDERS,
    IoSpec,
    checkpoint_uses_state,
    config_value,
    copy_config,
    framework_from_config,
    parse_config_overrides,
)
from physicalai_starvla_policy_plugin.runtime.native import load_descriptor

if TYPE_CHECKING:
    from collections.abc import Sequence


def backbone_from_config(config_yaml: str | Path | None, overrides: Sequence[str] = ()) -> str:
    """Return the backbone type StarVLA loads for a training config.

    World-model frameworks read ``framework.world_model.base_wm``; the others
    ``framework.qwenvl.base_vlm``.

    Returns:
        A key of ``envs.BACKBONE_ENVIRONMENTS``.
    """
    policy = framework_from_config(config_yaml, overrides)
    key = "framework.world_model.base_wm" if policy in WORLD_MODEL_FRAMEWORKS else "framework.qwenvl.base_vlm"
    return envs.backbone_for(policy, config_value(config_yaml, overrides, key))


def write_package(
    checkpoint: Path,
    output: Path,
    *,
    backbone: Path,
    io: IoSpec,
    unnorm_key: str,
    overrides: Sequence[str] = (),
) -> Path:
    """Atomically package a local safetensors checkpoint and local backbone for Runtime.

    Existing exports are never overwritten. Only model data is copied; package
    configuration cannot introduce Python files into the worker environment. A checkpoint
    trained without proprioceptive state (StarVLA's ``include_state``, off by default) gets a
    package that maps none, so Runtime neither requires nor sends it.

    ``overrides`` (``KEY=VALUE``) change the packaged ``config.yaml``, which the worker and the
    OpenVINO export build the model from; the run's own config is left as trained, and
    ``package.json`` records them. Settings the package is built from are refused.

    Returns:
        Completed Runtime package directory.

    Raises:
        ValueError: If model files, normalization key, or paths are invalid.
    """
    parsed_overrides = parse_config_overrides(overrides)
    checkpoint = checkpoint.expanduser().resolve(strict=True)
    if checkpoint.suffix != ".safetensors" or not checkpoint.is_file():
        msg = "Export needs a local .safetensors checkpoint, not a pickle/.pt file."
        raise ValueError(msg)
    run_dir = checkpoint.parents[1]
    for name in ("config.yaml", "dataset_statistics.json"):
        contained_path(run_dir, name, kind="file")
    backbone = backbone.expanduser().resolve(strict=True)
    spec, folder = _package_environment(run_dir / "config.yaml", backbone)
    if not checkpoint_uses_state(run_dir / "config.yaml"):
        io = replace(io, state={})
    stats = json.loads((run_dir / "dataset_statistics.json").read_text())
    if not isinstance(stats, dict) or unnorm_key not in stats:
        msg = "unnorm_key is not present in the checkpoint's dataset statistics."
        raise ValueError(msg)
    fast = _fast_tokenizer(run_dir / "config.yaml") if spec.policy == "QwenFast" else None
    if not any(backbone.rglob("*.safetensors") if folder in WORLD_MODEL_FOLDERS else backbone.glob("*.safetensors")):
        msg = "The local backbone must contain safetensors weights."
        raise ValueError(msg)

    destination = output.expanduser().resolve()
    with staged_package(output, sources=(checkpoint, backbone)) as staged:
        artifact = staged / ARTIFACT
        model = artifact / "model"
        (model / "checkpoints").mkdir(parents=True)
        shutil.copy2(checkpoint, model / "checkpoints" / "model.safetensors")
        shutil.copy2(run_dir / "dataset_statistics.json", model / "dataset_statistics.json")
        copy_config(run_dir / "config.yaml", model / "config.yaml", parsed_overrides)
        _copy_backbone(backbone, artifact / folder)
        descriptor: dict[str, Any] = {
            "format_version": 1,
            "policy": spec.policy,
            "environment": spec.provenance(),
            "checkpoint": PACKAGE_CHECKPOINT,
            "unnorm_key": unnorm_key,
            "io": io.to_dict(),
            "backbone": folder,
        }
        if parsed_overrides:
            descriptor["config_overrides"] = [item.removeprefix("--") for item in overrides]
        if fast is not None:
            (artifact / FAST_DIR).mkdir()
            for name in FAST_TOKENIZER_FILES:
                shutil.copy2(fast / name, artifact / FAST_DIR / name)
            descriptor["fast_tokenizer"] = FAST_DIR
        (artifact / "package.json").write_text(json.dumps(descriptor, indent=2) + "\n")
        load_descriptor(artifact)
        Manifest(
            policy=PolicySpec(name=spec.policy, source=PolicySource()),
            model=ModelSpec(artifacts={BACKEND: ARTIFACT}),
            metadata=MetadataSpec(created_by="physicalai-starvla-policy-plugin"),
        ).save(staged / "manifest.json")
    return destination


def _package_environment(config_yaml: Path, backbone: Path) -> tuple[envs.PolicyEnvironment, str]:
    """Return the environment a run's package runs in, and the package folder for its backbone.

    Returns:
        The framework's environment on the backbone's type, and the folder name.
    """
    policy = framework_from_config(config_yaml) or ""
    kind, folder = _backbone_folder(backbone, policy)
    return envs.for_policy(policy, kind), folder


def _backbone_folder(backbone: Path, policy: str) -> tuple[str, str]:
    """Return a backbone's type and the package folder named for it.

    StarVLA selects the VLM or world-model implementation, and enables action tokens, by substrings
    of its path.

    Returns:
        The backbone type and the folder name, keeping StarVLA's "-Action" marker.

    Raises:
        ValueError: If the backbone is not a supported type for the framework.
    """
    if policy in WORLD_MODEL_FRAMEWORKS:
        kind = WORLD_MODEL_FRAMEWORKS[policy]
        problem = world_model_problem(backbone, kind)
        if problem is not None:
            msg = f"{policy} needs a {WORLD_MODELS[kind][0]} world model. {problem}"
            raise ValueError(msg)
        return kind, WORLD_MODELS[kind][0]
    config = json.loads(contained_path(backbone, "config.json", kind="file").read_text())
    problem = unsupported_backbone(config)
    if problem is not None:
        raise ValueError(problem)
    model_type = config.get("model_type") if isinstance(config, dict) else None
    if model_type not in BACKBONES:
        msg = "This plugin requires a Qwen3-VL or Qwen3.5 backbone."
        raise ValueError(msg)
    return model_type, BACKBONES[model_type] + (ACTION_MARKER if ACTION_MARKER in backbone.name else "")


def _fast_tokenizer(config_yaml: Path) -> Path:
    """Return the FAST tokenizer folder a QwenFast run was trained with.

    Raises:
        ValueError: If the run's config does not name an absolute folder with the tokenizer files.
    """
    import yaml  # ruff: ignore[import-outside-top-level]  # Only needed when reading training configs.

    data = yaml.safe_load(config_yaml.read_text(encoding="utf-8"))
    framework = data.get("framework") if isinstance(data, dict) else None
    action_model = framework.get("action_model") if isinstance(framework, dict) else None
    path = action_model.get("fast_tokenizer_path") if isinstance(action_model, dict) else None
    folder = Path(str(path)) if path else None
    if (
        folder is None
        or not folder.is_absolute()
        or not all((folder / name).is_file() for name in FAST_TOKENIZER_FILES)
    ):
        msg = "QwenFast packages carry the FAST tokenizer: set the run's framework.action_model.fast_tokenizer_path."
        raise ValueError(msg)
    return folder


def _copy_backbone(source: Path, destination: Path) -> None:
    destination.mkdir()
    for path in source.rglob("*"):
        if path.suffix not in {".json", ".safetensors", ".txt", ".model", ".jinja"}:
            continue
        if any(part.startswith(".") for part in path.relative_to(source).parts):
            continue  # Download metadata, such as huggingface_hub's .cache folder.
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(source) or not resolved.is_file():
            msg = "Materialize backbone symlinks inside the source directory before export."
            raise ValueError(msg)
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(resolved, target)
