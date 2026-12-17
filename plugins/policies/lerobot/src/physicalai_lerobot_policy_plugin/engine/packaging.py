# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Package native LeRobot checkpoints in the Physical AI Runtime format."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from physicalai.engine import copy_files, staged_package

from physicalai_lerobot_policy_plugin.validation import (
    require_supported_policy,
    validate_peft_adapter_config,
    validate_processor_configs,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from physicalai.engine import Run
    from physicalai.inference.manifest import ComponentSpec

logger = logging.getLogger(__name__)
_ACTION_CHUNK_TRIMMER = "physicalai.inference.postprocessors.ActionChunkTrimmer"
_ACTION_CHUNK_RANK = 2
# Preprocessor steps (registry_name or short class name) that consume language/task prompts.
_LANGUAGE_PREPROCESSOR_STEPS = frozenset({
    "tokenizer_processor",
    "TokenizerProcessorStep",
    "action_tokenizer_processor",
    "ActionTokenizerProcessorStep",
    "smolvla_new_line_processor",
    "NewLineTaskProcessorStep",
    "pi0_new_line_processor",
    "Pi0NewLineProcessor",
    "pi05_prepare_state_tokenizer_processor_step",
    "Pi05PrepareStateTokenizerProcessorStep",
    "pi0_fast_prepare_state_tokenizer_processor_step",
    "Pi0FastPrepareStateAndLanguageTokenizerProcessorStep",
    "cosmos3_prompt_processor",
    "Cosmos3PromptProcessorStep",
    "cosmos3_tokenizer_processor",
    "Cosmos3TokenizerProcessorStep",
    "dm05_task_processor",
    "DM05TaskProcessor",
    "dm05_tokenizer_processor",
    "DM05TokenizerProcessorStep",
    "eo1_conversation_template_processor",
    "EO1PrepareModelMessagesStep",
    "eo1_qwen_processor",
    "EO1QwenProcessorStep",
    "fineart_vla_text_tokenizer",
    "FineARTVLATextTokenizerStep",
    "g05_tokenizer",
    "G05TokenizerStep",
    "groot_n1_7_vlm_encode_v1",
    "GrootN17VLMEncodeStep",
    "lawam_qwen_inputs",
    "LaWAMQwenInputsProcessorStep",
    "lawam_prepare_batch",
    "LaWAMPrepareBatchProcessorStep",
    "lingbot_vla_v2_chat_template",
    "LingbotVLAV2ChatTemplateProcessorStep",
    "longwam_prompt",
    "LongWAMPrompt",
    "molmoact2_pack_inputs",
    "MolmoAct2PackInputsProcessorStep",
    "multi_task_dit_task_tokenizer",
    "DedupTaskTokenizerProcessorStep",
    "wall_oss_05_tokenizer",
    "WallOSS05TokenizerStep",
    "wall_oss_05_task_passthrough",
    "WallOSS05TaskPassthrough",
    "wall_x_task_processor",
    "WallXTaskProcessor",
    "wall_x_prompt",
    "WallXPromptProcessorStep",
    "wall_x_tokenizer",
    "WallXTokenizerStep",
})
# Config keys indicating model-side language conditioning for native checkpoints without a tokenizer step.
_LANGUAGE_CONFIG_KEYS = (
    "task_field",
    "prompt_template",
    "text_encoder_id",
    "text_encoder_model_id",
    "text_encoder_device",
    "vlm_model_name",
    "tokenizer_name",
    "tokenizer_max_length",
    "max_text_length",
)
# physicalai.inference.data.features.InferenceFeatureDtype supports only
# float32, float16, uint8, int64, bool, and string; Runtime's bundle adapter
# casts arrays back to each tensor's exact frame_dtypes at inference time.
_SAFETENSORS_DTYPES = {
    "F32": "float32",
    "F16": "float16",
    "BF16": "float32",
    "F64": "float32",
    "U8": "uint8",
    "I64": "int64",
    "I32": "int64",
    "I16": "int64",
    "I8": "int64",
    "U16": "int64",
    "U32": "int64",
    "U64": "int64",
    "BOOL": "bool",
}


def package_lerobot_checkpoint(
    source: Run | str | Path,
    output_dir: Path,
    *,
    use_ema: bool | None = None,
) -> Path:
    """Copy a native LeRobot model directory into a Runtime package.

    The native checkpoint remains under ``<policy>.lerobot/pretrained_model``.
    Runtime locates the ``.lerobot`` directory through its adapter suffix
    lookup; the manifest also declares that artifact for backend detection.

    Args:
        source: Native ``pretrained_model`` / ``pretrained_model_ema`` directory, a
            containing checkpoint directory, a run output directory, or a LeRobot Engine ``Run``.
        output_dir: New directory where the package will be created.
        use_ema: Whether to select EMA weights (``pretrained_model_ema``) when resolving
            from a run/checkpoint step directory or ``Run``. ``None`` prefers EMA when
            configured and valid. Explicit model directory paths are always respected verbatim.

    Returns:
        The completed Runtime package directory.
    """
    native_dir = native_model_directory(source, use_ema=use_ema)
    policy_name = require_supported_policy(policy_name_from_dir(native_dir))
    # Runtime loads these processors; fail here rather than when the package is loaded.
    validate_processor_configs(native_dir)
    adapter_config = native_dir / "adapter_config.json"
    if adapter_config.exists() or adapter_config.is_symlink():
        validate_peft_adapter_config(native_dir)
    with staged_package(output_dir, sources=(native_dir,)) as package_root:
        artifact_name = f"{policy_name}.lerobot"
        copy_files(native_dir, package_root / artifact_name / "pretrained_model")
        _write_native_manifest(package_root, policy_name, artifact_name)
    return Path(output_dir).expanduser().resolve()


def package_lerobot_bundle(
    bundle_dir: Path,
    output_dir: Path,
    *,
    policy_name: str,
    export_backend: str,
    environment: Mapping[str, Any] | None = None,
    n_action_steps: int | None = None,
) -> Path:
    """Wrap an unmodified ``lerobot-export`` bundle folder in a Physical AI Runtime package.

    The original LeRobot bundle folder is placed verbatim under
    ``<policy>.lerobot-bundle/`` so the same artifact runs under both
    ``InferenceModel(package)`` and upstream ``lerobot-rollout --bundle.path=...``.

    Args:
        bundle_dir: Verified bundle folder produced by ``lerobot-export``.
        output_dir: New directory where the Runtime package will be created.
        policy_name: Validated LeRobot policy type.
        export_backend: Export backend name (``"openvino"`` or ``"executorch_openvino"``).
        environment: Optional ``isolate.environment_record(...)`` for Tier 2 provenance checks.
        n_action_steps: Optional ``ActionChunkTrimmer`` postprocessor limit.

    Returns:
        The completed Runtime package directory.

    Raises:
        FileNotFoundError: If *bundle_dir* does not contain ``export.json``.
        ValueError: If *n_action_steps* is invalid.
    """
    validated_policy = require_supported_policy(policy_name)
    resolved_bundle = Path(bundle_dir).expanduser().resolve(strict=True)
    if not resolved_bundle.is_dir() or not (resolved_bundle / "export.json").is_file():
        msg = f"LeRobot bundle is missing export.json: {resolved_bundle}"
        raise FileNotFoundError(msg)
    if n_action_steps is not None and (
        not isinstance(n_action_steps, int) or isinstance(n_action_steps, bool) or n_action_steps < 1
    ):
        msg = f"n_action_steps must be a positive integer, got {n_action_steps!r}."
        raise ValueError(msg)

    export_manifest = _read_json_object(resolved_bundle / "export.json")
    package_metadata: dict[str, object] = {
        "source_framework": "lerobot",
        "export_backend": export_backend,
        "bundle_runtime": export_manifest.get("runtime"),
        "policy": validated_policy,
        "tolerance": export_manifest.get("tolerance"),
    }
    if n_action_steps is not None:
        package_metadata["n_action_steps"] = n_action_steps
    if environment is not None:
        package_metadata["environment"] = dict(environment)

    with staged_package(output_dir, sources=(resolved_bundle,)) as package_root:
        artifact_name = f"{validated_policy}.lerobot-bundle"
        copy_files(resolved_bundle, package_root / artifact_name)
        _write_bundle_manifest(
            package_root,
            validated_policy,
            artifact_name,
            n_action_steps=n_action_steps,
            extra=package_metadata,
        )
    return Path(output_dir).expanduser().resolve()


def native_model_directory(source: Run | str | Path, *, use_ema: bool | None = None) -> Path:
    """Resolve a Run, checkpoint, or run directory to its native model folder.

    Precedence:
    1. Explicit model directory paths (``.../pretrained_model``, ``.../pretrained_model_ema``,
       or any directory directly containing ``config.json``) are always returned verbatim.
    2. Run directories, checkpoint step directories, and ``Run`` objects resolve according to
       *use_ema*:
       - ``True``: require ``pretrained_model_ema/config.json``.
       - ``False``: require ``pretrained_model/config.json``.
       - ``None`` (default): select ``pretrained_model_ema`` when it contains a valid
         ``config.json`` and ``train_config.json`` does not explicitly disable EMA
         (``"ema": null``); otherwise select ``pretrained_model``.

    Args:
        source: LeRobot Run, checkpoint folder, or model directory.
        use_ema: Optional EMA selection override for run/step directories and ``Run`` inputs.

    Returns:
        Resolved ``pretrained_model`` or ``pretrained_model_ema`` directory.

    Raises:
        TypeError: If *use_ema* is not a bool/None or a Run lacks a path-like checkpoint.
        ValueError: If a candidate model folder escapes the source directory.
    """
    if use_ema is not None and not isinstance(use_ema, bool):
        msg = f"use_ema must be a bool or None, got {type(use_ema).__name__}."
        raise TypeError(msg)

    if not isinstance(source, (str, Path)):
        return _resolve_run_model_directory(source, use_ema=use_ema)

    source_path = Path(source).expanduser()
    if source_path.is_file():
        if source_path.name not in {"config.json", "train_config.json"}:
            msg = f"Expected a LeRobot model directory, got file {source_path.name!r}."
            raise ValueError(msg)
        source_path = source_path.parent

    root = source_path.resolve(strict=True)
    if not root.is_dir():
        msg = f"LeRobot checkpoint is not a directory: {root}"
        raise ValueError(msg)

    if (root / "config.json").is_file():
        if (use_ema is True and root.name == "pretrained_model") or (
            use_ema is False and root.name == "pretrained_model_ema"
        ):
            logger.warning(
                "Ignoring use_ema=%s for explicit LeRobot model directory %s.",
                use_ema,
                root.name,
            )
        return root

    step_dir = _resolve_step_directory(root)
    return _select_model_in_step_dir(step_dir, root=root, use_ema=use_ema)


def _resolve_run_model_directory(source: Run, *, use_ema: bool | None) -> Path:
    if getattr(source, "framework", None) != "lerobot":
        msg = "The source Run must belong to the 'lerobot' framework."
        raise ValueError(msg)
    checkpoint = getattr(source, "checkpoint", None)
    if not isinstance(checkpoint, (str, Path)):
        msg = "The LeRobot Run has no native checkpoint to export."
        raise TypeError(msg)
    checkpoint_path = Path(checkpoint).expanduser()
    if checkpoint_path.name in {"pretrained_model", "pretrained_model_ema"}:
        step_dir = checkpoint_path.parent.resolve(strict=True)
        if use_ema is None and checkpoint_path.name == "pretrained_model_ema":
            resolved = checkpoint_path.resolve(strict=True)
            if not resolved.is_relative_to(step_dir):
                msg = "The native LeRobot model directory escapes the supplied checkpoint directory."
                raise ValueError(msg)
            if (resolved / "config.json").is_file():
                return resolved
        return _select_model_in_step_dir(step_dir, root=step_dir, use_ema=use_ema)
    return native_model_directory(checkpoint_path, use_ema=use_ema)


def _resolve_step_directory(root: Path) -> Path:
    if (root / "pretrained_model" / "config.json").is_file() or (
        root / "pretrained_model_ema" / "config.json"
    ).is_file():
        return root
    last_step = root / "checkpoints" / "last"
    if last_step.is_dir():
        resolved_step = last_step.resolve(strict=True)
        if not resolved_step.is_relative_to(root):
            msg = "The native LeRobot model directory escapes the supplied checkpoint directory."
            raise ValueError(msg)
        return resolved_step
    msg = f"No native LeRobot config.json found under {root}."
    raise FileNotFoundError(msg)


def _select_model_in_step_dir(step_dir: Path, *, root: Path, use_ema: bool | None) -> Path:
    ema_candidate = step_dir / "pretrained_model_ema"
    live_candidate = step_dir / "pretrained_model"

    if use_ema is True:
        if not (ema_candidate / "config.json").is_file():
            msg = f"No EMA LeRobot config.json found under {root}."
            raise FileNotFoundError(msg)
        return _require_contained_dir(ema_candidate, root=root)

    if use_ema is False:
        if not (live_candidate / "config.json").is_file():
            msg = f"No native LeRobot config.json found under {root}."
            raise FileNotFoundError(msg)
        return _require_contained_dir(live_candidate, root=root)

    if (ema_candidate / "config.json").is_file():
        resolved_ema = _require_contained_dir(ema_candidate, root=root)
        if _ema_enabled_for_step(resolved_ema, live_candidate, root=root):
            return resolved_ema

    if (live_candidate / "config.json").is_file():
        return _require_contained_dir(live_candidate, root=root)

    msg = f"No native LeRobot config.json found under {root}."
    raise FileNotFoundError(msg)


def _require_contained_dir(candidate: Path, *, root: Path) -> Path:
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root):
        msg = "The native LeRobot model directory escapes the supplied checkpoint directory."
        raise ValueError(msg)
    return resolved


def _ema_enabled_for_step(resolved_ema: Path, live_candidate: Path, *, root: Path) -> bool:
    train_configs: list[Path] = []
    if (resolved_ema / "train_config.json").is_file():
        train_configs.append(resolved_ema / "train_config.json")
    if (live_candidate / "train_config.json").is_file():
        resolved_live = _require_contained_dir(live_candidate, root=root)
        train_configs.append(resolved_live / "train_config.json")
    for train_config_path in train_configs:
        train_config = _read_json_object(train_config_path)
        if "ema" in train_config:
            return train_config["ema"] is not None
    return True


def policy_name_from_dir(native_dir: Path) -> str:
    """Read and validate LeRobot's native policy type from its JSON config.

    Args:
        native_dir: Resolved LeRobot model directory.

    Returns:
        Safe policy type used for the Runtime artifact directory.

    Raises:
        ValueError: If the saved config contains an invalid policy type.
    """
    train_config_path = native_dir / "train_config.json"
    if train_config_path.is_file():
        train_config = _read_json_object(train_config_path)
        if "policy" in train_config:
            policy = train_config["policy"]
            if policy is not None and not isinstance(policy, dict):
                msg = "LeRobot train_config.json field 'policy' must be an object or null."
                raise ValueError(msg)
            if isinstance(policy, dict) and "type" in policy:
                return require_supported_policy(policy["type"])

    model_config = _read_json_object(native_dir / "config.json")
    if "type" not in model_config:
        msg = "LeRobot config.json is missing its 'type' field."
        raise ValueError(msg)
    return require_supported_policy(model_config["type"])


def _read_json_object(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        msg = f"Expected a JSON object in {path.name}."
        raise TypeError(msg)
    return value


def _positive_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _positive_shape(raw: object, label: str) -> tuple[int, ...]:
    if not isinstance(raw, (list, tuple)) or any(_positive_int(d) is None for d in raw):
        msg = f"Expected positive integer shape for {label}, got {raw!r}."
        raise ValueError(msg)
    return tuple(raw)


def _feature_spec(ftype: str, shape: Sequence[int], name: str, dtype: str) -> ComponentSpec:
    from physicalai.inference.data.features import (  # ruff: ignore[import-outside-top-level]
        InferenceFeature,
        InferenceFeatureDtype,
        InferenceFeatureType,
    )
    from physicalai.inference.manifest import ComponentSpec  # ruff: ignore[import-outside-top-level]

    return ComponentSpec.from_class(
        InferenceFeature,
        ftype=InferenceFeatureType(ftype),
        shape=tuple(shape),
        name=name,
        dtype=InferenceFeatureDtype(dtype),
    )


def _map_feature(key: str, feature_type: object = None) -> tuple[str, str] | None:
    if key == "observation.state" or feature_type == "STATE":
        return "STATE", ("state" if key == "observation.state" else key)
    if key == "observation.environment_state":
        return "STATE", key
    if key == "observation.image":
        return "VISUAL", "images"
    if key.startswith("observation.images."):
        return "VISUAL", f"images.{key.removeprefix('observation.images.')}"
    return ("VISUAL", key) if feature_type == "VISUAL" else None


def _empty_camera_keys(raw_count: object) -> frozenset[str]:
    count = _positive_int(raw_count)
    return frozenset(f"observation.images.empty_camera_{i}" for i in range(count)) if count else frozenset()


def _step_name(step: Mapping[str, object]) -> str:
    reg, cls = step.get("registry_name"), step.get("class")
    return reg if isinstance(reg, str) else (cls.rsplit(".", 1)[-1] if isinstance(cls, str) else "")


def _step_action_shape(step: dict[str, object], current: tuple[int, ...]) -> tuple[int, ...] | None:
    name = _step_name(step)
    raw_cfg = step.get("config")
    cfg: dict[object, object] = raw_cfg if isinstance(raw_cfg, dict) else {}
    width: int | None = None
    if name in {
        "xvla_rotation_6d_to_axis_angle",
        "XVLARotation6DToAxisAngleProcessorStep",
        "cosmos3_libero_action_processor",
        "Cosmos3LiberoActionProcessorStep",
    }:
        width = 7
    elif name in {
        "evo1_action_processor",
        "Evo1ActionProcessorStep",
        "wall_oss_05_crop_action",
        "WallOSS05CropActionProcessorStep",
    }:
        width = _positive_int(cfg.get("action_dim"))
    elif name in {"g05_inverse_action_projection", "G05InverseActionProjectionStep"}:
        slots = cfg.get("action_slots")
        width = len(slots) if isinstance(slots, list) and slots else None
    elif name in {"lingbot_vla_v2_inverse_slot_mapping", "LingbotVLAV2InverseSlotMappingProcessorStep"}:
        spans = cfg.get("action_spans")
        if isinstance(spans, dict):
            ends = [
                int(end)
                for span_list in spans.values()
                if isinstance(span_list, list)
                for pair in span_list
                if isinstance(pair, (list, tuple)) and len(pair) == _ACTION_CHUNK_RANK and _positive_int(end := pair[1])
            ]
            width = max(ends) if ends else None
    elif name in {"groot_n1_7_action_decode_v1", "GrootN17ActionDecodeStep"}:
        width = _positive_int(cfg.get("env_action_dim"))
    elif name in {"groot_action_unpack_unnormalize_v2", "GrootActionUnpackUnnormalizeStep"}:
        dim = _positive_int(cfg.get("env_action_dim"))
        width = dim if dim is not None and current and dim <= current[-1] else None
    return (width,) if width is not None else None


def _postprocess_action_meta(native_dir: Path, raw_shape: tuple[int, ...]) -> tuple[tuple[int, ...], bool]:
    post_path = native_dir / "policy_postprocessor.json"
    if not post_path.is_file() or post_path.is_symlink():
        return raw_shape, True
    steps = _read_json_object(post_path).get("steps")
    if not isinstance(steps, list):
        return raw_shape, True
    shape, supports_3d = raw_shape, True
    for step in steps:
        if isinstance(step, dict):
            name = _step_name(step)
            if name in {"xvla_rotation_6d_to_axis_angle", "XVLARotation6DToAxisAngleProcessorStep"}:
                supports_3d = False
            if (updated := _step_action_shape(step, shape)) is not None:
                shape = updated
    return shape, supports_3d


def _native_has_language_input(native_dir: Path, cfg: Mapping[str, object]) -> bool:
    pre_path = native_dir / "policy_preprocessor.json"
    if pre_path.is_file() and not pre_path.is_symlink():
        steps = _read_json_object(pre_path).get("steps")
        if isinstance(steps, list):
            for step in steps:
                if not isinstance(step, dict):
                    continue
                if _step_name(step) in _LANGUAGE_PREPROCESSOR_STEPS:
                    return True
                step_cfg = step.get("config")
                if (
                    isinstance(step_cfg, dict)
                    and isinstance(task_key := step_cfg.get("task_key"), str)
                    and task_key.strip()
                ):
                    return True

    text_encoder_disabled = cfg.get("load_text_encoder") is False
    for key in _LANGUAGE_CONFIG_KEYS:
        if text_encoder_disabled and (key.startswith("text_encoder_") or key == "prompt_template"):
            continue
        value = cfg.get(key)
        if (isinstance(value, str) and value.strip()) or _positive_int(value) is not None:
            return True
    return False


def _native_chunk_length(cfg: Mapping[str, object], *, supports_3d: bool) -> int:
    n_act, chunk = _positive_int(cfg.get("n_action_steps")), _positive_int(cfg.get("chunk_size"))
    if _positive_int(cfg.get("n_obs_steps", 1)) != 1 or n_act is None or n_act <= 1 or chunk is None:
        return 1
    has_neg_delta = any(
        isinstance(idx, list) and any(isinstance(v, int) and not isinstance(v, bool) and v < 0 for v in idx)
        for k in ("observation_delta_indices", "image_observation_delta_indices", "state_observation_delta_indices")
        if (idx := cfg.get(k)) is not None
    )
    if (
        not supports_3d
        or cfg.get("temporal_ensemble_coeff") is not None
        or bool(cfg.get("use_visual_memory") or cfg.get("use_proprioceptive_memory"))
        or has_neg_delta
    ):
        return 1
    return min(n_act, chunk)


def _native_manifest_features(native_dir: Path) -> tuple[list[ComponentSpec], list[ComponentSpec]]:
    cfg = _read_json_object(native_dir / "config.json")
    raw_in, raw_out = cfg.get("input_features") or {}, cfg.get("output_features") or {}
    if not isinstance(raw_in, dict) or not isinstance(raw_out, dict):
        msg = "LeRobot config.json 'input_features' and 'output_features' must be JSON objects."
        raise TypeError(msg)
    empty = _empty_camera_keys(cfg.get("empty_cameras"))
    inputs: list[ComponentSpec] = []
    has_language = False
    for key, spec in raw_in.items():
        name = str(key)
        if name in empty or not isinstance(spec, dict):
            continue
        if spec.get("type") == "LANGUAGE":
            if not has_language:
                inputs.append(_feature_spec("LANGUAGE", (), "task", "string"))
                has_language = True
            continue
        if (mapped := _map_feature(name, spec.get("type"))) is not None:
            inputs.append(_feature_spec(mapped[0], _positive_shape(spec.get("shape"), name), mapped[1], "float32"))
    if not has_language and _native_has_language_input(native_dir, cfg):
        inputs.append(_feature_spec("LANGUAGE", (), "task", "string"))
    act = raw_out.get("action") or next(
        (s for s in raw_out.values() if isinstance(s, dict) and s.get("type") == "ACTION"),
        None,
    )
    if not isinstance(act, dict):
        return inputs, []
    action_shape, supports_3d = _postprocess_action_meta(native_dir, _positive_shape(act.get("shape"), "action"))
    eff_chunk = _native_chunk_length(cfg, supports_3d=supports_3d)
    return inputs, [_feature_spec("ACTION", (eff_chunk, *action_shape), "action", "float32")]


def _bundle_policy_input_features(bundle_dir: Path) -> dict[str, dict[str, object]]:
    policy_cfg = bundle_dir / "policy_config.json"
    if not policy_cfg.is_file() or policy_cfg.is_symlink():
        return {}
    raw_in = _read_json_object(policy_cfg).get("input_features")
    if not isinstance(raw_in, dict):
        return {}
    return {str(k): v for k, v in raw_in.items() if isinstance(v, dict)}


def _bundle_observation_order(
    manifest: Mapping[str, object],
    names: Sequence[str],
    policy_inputs: Mapping[str, object],
) -> list[str]:
    ordered: list[str] = []
    valid = set(names) - {"action", "noise"}
    candidates: list[object] = list(policy_inputs)
    first_runs = manifest.get("first_runs")
    for chunk in [*(first_runs if isinstance(first_runs, list) else ()), manifest.get("runs")]:
        for run in chunk if isinstance(chunk, list) else ():
            run_in = run.get("inputs") if isinstance(run, dict) else None
            candidates.extend(
                k
                for k in (run_in if isinstance(run_in, list) else ())
                if isinstance(k, str) and k.startswith("observation.")
            )
    candidates.extend(names)
    for key in candidates:
        if isinstance(key, str) and key in valid and key not in ordered:
            ordered.append(key)
    return ordered


def _openvino_action_chunk_length(bundle_dir: Path, manifest: Mapping[str, object]) -> int | None:
    if manifest.get("runtime") != "openvino":
        return None
    programs, runs = manifest.get("programs"), manifest.get("runs")
    if not isinstance(programs, dict) or not isinstance(runs, list):
        return None
    import openvino as ov  # ruff: ignore[import-outside-top-level]
    from physicalai.inference.utils import contained_path  # ruff: ignore[import-outside-top-level]

    for run in reversed(runs):
        outputs = run.get("outputs") if isinstance(run, dict) else None
        prog = programs.get(run.get("program")) if isinstance(run, dict) else None
        if (
            isinstance(outputs, list)
            and "action" in outputs
            and isinstance(prog, dict)
            and isinstance(prog.get("file"), str)
        ):
            path = contained_path(bundle_dir, prog["file"], kind="file", allow_symlinks=False)
            pshape = ov.Core().read_model(path).output(outputs.index("action")).get_partial_shape()
            if pshape.rank.is_static and pshape.rank.get_length() == _ACTION_CHUNK_RANK and pshape[0].is_static:
                return _positive_int(int(pshape[0].get_length()))
    return None


def _bundle_chunk_length(
    bundle_dir: Path,
    manifest: Mapping[str, object],
    test_action_rows: int,
    *,
    n_action_steps: int | None,
) -> int:
    if manifest.get("history"):
        return 1
    if not manifest.get("first_runs"):
        chunk_len = test_action_rows
    elif (ov_chunk := _openvino_action_chunk_length(bundle_dir, manifest)) is not None:
        chunk_len = ov_chunk
    else:
        policy_cfg = bundle_dir / "policy_config.json"
        chunk_len = 1
        if policy_cfg.is_file() and not policy_cfg.is_symlink():
            cfg = _read_json_object(policy_cfg)
            n_act, chunk = _positive_int(cfg.get("n_action_steps")), _positive_int(cfg.get("chunk_size"))
            if n_act is not None:
                chunk_len = min(n_act, chunk) if chunk is not None else n_act
    return min(chunk_len, n_action_steps) if n_action_steps else chunk_len


def _bundle_input_features(
    bundle_dir: Path,
    manifest: Mapping[str, object],
    names: Sequence[str],
    tensors: Mapping[str, tuple[tuple[int, ...], str]],
    *,
    has_ticks: bool,
) -> list[ComponentSpec]:
    policy_inputs = _bundle_policy_input_features(bundle_dir)
    inputs: list[ComponentSpec] = []
    for name in _bundle_observation_order(manifest, names, policy_inputs):
        raw_shape, dtype_code = tensors[name]
        dtype_name = _SAFETENSORS_DTYPES.get(dtype_code)
        if (has_ticks and not raw_shape) or dtype_name is None:
            msg = f"Invalid bundle observation {name!r}: shape={raw_shape!r}, dtype={dtype_code!r}."
            raise ValueError(msg)
        mapped = _map_feature(name, policy_inputs.get(name, {}).get("type")) or ("COMMON", name)
        inputs.append(
            _feature_spec(
                mapped[0],
                _positive_shape(raw_shape[1:] if has_ticks else raw_shape, name),
                mapped[1],
                dtype_name,
            ),
        )
    if manifest.get("task_tokens") is not None:
        inputs.append(_feature_spec("LANGUAGE", (), "task", "string"))
    return inputs


def _bundle_manifest_features(
    bundle_dir: Path,
    *,
    n_action_steps: int | None,
) -> tuple[list[ComponentSpec], list[ComponentSpec]]:
    from physicalai.inference.utils import contained_path  # ruff: ignore[import-outside-top-level]
    from safetensors import safe_open  # ruff: ignore[import-outside-top-level]

    manifest = _read_json_object(bundle_dir / "export.json")
    test_case = manifest.get("test_case", "test.safetensors")
    if not isinstance(test_case, str) or not test_case:
        msg = "LeRobot bundle export.json has an invalid 'test_case' path."
        raise ValueError(msg)
    with safe_open(contained_path(bundle_dir, test_case, kind="file", allow_symlinks=False), framework="numpy") as f:
        names = f.keys()
        tensors = {k: (tuple(s.get_shape()), s.get_dtype()) for k in names for s in (f.get_slice(k),)}
    action_entry = tensors.get("action")
    if action_entry is None or len(action_entry[0]) != _ACTION_CHUNK_RANK or any(d <= 0 for d in action_entry[0]):
        msg = f"LeRobot bundle {test_case} must contain a 2-D positive 'action' tensor."
        raise ValueError(msg)
    test_rows, action_dim = action_entry[0]
    has_ticks = bool(manifest.get("history") or manifest.get("carry") or manifest.get("first_runs"))
    inputs = _bundle_input_features(bundle_dir, manifest, names, tensors, has_ticks=has_ticks)
    eff_chunk = _bundle_chunk_length(bundle_dir, manifest, test_rows, n_action_steps=n_action_steps)
    return inputs, [_feature_spec("ACTION", (eff_chunk, action_dim), "action", "float32")]


def _write_native_manifest(package_root: Path, policy_name: str, artifact_name: str) -> None:
    """Write Runtime's manifest schema for a native ``.lerobot`` checkpoint package."""
    from physicalai.inference.manifest import (  # ruff: ignore[import-outside-top-level]
        Manifest,
        MetadataSpec,
        ModelSpec,
        PolicySource,
        PolicySpec,
    )

    input_features, output_features = _native_manifest_features(package_root / artifact_name / "pretrained_model")
    manifest = Manifest(
        policy=PolicySpec(name=policy_name, source=PolicySource()),
        model=ModelSpec(
            artifacts={"lerobot": artifact_name},
            input_features=input_features,
            output_features=output_features,
        ),
        metadata=MetadataSpec(created_by="physicalai-lerobot-policy-plugin"),
    )
    manifest.save(package_root / "manifest.json")


def _write_bundle_manifest(
    package_root: Path,
    policy_name: str,
    artifact_name: str,
    *,
    n_action_steps: int | None,
    extra: dict[str, object],
) -> None:
    """Write Runtime's manifest schema for an exported ``.lerobot-bundle`` package."""
    from physicalai.inference.manifest import (  # ruff: ignore[import-outside-top-level]
        ComponentSpec,
        Manifest,
        MetadataSpec,
        ModelSpec,
        PolicySource,
        PolicySpec,
    )

    input_features, output_features = _bundle_manifest_features(
        package_root / artifact_name,
        n_action_steps=n_action_steps,
    )
    postprocessors = (
        [ComponentSpec(class_path=_ACTION_CHUNK_TRIMMER, init_args={"n_action_steps": n_action_steps})]
        if n_action_steps is not None
        else []
    )
    manifest = Manifest(
        policy=PolicySpec(name=policy_name, source=PolicySource()),
        model=ModelSpec(
            artifacts={"lerobot_bundle": artifact_name},
            input_features=input_features,
            output_features=output_features,
            postprocessors=postprocessors,
        ),
        metadata=MetadataSpec(created_by="physicalai-lerobot-policy-plugin"),
        lerobot_bundle=extra,
    )
    manifest.save(package_root / "manifest.json")
