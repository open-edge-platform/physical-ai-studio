# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""StarVLA worker guards, reviewed remote-code loader, and transformers compatibility shims."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch


def _load_models() -> Any:  # ruff: ignore[any-type]  # Dynamic parent module load without sys.path mutation.
    path = Path(__file__).resolve().parents[1] / "models.py"
    spec = importlib.util.spec_from_file_location("_starvla_models", path)
    if spec is None or spec.loader is None:
        msg = f"Cannot load StarVLA domain tables from {path}."
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_models = _load_models()

BACKBONES: dict[str, str] = _models.BACKBONES
BACKBONE_VARIABLE: str = _models.BACKBONE_VARIABLE
DEFAULT_BACKBONE: str = _models.DEFAULT_BACKBONE
FAST_TOKENIZER_FILES: tuple[str, ...] = _models.FAST_TOKENIZER_FILES
OPENVINO_EXPORT_POLICIES: tuple[str, ...] = _models.OPENVINO_EXPORT_POLICIES
PACKAGE_CHECKPOINT: str = _models.PACKAGE_CHECKPOINT
UNSUPPORTED_BACKBONES: dict[str, str] = _models.UNSUPPORTED_BACKBONES
WORLD_MODELS: dict[str, tuple[str, str]] = _models.WORLD_MODELS
WORLD_MODEL_FRAMEWORKS: dict[str, str] = _models.WORLD_MODEL_FRAMEWORKS
dispatched_backbone = _models.dispatched_backbone
dispatched_world_model = _models.dispatched_world_model
trained_with_state = _models.trained_with_state
unsupported_backbone = _models.unsupported_backbone
world_model_problem = _models.world_model_problem


def finite_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Filter native log values to the engine's finite scalar metric contract.

    Returns:
        Finite scalar metrics only.
    """
    return {
        key: float(value) for key, value in metrics.items() if isinstance(value, (int, float)) and math.isfinite(value)
    }


# Hugging Face "remote code" the plugin has reviewed and ships in remote_code/, by module file: the
# vendored package and the SHA-256 of the upstream file at its pinned revision (remote_code/README.md).
REVIEWED_REMOTE_CODE = {
    "processing_action_tokenizer": ("fast", "6f021ca1f4c1b194ab6fa399d80baf3d642eadb17efb8f73301e4ac401522c20"),
}
# Settings of a FAST processor_config.json that UniversalActionProcessor takes.
FAST_PROCESSOR_SETTINGS = ("scale", "vocab_size", "min_token", "action_dim", "time_horizon")
# Transformers Auto* submodules that bind ``get_class_from_dynamic_module`` at import time.
_AUTO_DYNAMIC_MODULES = (
    "configuration_auto",
    "auto_factory",
    "tokenization_auto",
    "processing_auto",
    "image_processing_auto",
    "feature_extraction_auto",
    "video_processing_auto",
)
_DYNAMIC_LOADER_TARGETS: set[object] = set()


def _refuse_remote_code(class_reference: str, *_args: object, **_kwargs: object) -> type:
    msg = f"Model repository Python code ({class_reference}) is disabled in isolated workers."
    raise RuntimeError(msg)


def guard_remote_code(*, allow: Callable[..., type] | None = None) -> None:
    """Block Transformers ``trust_remote_code`` execution except through *allow* (fail-closed).

    Replaces ``get_class_from_dynamic_module`` in ``transformers.dynamic_module_utils`` and every
    loaded ``transformers.*`` module (including ``transformers.models.auto.*``) so neither upstream
    ``trust_remote_code=True`` defaults nor local model folders can execute unreviewed Python files.

    Raises:
        ModuleNotFoundError: If ``transformers`` or a required submodule dependency is missing.
    """
    resolver: Callable[..., type] = _refuse_remote_code if allow is None else allow
    dynamic = importlib.import_module("transformers.dynamic_module_utils")  # nosemgrep  # Fixed module name.
    original = dynamic.get_class_from_dynamic_module
    for name in _AUTO_DYNAMIC_MODULES:
        try:
            importlib.import_module(f"transformers.models.auto.{name}")  # nosemgrep  # Fixed Transformers module names.
        except ModuleNotFoundError as exc:
            if exc.name != f"transformers.models.auto.{name}":
                raise
    _DYNAMIC_LOADER_TARGETS.add(original)
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if (
            isinstance(namespace, dict)
            and str(namespace.get("__name__", "")).startswith("transformers")
            and namespace.get("get_class_from_dynamic_module") in _DYNAMIC_LOADER_TARGETS
        ):
            namespace["get_class_from_dynamic_module"] = resolver
    _DYNAMIC_LOADER_TARGETS.add(resolver)


def use_fast_tokenizer(folder: Path) -> None:
    """Build QwenFast's FAST action tokenizer from ``folder`` with ``load_fast_processor``.

    StarVLA builds it from ``playground/Pretrained_models/fast``, relative to the working directory,
    with no config key, through ``AutoProcessor``, which no longer loads it on transformers 5; the
    plugin replaces that constructor.

    Raises:
        ValueError: If the folder lacks the FAST tokenizer files.
    """
    missing = [name for name in FAST_TOKENIZER_FILES if not (folder / name).is_file()]
    if not folder.is_absolute() or missing:
        msg = f"QwenFast needs an absolute FAST tokenizer folder (physical-intelligence/fast); missing {missing}."
        raise ValueError(msg)
    fast = importlib.import_module(
        "starVLA.model.modules.action_model.fast_ActionHeader",
    )  # nosemgrep  # Fixed module name.
    tokenizer_class = fast.Fast_Action_Tokenizer

    def build(self: Any, fast_tokenizer_name: str = str(folder)) -> None:  # ruff: ignore[any-type]  # StarVLA module.
        super(tokenizer_class, self).__init__()
        self.fast_tokenizer = load_fast_processor(Path(fast_tokenizer_name))

    tokenizer_class.__init__ = build


def load_fast_processor(folder: Path) -> Any:  # ruff: ignore[any-type]  # The reviewed UniversalActionProcessor.
    """Build FAST's ``UniversalActionProcessor`` from ``folder``, as transformers 4.57's ``AutoProcessor`` did.

    The class comes from the plugin's reviewed copy, the BPE tokenizer from the folder itself and the
    settings from its ``processor_config.json``. transformers 5 instead looks for the tokenizer in a
    ``bpe_tokenizer`` subfolder, which FAST's folder does not have: 5.10 fails, and later releases
    fall back to the folder with a deprecation warning.

    Returns:
        The FAST action processor.
    """
    from transformers import AutoTokenizer

    processor_class = load_reviewed_class("processing_action_tokenizer.UniversalActionProcessor", folder)
    config = json.loads((folder / "processor_config.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(str(folder))  # nosec B615  # A local folder.
    settings = {key: config[key] for key in FAST_PROCESSOR_SETTINGS if key in config}
    return processor_class(tokenizer, **settings)


def load_reviewed_class(
    class_reference: str,
    pretrained_model_name_or_path: object = None,
    *_args: object,
    **_kwargs: object,
) -> type:
    """Answer a Transformers request for a model's own Python class from the plugin's reviewed copy.

    Returns:
        The requested class from the vendored module.

    Raises:
        RuntimeError: If the code is not among the reviewed files, or the model folder's own copy
            differs from the reviewed revision.
    """
    module_name, _, class_name = class_reference.rpartition(".")
    module_name = module_name.rpartition("--")[2]
    if module_name not in REVIEWED_REMOTE_CODE:
        msg = (
            f"Model repository Python code ({module_name}.py) has not been reviewed for the Physical AI StarVLA plugin."
        )
        raise RuntimeError(msg)
    package, digest = REVIEWED_REMOTE_CODE[module_name]
    if pretrained_model_name_or_path:
        local = Path(str(pretrained_model_name_or_path)) / f"{module_name}.py"
        if local.is_file() and hashlib.sha256(local.read_bytes()).hexdigest() != digest:
            msg = (
                f"{local} differs from the reviewed {module_name}.py; use the pinned revision (remote_code/README.md)."
            )
            raise RuntimeError(msg)
    module = importlib.import_module(f"remote_code.{package}.{module_name}")  # nosemgrep  # Names from the table above.
    return getattr(module, class_name)


def restrict_remote_code() -> None:
    """Serve a model's own Python code only from the plugin's reviewed copies; refuse everything else."""
    guard_remote_code(allow=load_reviewed_class)


def restore_qwen3_vl_hidden_states() -> None:
    """Give Qwen3-VL the hidden states StarVLA's Qwen3-VL frameworks were built and trained on.

    StarVLA conditions its action heads on ``hidden_states`` (QwenGR00T and QwenOFT on the last
    entry, QwenPI on the last layers). Its Qwen3-VL code, recipes and published checkpoints use
    transformers 4.57, where the last entry is the last decoder layer's output before the final
    RMSNorm, and the DeepStack visual features are added in place, so the recorded states of the
    first layers include them. transformers 5 puts the normalized output in the last entry and adds
    the features to a copy. Restores 4.57's behaviour on the Qwen3-VL text model; without it,
    StarVLA's published QwenOFT LIBERO checkpoint succeeds in 24 of 100 LIBERO-goal episodes instead
    of 98. Qwen3.5 keeps transformers 5's behaviour, which StarVLA's Qwen3.5 code was written for.

    Raises:
        RuntimeError: If the text model's forward is no longer the decorated method this expects.
    """
    from transformers.models.qwen3_vl import modeling_qwen3_vl
    from transformers.utils.generic import merge_with_config_defaults
    from transformers.utils.output_capturing import capture_outputs

    text_model = modeling_qwen3_vl.Qwen3VLTextModel
    if getattr(text_model, "_starvla_hidden_states", False):
        return
    forward = inspect.unwrap(text_model.forward)
    if forward is text_model.forward or forward.__name__ != "forward":
        msg = "Qwen3VLTextModel.forward no longer records hidden states as expected; review this transformers version."
        raise RuntimeError(msg)
    patches = {
        "forward": merge_with_config_defaults(capture_outputs(forward, tie_last_hidden_states=False)),
        "_deepstack_process": _deepstack_in_place,
        "_starvla_hidden_states": True,
    }
    for name, value in patches.items():
        setattr(text_model, name, value)


def _deepstack_in_place(
    _self: object,
    hidden_states: torch.Tensor,
    visual_pos_masks: torch.Tensor,
    visual_embeds: torch.Tensor,
) -> torch.Tensor:
    """Add DeepStack visual features in place, as transformers 4.57's Qwen3-VL does.

    Returns:
        The layer's hidden states, with the features added at the visual positions.
    """
    visual_pos_masks = visual_pos_masks.to(hidden_states.device)
    visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
    hidden_states[visual_pos_masks, :] = hidden_states[visual_pos_masks, :].clone() + visual_embeds
    return hidden_states
