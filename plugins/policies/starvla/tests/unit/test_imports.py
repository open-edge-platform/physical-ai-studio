# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Prove Runtime-facing plugin imports never require Studio, model frameworks, or isolate for OpenVINO."""

import ast
import json
import subprocess  # ruff: ignore[suspicious-subprocess-import]  # Fixed interpreter and test script.
import sys
from pathlib import Path

import pytest
from physicalai.inference.manifest import ComponentSpec, Manifest, MetadataSpec, ModelSpec, PolicySource, PolicySpec

from physicalai_starvla_policy_plugin import envs
from physicalai_starvla_policy_plugin.runtime import openvino_pipeline as pipeline
from physicalai_starvla_policy_plugin.runtime.descriptor import OPENVINO_ARTIFACT, OPENVINO_BACKEND, IoSpec


def test_no_host_module_imports_worker() -> None:
    """Host modules must never import from ``worker``; shared code lives at the package top level."""
    package_root = Path(str(envs.PACKAGE))
    offenders: list[str] = []
    for path in sorted(package_root.rglob("*.py")):
        rel_parts = path.relative_to(package_root).parts
        if "worker" in rel_parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                offenders.extend(
                    f"{path.relative_to(package_root)}:{node.lineno}: import {alias.name}"
                    for alias in node.names
                    if "worker" in alias.name.split(".")
                )
            elif isinstance(node, ast.ImportFrom):
                module_parts = (node.module or "").split(".")
                imported_names = [alias.name for alias in node.names]
                if "worker" in module_parts or "worker" in imported_names:
                    offenders.append(
                        f"{path.relative_to(package_root)}:{node.lineno}: from {node.module} import {imported_names}",
                    )
    assert offenders == []


def test_runtime_imports_do_not_load_training_dependencies() -> None:
    code = """
import importlib.abc
import sys
class BlockTraining(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "transformers", "starVLA"} or fullname.startswith("physicalai.engine"):
            raise AssertionError("Runtime imported training dependency: " + fullname)
sys.meta_path.insert(0, BlockTraining())
from physicalai.inference import InferenceModel
from physicalai_starvla_policy_plugin import envs, runtime
from physicalai_starvla_policy_plugin.runtime import descriptor, native, openvino
assert envs.QWENGR00T.provenance()["revision"]
assert native.StarVLARuntimeAdapter().output_names == ["action"]
assert openvino.StarVLAOpenVINOAdapter().default_device() == "CPU"
assert descriptor.IoSpec(cameras={"video.main": "front"}, state={}, action={"action.arm": (0, 2)}).action_dim == 2
assert runtime.StarVLAResetCallback is not None
"""
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]  # No untrusted arguments.
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        shell=False,
    )
    assert result.returncode == 0, result.stderr


def test_openvino_runtime_imports_do_not_load_isolate_engine_envs_or_native() -> None:
    code = """
import importlib.abc
import sys
class BlockDisallowed(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "torch" or fullname.startswith((
            "physicalai.isolate",
            "physicalai.engine",
            "physicalai_starvla_policy_plugin.envs",
            "physicalai_starvla_policy_plugin.runtime.native",
        )):
            raise AssertionError("OpenVINO runtime imported disallowed dependency: " + fullname)
sys.meta_path.insert(0, BlockDisallowed())
from physicalai_starvla_policy_plugin import runtime
from physicalai_starvla_policy_plugin.runtime import descriptor, openvino, openvino_pipeline
assert openvino.StarVLAOpenVINOAdapter().default_device() == "CPU"
assert descriptor.OPENVINO_BACKEND == "starvla_openvino"
assert descriptor.IoSpec(cameras={"video.main": "front"}, state={}, action={"action.arm": (0, 2)}).action_dim == 2
assert openvino_pipeline.DESCRIPTOR == "package.json"
assert runtime.StarVLAResetCallback is not None
"""
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]  # No untrusted arguments.
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        shell=False,
    )
    assert result.returncode == 0, result.stderr


def test_runtime_submodule_import_before_inference_does_not_cycle() -> None:
    """Importing a ``runtime`` submodule before ``physicalai.inference`` must not trigger a circular import."""
    code = """
import sys
assert "physicalai.inference" not in sys.modules
import physicalai_starvla_policy_plugin.runtime.descriptor
from physicalai.inference.adapters import adapter_registry
names = adapter_registry.names()
assert "starvla" in names, names
assert "starvla_openvino" in names, names
from physicalai_starvla_policy_plugin import runtime
from physicalai_starvla_policy_plugin.runtime import StarVLAResetCallback
assert StarVLAResetCallback is runtime.StarVLAResetCallback
assert StarVLAResetCallback.__name__ == "StarVLAResetCallback"
assert "physicalai.isolate" not in sys.modules
assert "physicalai.engine" not in sys.modules
assert "torch" not in sys.modules
assert "physicalai_starvla_policy_plugin.runtime.native" not in sys.modules
assert "physicalai_starvla_policy_plugin.envs" not in sys.modules
"""
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]  # No untrusted arguments.
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        shell=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "legacy_callback",
    [False, True],
    ids=["clean-manifest", "legacy-reset-callback"],
)
def test_loading_openvino_package_via_inference_model_never_imports_isolate_engine_torch_or_native(
    tmp_path: Path,
    *,
    legacy_callback: bool,
) -> None:
    """Loading a Tier-3 ``.starvla_ov`` package via ``InferenceModel`` loads zero isolate/engine/torch/native."""
    pkg = tmp_path / "ov_pkg"
    artifact = pkg / OPENVINO_ARTIFACT
    artifact.mkdir(parents=True)
    io = IoSpec(cameras={"video.main": "front"}, state={}, action={"action.arm": (0, 2)})
    descriptor = {
        "format_version": pipeline.FORMAT_VERSION,
        "backend": pipeline.BACKEND,
        "policy": "QwenGR00T",
        "weights": "fp16",
        "unnorm_key": "franka",
        "io": io.to_dict(),
        "image": {
            "cameras": 1,
            "size": [256, 256],
            "resized": [256, 256],
            "patch_size": 16,
            "merge_size": 2,
            "temporal_patch_size": 2,
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
            "grid_thw": [[1, 16, 16]],
            "deepstack_layers": 0,
        },
        "prompt": {"prefix": "<|im_start|>", "suffix": "<|im_end|>", "image_token_id": 151655},
        "tokens": {},
        "embedding": {"dtype": "float32"},
        "state": {"keys": [], "stats": {}},
        "action": {"horizon": 4, "dim": 2, "keys": [["action.arm", 2]], "stats": {}},
        "normalization": {"keys": {}},
        "head_inputs": ["vl_embs", "attention_mask", "noise"],
        "validation": {"weights": "fp16", "normalized_action": {"max_abs": 0.0, "cosine": 1.0}},
    }
    (artifact / pipeline.DESCRIPTOR).write_text(json.dumps(descriptor), encoding="utf-8")
    for name in pipeline.MODELS:
        (artifact / f"{name}.xml").write_text("<net/>", encoding="utf-8")
        (artifact / f"{name}.bin").write_bytes(b"")
    (artifact / pipeline.EMBEDDINGS).write_bytes(b"")
    (artifact / pipeline.TOKENIZER).write_text("{}", encoding="utf-8")
    callbacks = (
        [ComponentSpec(class_path="physicalai_starvla_policy_plugin.runtime.StarVLAResetCallback")]
        if legacy_callback
        else []
    )
    Manifest(
        policy=PolicySpec(name="QwenGR00T", source=PolicySource()),
        model=ModelSpec(artifacts={OPENVINO_BACKEND: OPENVINO_ARTIFACT}, callbacks=callbacks),
        metadata=MetadataSpec(created_by="physicalai-starvla-policy-plugin"),
    ).save(pkg / "manifest.json")

    code = f"""
import importlib.abc
import sys
from pathlib import Path

class BlockDisallowed(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] == "torch" or fullname.startswith((
            "physicalai.isolate",
            "physicalai.engine",
            "physicalai_starvla_policy_plugin.envs",
            "physicalai_starvla_policy_plugin.runtime.native",
        )):
            raise AssertionError("OpenVINO InferenceModel load imported disallowed dependency: " + fullname)

sys.meta_path.insert(0, BlockDisallowed())
from physicalai.inference import InferenceModel
from physicalai_starvla_policy_plugin.runtime import openvino_pipeline

class FakePipeline:
    def __init__(self, artifact, device, config):
        self.artifact = artifact
        self.device = device
        self.config = config

openvino_pipeline.StarVLAPipeline = FakePipeline
model = InferenceModel(Path({str(pkg)!r}), device="CPU")
assert type(model.adapter).__name__ == "StarVLAOpenVINOAdapter"
assert "physicalai.isolate" not in sys.modules
assert "physicalai.engine" not in sys.modules
assert "torch" not in sys.modules
assert "physicalai_starvla_policy_plugin.runtime.native" not in sys.modules
assert "physicalai_starvla_policy_plugin.envs" not in sys.modules
"""
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]  # No untrusted arguments.
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        shell=False,
    )
    assert result.returncode == 0, result.stderr
