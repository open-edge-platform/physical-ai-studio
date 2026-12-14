# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Runtime package writing, reading, and pin checks."""

from __future__ import annotations

import dataclasses
import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from physicalai.inference.component_factory import instantiate_component
from physicalai.inference.manifest import Manifest
from physicalai.inference.postprocessors import BinaryGripperPostprocessor
from physicalai.inference.postprocessors.base import Postprocessor

from physicalai_gr00t_policy_plugin import envs
from physicalai_gr00t_policy_plugin.engine import packaging
from physicalai_gr00t_policy_plugin.runtime import descriptor as descriptor_mod
from physicalai_gr00t_policy_plugin.runtime.descriptor import LIBERO_GRIPPER, BinaryGripper, IoSpec

NATIVE = envs.provenance(envs.NATIVE)
OPENVINO = envs.provenance(envs.OPENVINO)

if TYPE_CHECKING:
    from pathlib import Path

LIBERO_MODALITY = {
    "state": {
        "x": {"start": 0, "end": 1},
        "y": {"start": 1, "end": 2},
        "z": {"start": 2, "end": 3},
        "roll": {"start": 3, "end": 4},
        "pitch": {"start": 4, "end": 5},
        "yaw": {"start": 5, "end": 6},
        "gripper": {"start": 6, "end": 8},
    },
    "action": {
        "x": {"start": 0, "end": 1},
        "y": {"start": 1, "end": 2},
        "z": {"start": 2, "end": 3},
        "roll": {"start": 3, "end": 4},
        "pitch": {"start": 4, "end": 5},
        "yaw": {"start": 5, "end": 6},
        "gripper": {"start": 6, "end": 7},
    },
    "video": {
        "image": {"original_key": "observation.images.image"},
        "wrist_image": {"original_key": "observation.images.wrist_image"},
    },
    "annotation": {"human.action.task_description": {"original_key": "task_index"}},
}


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "modality.json").write_text(json.dumps(LIBERO_MODALITY), encoding="utf-8")
    return root


@pytest.fixture
def checkpoint(tmp_path: Path, dataset: Path) -> Path:
    root = tmp_path / "run"
    (root / "processor").mkdir(parents=True)
    (root / "checkpoint-3").mkdir()
    (root / "experiment_cfg").mkdir()
    (root / "config.json").write_text('{"model_type": "Gr00tN1d7"}', encoding="utf-8")
    (root / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    (root / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    (root / "training_args.bin").write_bytes(b"\x80\x04pickle")
    (root / "checkpoint-3" / "model-00001-of-00001.safetensors").write_bytes(b"duplicate")
    (root / "experiment_cfg" / "config.yaml").write_text("a: 1\n", encoding="utf-8")
    for name in ("processor_config.json", "statistics.json", "embodiment_id.json"):
        (root / "processor" / name).write_text("{}", encoding="utf-8")
    run_info = {
        "embodiment_tag": "libero_sim",
        "dataset_path": str(dataset),
        "backbone_source": "nvidia/Cosmos-Reason2-2B",
        "backbone_override": False,
    }
    (root / descriptor_mod.RUN_INFO_NAME).write_text(json.dumps(run_info), encoding="utf-8")
    return root


def test_io_spec_derives_cameras_and_slices_from_modality(dataset: Path) -> None:
    spec = IoSpec.from_modality_json(dataset / "meta" / "modality.json")
    assert spec.cameras == {"image": "image", "wrist_image": "wrist_image"}
    assert spec.state["gripper"] == (6, 8)
    assert spec.action["gripper"] == (6, 7)
    assert (spec.state_dim, spec.action_dim) == (8, 7)
    assert IoSpec.from_dict(json.loads(json.dumps(spec.to_dict()))) == spec


def test_io_spec_rejects_invalid_slices() -> None:
    with pytest.raises(ValueError, match="Invalid slice"):
        IoSpec.from_dict({"cameras": {}, "state": {"x": [2, 1]}, "action": {}})


def test_native_package_copies_only_allowlisted_model_files(checkpoint: Path, dataset: Path, tmp_path: Path) -> None:
    spec = IoSpec.from_modality_json(dataset / "meta" / "modality.json")
    output = packaging.write_native_package(
        checkpoint,
        tmp_path / "native",
        io=spec,
        run_info=packaging.read_run(checkpoint),
        environment=NATIVE,
    )
    artifact = output / descriptor_mod.ARTIFACT_NAME
    copied = sorted(path.relative_to(artifact / "model").as_posix() for path in (artifact / "model").rglob("*.*"))
    assert "training_args.bin" not in copied
    assert not any(name.startswith("checkpoint-") for name in copied)
    assert {"config.json", "model-00001-of-00001.safetensors", "processor/statistics.json"} <= set(copied)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model"]["artifacts"] == {"gr00t": descriptor_mod.ARTIFACT_NAME}
    assert "callbacks" not in manifest["model"]
    assert not manifest["model"].get("postprocessors")  # Runtime runs the whole chunk and passes the gripper through.
    descriptor = descriptor_mod.load_descriptor(artifact)
    assert descriptor["format"] == descriptor_mod.FORMAT_NATIVE
    assert descriptor["embodiment_tag"] == "libero_sim"
    assert descriptor["environment"] == NATIVE
    assert descriptor["environment"]["key"] == envs.NATIVE.key()
    assert envs.match_package_environment(descriptor["environment"]) == envs.NATIVE.for_accelerator()
    assert descriptor["environment"]["source"]["patches"] == []


def test_packages_declare_runtime_postprocessors_for_the_gripper_and_chunk(
    checkpoint: Path,
    dataset: Path,
    tmp_path: Path,
) -> None:
    output = packaging.write_native_package(
        checkpoint,
        tmp_path / "native",
        io=IoSpec.from_modality_json(dataset / "meta" / "modality.json"),
        run_info=packaging.read_run(checkpoint),
        environment=NATIVE,
        n_action_steps=8,
        gripper=LIBERO_GRIPPER,
    )

    raw_manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert [spec["type"] for spec in raw_manifest["model"]["postprocessors"]] == [
        "binary_gripper",
        "action_chunk_trimmer",
    ]
    assert all("class_path" not in spec for spec in raw_manifest["model"]["postprocessors"])

    manifest = Manifest.load(output / "manifest.json")
    postprocessors = [instantiate_component(Postprocessor, spec) for spec in manifest.model.postprocessors]
    assert [type(stage).__name__ for stage in postprocessors] == ["BinaryGripperPostprocessor", "ActionChunkTrimmer"]
    assert isinstance(postprocessors[0], BinaryGripperPostprocessor)
    chunk = np.tile(np.arange(7, dtype=np.float32), (1, 16, 1))
    chunk[0, :3, 6] = [0.9, 0.1, 0.5]  # Open, closed, and undecided predictions (RLDS: 1 = open).
    outputs = {"action": chunk.copy()}
    for stage in postprocessors:
        outputs = stage(outputs)
    actions = outputs["action"]
    assert actions.shape == (1, 8, 7)
    np.testing.assert_array_equal(actions[0, :3, 6], [-1.0, 1.0, 0.0])  # LIBERO: -1 = open, +1 = close.
    np.testing.assert_array_equal(actions[0, :, :6], chunk[0, :8, :6])
    np.testing.assert_array_equal(
        chunk[0, :3, 6],
        np.array([0.9, 0.1, 0.5], dtype=np.float32),
    )  # The prediction is not modified.


@pytest.mark.parametrize(
    ("options", "action", "message"),
    [
        ({"n_action_steps": 0}, {}, "must be positive"),
        ({"gripper": BinaryGripper(0.5, -1.0, 1.0, key="hand")}, {}, "'hand' is not a single action column"),
        # One command per finger: binarizing only the first column would split the fingers apart.
        ({"gripper": LIBERO_GRIPPER}, {"gripper": (6, 8)}, "'gripper' is not a single action column"),
    ],
    ids=["no-steps", "unknown-key", "two-columns"],
)
def test_invalid_runtime_options_are_rejected_before_packaging(
    checkpoint: Path,
    dataset: Path,
    tmp_path: Path,
    options: dict[str, Any],
    action: dict[str, tuple[int, int]],
    message: str,
) -> None:
    io = IoSpec.from_modality_json(dataset / "meta" / "modality.json")
    io = dataclasses.replace(io, action={**io.action, **action})
    with pytest.raises(ValueError, match=message):
        packaging.write_native_package(
            checkpoint,
            tmp_path / "native",
            io=io,
            run_info={},
            environment=NATIVE,
            **options,
        )
    with pytest.raises(ValueError, match=message):
        packaging.write_openvino_package(
            lambda _path: pytest.fail("The minutes-long export must not start."),
            tmp_path / "openvino",
            checkpoint=checkpoint,
            io=io,
            run_info={},
            environment=OPENVINO,
            **options,
        )
    assert not (tmp_path / "native").exists()
    assert not (tmp_path / "openvino").exists()


def test_openvino_package_records_export_and_completes_processor_config(
    checkpoint: Path,
    dataset: Path,
    tmp_path: Path,
) -> None:
    def export(ov_dir: Path) -> dict:
        (ov_dir / "config").mkdir(parents=True)
        (ov_dir / "model_fp16.xml").write_text("<net/>", encoding="utf-8")
        (ov_dir / "model_fp16.bin").write_bytes(b"ir")
        (ov_dir / "config" / "config.json").write_text("{}", encoding="utf-8")
        return {"precision": "fp16", "verification": {"cosine": 0.999999, "mae": 3.7e-5}, "llm_lang_tokens": 64}

    output = packaging.write_openvino_package(
        export,
        tmp_path / "openvino",
        checkpoint=checkpoint,
        io=IoSpec.from_modality_json(dataset / "meta" / "modality.json"),
        run_info=packaging.read_run(checkpoint),
        environment=OPENVINO,
    )
    artifact = output / descriptor_mod.ARTIFACT_NAME
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert "callbacks" not in manifest["model"]
    for name in ("processor_config.json", "statistics.json", "embodiment_id.json"):
        assert (artifact / "openvino" / "config" / name).is_file()
    descriptor = descriptor_mod.load_descriptor(artifact)
    assert descriptor["format"] == descriptor_mod.FORMAT_OPENVINO
    assert descriptor["export"]["ir"] == ["model_fp16.xml"]
    assert descriptor["export"]["verification"]["cosine"] == pytest.approx(0.999999)
    patches = descriptor["environment"]["source"]["patches"][0]
    assert descriptor["environment"]["name"] == "robotics-ai-suite-openvino"
    assert patches["tree"] == "d657bcb89b8937495b8c849d7cfb8c9f3d1e5601"
    assert len(patches["files"]) == 8


def test_upstream_released_checkpoints_keep_root_processor_files(
    checkpoint: Path,
    dataset: Path,
    tmp_path: Path,
) -> None:
    for name in ("processor_config.json", "statistics.json", "embodiment_id.json"):
        (checkpoint / "processor" / name).rename(checkpoint / name)
    (checkpoint / "processor").rmdir()
    output = packaging.write_native_package(
        checkpoint,
        tmp_path / "native",
        io=IoSpec.from_modality_json(dataset / "meta" / "modality.json"),
        run_info={"embodiment_tag": "LIBERO_PANDA"},
        environment=NATIVE,
    )
    model = output / descriptor_mod.ARTIFACT_NAME / "model"
    assert {"processor_config.json", "statistics.json", "embodiment_id.json"} <= {path.name for path in model.iterdir()}


def test_descriptors_without_an_environment_are_rejected(checkpoint: Path, dataset: Path, tmp_path: Path) -> None:
    output = packaging.write_native_package(
        checkpoint,
        tmp_path / "native",
        io=IoSpec.from_modality_json(dataset / "meta" / "modality.json"),
        run_info=packaging.read_run(checkpoint),
        environment=NATIVE,
    )
    descriptor_path = output / descriptor_mod.ARTIFACT_NAME / descriptor_mod.DESCRIPTOR_NAME
    descriptor = json.loads(descriptor_path.read_text(encoding="utf-8"))
    del descriptor["environment"]
    descriptor_path.write_text(json.dumps(descriptor), encoding="utf-8")
    with pytest.raises(ValueError, match="does not record its worker environment"):
        descriptor_mod.load_descriptor(output / descriptor_mod.ARTIFACT_NAME)


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("[]", "Expected a JSON object"),
        (
            json.dumps({
                "format_version": 1,
                "policy": "gr00t_n1d7",
                "format": "native",
                "model_dir": "model",
                "environment": NATIVE,
            }),
            "embodiment_tag",
        ),
        (
            json.dumps({
                "format_version": 1,
                "policy": "gr00t_n1d7",
                "format": "native",
                "model_dir": "model",
                "embodiment_tag": 123,
                "environment": NATIVE,
            }),
            "embodiment_tag",
        ),
    ],
    ids=["non-dict", "missing-embodiment", "non-string-embodiment"],
)
def test_malformed_descriptors_are_rejected(tmp_path: Path, content: str, match: str) -> None:
    artifact = tmp_path / descriptor_mod.ARTIFACT_NAME
    (artifact / "model").mkdir(parents=True)
    (artifact / descriptor_mod.DESCRIPTOR_NAME).write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        descriptor_mod.load_descriptor(artifact)


def test_existing_outputs_are_not_overwritten(checkpoint: Path, dataset: Path, tmp_path: Path) -> None:
    (tmp_path / "taken").mkdir()
    with pytest.raises(FileExistsError):
        packaging.write_native_package(
            checkpoint,
            tmp_path / "taken",
            io=IoSpec.from_modality_json(dataset / "meta" / "modality.json"),
            run_info={},
            environment=NATIVE,
        )


def test_symlinked_checkpoint_files_are_rejected(checkpoint: Path, dataset: Path, tmp_path: Path) -> None:
    (checkpoint / "model-00002-of-00002.safetensors").symlink_to(checkpoint / "model-00001-of-00001.safetensors")
    with pytest.raises(ValueError, match="symbolic link"):
        packaging.write_native_package(
            checkpoint,
            tmp_path / "native",
            io=IoSpec.from_modality_json(dataset / "meta" / "modality.json"),
            run_info={},
            environment=NATIVE,
        )


def test_symlinked_processor_files_are_rejected_in_openvino_package(
    checkpoint: Path,
    dataset: Path,
    tmp_path: Path,
) -> None:
    external = tmp_path / "secret.json"
    external.write_text('{"secret": true}', encoding="utf-8")
    stats = checkpoint / "processor" / "statistics.json"
    stats.unlink()
    stats.symlink_to(external)

    def export(ov_dir: Path) -> dict[str, Any]:
        (ov_dir / "config").mkdir(parents=True)
        (ov_dir / "model_fp16.xml").write_text("<net/>", encoding="utf-8")
        return {"precision": "fp16"}

    with pytest.raises(ValueError, match="symbolic link"):
        packaging.write_openvino_package(
            export,
            tmp_path / "openvino",
            checkpoint=checkpoint,
            io=IoSpec.from_modality_json(dataset / "meta" / "modality.json"),
            run_info=packaging.read_run(checkpoint),
            environment=OPENVINO,
        )
    assert not (tmp_path / "openvino").exists()
