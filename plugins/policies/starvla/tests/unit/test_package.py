# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Package structure, allowlists, and untrusted descriptor validation."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from physicalai.inference.manifest import Manifest

from physicalai_starvla_policy_plugin import envs as environments
from physicalai_starvla_policy_plugin.engine.packaging import write_package
from physicalai_starvla_policy_plugin.models import FAST_TOKENIZER_FILES, trained_with_state
from physicalai_starvla_policy_plugin.runtime.descriptor import ARTIFACT, BACKBONE_DIR, IoSpec
from physicalai_starvla_policy_plugin.runtime.native import load_descriptor, package_environment


def test_package_roundtrip(package: Path, io: IoSpec) -> None:
    descriptor = load_descriptor(package / ARTIFACT)
    # The fixture run was trained without proprioceptive state (StarVLA's default), so the package maps none.
    assert IoSpec.from_dict(descriptor["io"]) == replace(io, state={})
    assert Manifest.load(package / "manifest.json").model.artifacts == {"starvla": ARTIFACT}
    assert "callbacks" not in json.loads((package / "manifest.json").read_text())["model"]
    assert (package / ARTIFACT / BACKBONE_DIR / "tokenizer.json").is_file()
    assert not list(package.rglob("*.py"))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("format_version", 2),
        ("format_version", True),
        ("policy", "other"),
        ("checkpoint", "../../escape.safetensors"),
        ("checkpoint", "/etc/passwd"),
        ("checkpoint", None),
        ("unnorm_key", 2),
        ("environment", {}),
        ("io", []),
    ],
)
def test_bad_descriptor(package: Path, field: str, value: object) -> None:
    path = package / ARTIFACT / "package.json"
    data = json.loads(path.read_text())
    data[field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=r"Unsupported|Package|paths|escapes|normalization|pins|mapping"):
        load_descriptor(path.parent)


def test_descriptor_symlink_escape(package: Path, tmp_path: Path) -> None:
    config = package / ARTIFACT / BACKBONE_DIR / "config.json"
    outside = tmp_path / "outside.json"
    outside.write_text("{}")
    config.unlink()
    config.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        load_descriptor(package / ARTIFACT)


@pytest.mark.parametrize("shallow_path", ["model.safetensors", "x/model.safetensors"])
def test_descriptor_rejects_shallow_checkpoint_paths(package: Path, shallow_path: str) -> None:
    artifact = package / ARTIFACT
    target = artifact / shallow_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"tiny fake model")
    path = artifact / "package.json"
    data = json.loads(path.read_text())
    data["checkpoint"] = shallow_path
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=r"model/checkpoints/model\.safetensors"):
        load_descriptor(artifact)


def test_export_does_not_overwrite(package: Path, checkpoint: Path, backbone: Path, io: IoSpec) -> None:
    with pytest.raises(FileExistsError):
        write_package(checkpoint, package, backbone=backbone, io=io, unnorm_key="franka")
    assert load_descriptor(package / ARTIFACT)["policy"] == "QwenGR00T"


def test_failed_export_is_atomic(tmp_path: Path, checkpoint: Path, backbone: Path, io: IoSpec) -> None:
    (backbone / "bad.json").symlink_to(tmp_path / "run" / "dataset_statistics.json")
    output = tmp_path / "failed"
    with pytest.raises(ValueError, match="symlinks"):
        write_package(checkpoint, output, backbone=backbone, io=io, unnorm_key="franka")
    assert not output.exists()
    assert not list(tmp_path.glob(".starvla-*"))


def test_pickle_checkpoint_is_rejected(tmp_path: Path, backbone: Path, io: IoSpec) -> None:
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"not safe")
    with pytest.raises(ValueError, match="safetensors"):
        write_package(checkpoint, tmp_path / "out", backbone=backbone, io=io, unnorm_key="franka")


@pytest.mark.parametrize(
    "action",
    [
        {},
        {"action.a": [1, 2]},
        {"action.a": [0, 2], "action.b": [1, 3]},
        {"action.a": [False, 1]},
        {"action.a": [-1, 2]},
    ],
)
def test_invalid_action_mapping(action: dict) -> None:
    with pytest.raises(ValueError, match=r"mapping|slices|slice"):
        IoSpec(cameras={"video.main": "front"}, state={}, action=action)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("missing", False),
        (False, False),
        ("False", False),
        (0, False),
        (True, True),
        ("true", True),
        ("false", True),  # Upstream only treats False and "False" as off.
        (None, True),
    ],
)
def test_state_rule_mirrors_starvla(value: object, *, expected: bool) -> None:
    assert trained_with_state({} if value == "missing" else {"include_state": value}) is expected


@pytest.mark.parametrize(
    ("vla_data", "keeps_state"),
    [
        ("", False),
        ("datasets:\n  vla_data:\n    include_state: false\n", False),
        ("datasets:\n  vla_data:\n    include_state: true\n", True),
    ],
)
def test_package_maps_state_only_if_training_used_it(
    tmp_path: Path,
    checkpoint: Path,
    backbone: Path,
    io: IoSpec,
    vla_data: str,
    *,
    keeps_state: bool,
) -> None:
    (checkpoint.parents[1] / "config.yaml").write_text("framework:\n  name: QwenGR00T\n" + vla_data)
    exported = write_package(checkpoint, tmp_path / "state-export", backbone=backbone, io=io, unnorm_key="franka")
    state = load_descriptor(exported / ARTIFACT)["io"]["state"]
    assert state == ({"state.arm": [0, 2]} if keeps_state else {})


def test_unsupported_backbones_and_package_folders_are_refused(
    tmp_path: Path,
    checkpoint: Path,
    backbone: Path,
    io: IoSpec,
    package: Path,
) -> None:
    (backbone / "config.json").write_text('{"model_type": "florence2"}')
    with pytest.raises(ValueError, match=r"requires a Qwen3-VL or Qwen3\.5 backbone"):
        write_package(checkpoint, tmp_path / "florence-export", backbone=backbone, io=io, unnorm_key="franka")
    path = package / ARTIFACT / "package.json"
    data = json.loads(path.read_text())
    data["backbone"] = "../escape"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="backbone"):
        load_descriptor(path.parent)


def test_qwen3_vl_moe_backbones_are_refused(tmp_path: Path, checkpoint: Path, backbone: Path, io: IoSpec) -> None:
    (backbone / "config.json").write_text('{"model_type": "qwen3_vl_moe"}')

    with pytest.raises(ValueError, match="Qwen3-VL MoE backbones are not supported"):
        write_package(checkpoint, tmp_path / "moe-export", backbone=backbone, io=io, unnorm_key="franka")
    assert not (tmp_path / "moe-export").exists()


@pytest.fixture
def fast(tmp_path: Path) -> Path:
    # A FAST tokenizer folder as downloaded from physical-intelligence/fast, code included.
    root = tmp_path / "fast"
    root.mkdir()
    for name in FAST_TOKENIZER_FILES:
        (root / name).write_text("{}")
    (root / "processing_action_tokenizer.py").write_text("raise RuntimeError('must not ship')")
    return root


def test_a_qwenfast_package_carries_its_fast_tokenizer_data(
    tmp_path: Path,
    checkpoint: Path,
    backbone: Path,
    io: IoSpec,
    fast: Path,
) -> None:
    config = checkpoint.parents[1] / "config.yaml"
    config.write_text("framework:\n  name: QwenFast\n")
    with pytest.raises(ValueError, match="fast_tokenizer_path"):
        write_package(checkpoint, tmp_path / "no-fast", backbone=backbone, io=io, unnorm_key="franka")

    config.write_text(f"framework:\n  name: QwenFast\n  action_model:\n    fast_tokenizer_path: {fast}\n")
    action = backbone.rename(backbone.with_name("Qwen3-VL-4B-Instruct-Action"))
    package = write_package(checkpoint, tmp_path / "fast-export", backbone=action, io=io, unnorm_key="franka")
    artifact = package / ARTIFACT

    descriptor = load_descriptor(artifact)
    assert descriptor["fast_tokenizer"] == "FAST"
    # StarVLA enables the action tokens only when the backbone path says -Action.
    assert descriptor["backbone"] == "Qwen3-VL-Action"
    assert (artifact / "Qwen3-VL-Action" / "config.json").is_file()
    assert sorted(path.name for path in (artifact / "FAST").iterdir()) == sorted(FAST_TOKENIZER_FILES)
    (artifact / "FAST" / "tokenizer.json").unlink()
    with pytest.raises(ValueError, match="does not exist"):
        load_descriptor(artifact)


def test_a_qwen35_package_runs_in_its_frameworks_environment(
    tmp_path: Path,
    checkpoint: Path,
    backbone: Path,
    io: IoSpec,
) -> None:
    (backbone / "config.json").write_text('{"model_type": "qwen3_5"}')
    package = write_package(checkpoint, tmp_path / "qwen35", backbone=backbone, io=io, unnorm_key="franka")
    artifact = package / ARTIFACT
    descriptor = load_descriptor(artifact)

    assert descriptor["backbone"] == "Qwen3.5"
    assert package_environment(descriptor) is environments.QWENGR00T_QWEN35
    # A package recorded with other pins is refused.
    data = json.loads((artifact / "package.json").read_text())
    stale = {**environments.QWENGR00T.provenance(), "lock_sha256": "0" * 64}
    (artifact / "package.json").write_text(json.dumps({**data, "environment": stale}))
    with pytest.raises(ValueError, match="pins differ"):
        load_descriptor(artifact)


def test_qwenfast_is_not_packaged_on_qwen35(tmp_path: Path, checkpoint: Path, backbone: Path, io: IoSpec) -> None:
    (backbone / "config.json").write_text('{"model_type": "qwen3_5"}')
    (checkpoint.parents[1] / "config.yaml").write_text("framework:\n  name: QwenFast\n")

    with pytest.raises(ValueError, match=r"no Qwen3\.5 environment"):
        write_package(checkpoint, tmp_path / "fast35", backbone=backbone, io=io, unnorm_key="franka")


def test_world_model_frameworks_need_their_world_model(
    tmp_path: Path,
    checkpoint: Path,
    backbone: Path,
    io: IoSpec,
) -> None:
    (checkpoint.parents[1] / "config.yaml").write_text("framework:\n  name: CosmoPredict2GR00T\n")
    with pytest.raises(ValueError, match="needs a Cosmos-Predict2 world model"):
        write_package(checkpoint, tmp_path / "vlm", backbone=backbone, io=io, unnorm_key="franka")
    (backbone / "model_index.json").write_text('{"_class_name": "WanPipeline"}')
    with pytest.raises(ValueError, match="Cosmos2VideoToWorldPipeline"):
        write_package(checkpoint, tmp_path / "wan", backbone=backbone, io=io, unnorm_key="franka")


def test_wan_runs_are_packaged_with_their_wan22_folder(
    tmp_path: Path,
    checkpoint: Path,
    io: IoSpec,
) -> None:
    (checkpoint.parents[1] / "config.yaml").write_text("framework:\n  name: WanOFT\n")
    wan = tmp_path / "Wan2.2-TI2V-5B-Diffusers"
    for part in ("vae", "transformer", "text_encoder"):
        (wan / part).mkdir(parents=True)
        (wan / part / "diffusion_pytorch_model.safetensors").write_bytes(b"weights")
    (wan / "model_index.json").write_text('{"_class_name": "WanPipeline"}')
    (wan / "vae" / "config.json").write_text('{"z_dim": 16}')
    with pytest.raises(ValueError, match=r"needs a Wan2\.2-TI2V world model"):
        write_package(checkpoint, tmp_path / "wan21", backbone=wan, io=io, unnorm_key="franka")
    (wan / "vae" / "config.json").write_text('{"z_dim": 48}')

    package = write_package(checkpoint, tmp_path / "wan22", backbone=wan, io=io, unnorm_key="franka")

    descriptor = load_descriptor(package / ARTIFACT)
    assert descriptor["backbone"] == "Wan2.2-TI2V"
    assert package_environment(descriptor) is environments.POLICY_ENVIRONMENTS["WanOFT"]
    assert (package / ARTIFACT / "Wan2.2-TI2V" / "vae" / "config.json").is_file()


QWENPI_CONFIG = """framework:
  name: QwenPI
  action_model:
    action_horizon: 8
    diffusion_model_cfg:
      interleave_self_attention: true
trainer:
  max_train_steps: 20
"""


def test_overrides_change_the_packaged_config_and_are_recorded(
    tmp_path: Path,
    checkpoint: Path,
    backbone: Path,
    io: IoSpec,
) -> None:
    """A published checkpoint's compatibility flag goes into the package, not the run."""
    import yaml  # ruff: ignore[import-outside-top-level]

    run_config = checkpoint.parents[1] / "config.yaml"
    run_config.write_text(QWENPI_CONFIG)
    overrides = [
        "framework.action_model.diffusion_model_cfg.use_canonical_forward=false",
        "--datasets.vla_data.data_root_dir=/data/libero",
        "trainer.max_train_steps=40",
    ]
    package = write_package(
        checkpoint,
        tmp_path / "out",
        backbone=backbone,
        io=io,
        unnorm_key="franka",
        overrides=overrides,
    )

    packaged = yaml.safe_load((package / ARTIFACT / "model" / "config.yaml").read_text())
    assert packaged["framework"]["action_model"]["diffusion_model_cfg"] == {
        "interleave_self_attention": True,
        "use_canonical_forward": False,
    }
    assert packaged["datasets"]["vla_data"]["data_root_dir"] == "/data/libero"
    assert packaged["trainer"]["max_train_steps"] == 40
    assert run_config.read_text() == QWENPI_CONFIG
    descriptor = load_descriptor(package / ARTIFACT)
    assert descriptor["config_overrides"] == [item.removeprefix("--") for item in overrides]
    # Without overrides, the config is copied as trained and nothing is recorded.
    plain = write_package(checkpoint, tmp_path / "plain", backbone=backbone, io=io, unnorm_key="franka")
    assert (plain / ARTIFACT / "model" / "config.yaml").read_text() == QWENPI_CONFIG
    assert "config_overrides" not in load_descriptor(plain / ARTIFACT)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (["framework.name=QwenOFT"], "framework.name"),
        (["framework.qwenvl.base_vlm=/other"], "base_vlm"),
        (["framework.world_model.base_wm=/other"], "base_wm"),
        (["datasets.vla_data.include_state=true"], "include_state"),
        (["framework.action_model.action_horizon=4"], "action_horizon"),
        (["framework.action_model.future_action_window_size=3"], "future_action_window_size"),
        (["framework.action_model.fast_tokenizer_path=/fast"], "fast_tokenizer_path"),
        (["framework.action_model={}"], "would change"),
        (["datasets=null"], "would change"),
        (["framework.name.inner=1"], "would change"),
        (["trainer.max_train_steps"], "KEY=VALUE"),
        (["=1"], "KEY=VALUE"),
        (["trainer..steps=1"], "KEY=VALUE"),
        (["trainer.max_train_steps.inner=1"], "not a mapping"),
    ],
)
def test_overrides_of_settings_the_package_is_built_from_are_refused(
    tmp_path: Path,
    checkpoint: Path,
    backbone: Path,
    io: IoSpec,
    overrides: object,
    match: str,
) -> None:
    (checkpoint.parents[1] / "config.yaml").write_text(QWENPI_CONFIG)
    with pytest.raises(ValueError, match=match):
        write_package(checkpoint, tmp_path / "out", backbone=backbone, io=io, unnorm_key="franka", overrides=overrides)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("recorded", ["not a list", [], [3], ["framework.name=QwenOFT"]])
def test_recorded_config_overrides_are_checked(package: Path, recorded: object) -> None:
    path = package / ARTIFACT / "package.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "config_overrides": recorded}))
    with pytest.raises(ValueError, match=r"config_overrides|would change"):
        load_descriptor(path.parent)


def test_one_override_string_instead_of_a_list_is_a_type_error(
    tmp_path: Path,
    checkpoint: Path,
    backbone: Path,
    io: IoSpec,
) -> None:
    with pytest.raises(TypeError, match="list of KEY=VALUE"):
        write_package(
            checkpoint,
            tmp_path / "out",
            backbone=backbone,
            io=io,
            unnorm_key="franka",
            overrides="trainer.max_train_steps=1",
        )
