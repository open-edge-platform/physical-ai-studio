# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""LeRobot package and loader trust boundaries.

Export, load, actions and reset with a real checkpoint are covered by
``library/tests/regression/test_plugin.py``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from physicalai.engine import Run

from physicalai_lerobot_policy_plugin.engine import LeRobotEngine
from physicalai_lerobot_policy_plugin.engine.packaging import native_model_directory
from physicalai_lerobot_policy_plugin.validation import validate_peft_adapter_config, validate_processor_configs


def _write_native_checkpoint(model_dir: Path, policy: str = "act") -> None:
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(json.dumps({"type": policy}), encoding="utf-8")
    (model_dir / "train_config.json").write_text(
        json.dumps({"policy": {"type": policy}, "steps": 1}),
        encoding="utf-8",
    )
    (model_dir / "model.safetensors").write_bytes(b"native weights")
    _write_processors(model_dir)


def _write_processors(model_dir: Path, **step_overrides: object) -> None:
    """Write processor configs shaped like LeRobot's, with one registered step and its state."""
    state_file = "policy_preprocessor_step_0_normalizer_processor.safetensors"
    (model_dir / state_file).write_bytes(b"stats")
    step: dict[str, object] = {"registry_name": "normalizer_processor", "config": {}, "state_file": state_file}
    step.update(step_overrides)
    step = {key: value for key, value in step.items() if value is not None}
    (model_dir / "policy_preprocessor.json").write_text(json.dumps({"name": "pre", "steps": [step]}), encoding="utf-8")
    (model_dir / "policy_postprocessor.json").write_text(
        json.dumps({"name": "post", "steps": [{"registry_name": "device_processor", "config": {}}]}),
        encoding="utf-8",
    )


def test_export_rejects_pretrained_model_symlink_escape(tmp_path: Path) -> None:
    outside_checkpoint = tmp_path / "outside" / "pretrained_model"
    _write_native_checkpoint(outside_checkpoint)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "pretrained_model").symlink_to(outside_checkpoint, target_is_directory=True)
    package_dir = tmp_path / "package"

    with pytest.raises(ValueError, match="escapes"):
        LeRobotEngine.export(run_dir, output_path=package_dir)

    assert not package_dir.exists()


def test_runtime_loader_rejects_artifact_symlink_escape(tmp_path: Path) -> None:
    from physicalai.inference.manifest import Manifest, ModelSpec, PolicySpec
    from physicalai.inference.model import InferenceModel

    package_dir = tmp_path / "package"
    package_dir.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (package_dir / "act.lerobot").symlink_to(outside_dir, target_is_directory=True)
    Manifest(
        policy=PolicySpec(name="act"),
        model=ModelSpec(artifacts={"lerobot": "act.lerobot"}),
    ).save(package_dir / "manifest.json")

    with pytest.raises(ValueError, match="escapes"):
        InferenceModel(package_dir, device="cpu")


def test_export_rejects_unsafe_policy_directory_component(tmp_path: Path) -> None:
    native_model_dir = tmp_path / "checkpoint" / "pretrained_model"
    _write_native_checkpoint(native_model_dir)
    (native_model_dir / "train_config.json").write_text(
        json.dumps({"policy": {"type": "../outside"}}),
        encoding="utf-8",
    )
    package_dir = tmp_path / "package"

    with pytest.raises(ValueError, match="policy type"):
        LeRobotEngine.export(native_model_dir, output_path=package_dir)

    assert not package_dir.exists()


@pytest.mark.parametrize(
    ("step_overrides", "error"),
    [
        ({"registry_name": "smolvla_new_line_processor"}, None),
        ({"registry_name": "action_tokenizer_processor"}, "disallowed remote-code processor step"),
        ({"registry_name": "groot_n1_7_vlm_encode_v1"}, "disallowed remote-code processor step"),
        ({"registry_name": "wall_x_tokenizer"}, "disallowed remote-code processor step"),
        ({"registry_name": "../bad"}, "invalid processor step name"),
        (
            {"registry_name": None, "class": "lerobot.processor.normalize_processor.NormalizerProcessorStep"},
            None,
        ),
        (
            {"registry_name": None, "class": "lerobot.processor.tokenizer_processor.ActionTokenizerProcessorStep"},
            "disallowed processor class",
        ),
        (
            {"registry_name": None, "class": "lerobot.rewards.robometer.processor_robometer.RobometerEncoderStep"},
            "disallowed processor class",
        ),
        (
            {"registry_name": None, "class": "os.system"},
            "disallowed processor class",
        ),
        ({"config": {"trust_remote_code": True}}, "trust_remote_code"),
        ({"registry_name": "normalizer_processor", "class": "lerobot.processor.X"}, "not both"),
        ({"state_file": "../outside.safetensors"}, "invalid state file"),
        ({"state_file": "a..b.safetensors"}, "invalid state file"),
        ({"state_file": "weights.pickle"}, "invalid state file"),
        ({"state_file": "missing.safetensors"}, "state file is missing"),
    ],
)
def test_processor_configs_are_checked_before_lerobot_loads_them(
    tmp_path: Path,
    step_overrides: dict[str, object],
    error: str | None,
) -> None:
    model_dir = tmp_path / "pretrained_model"
    _write_native_checkpoint(model_dir)
    _write_processors(model_dir, **step_overrides)

    if error is None:
        validate_processor_configs(model_dir)
    else:
        with pytest.raises((ValueError, FileNotFoundError), match=error):
            validate_processor_configs(model_dir)


def test_processor_validation_rejects_symlinks(tmp_path: Path) -> None:
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"stats")
    model_dir = tmp_path / "pretrained_model"
    _write_native_checkpoint(model_dir)
    state_file = model_dir / "policy_preprocessor_step_0_normalizer_processor.safetensors"
    state_file.unlink()
    state_file.symlink_to(outside)

    with pytest.raises(ValueError, match="symbolic link"):
        validate_processor_configs(model_dir)


def test_export_accepts_newly_unlocked_policy_and_rejects_incomplete_checkpoint(tmp_path: Path) -> None:
    incomplete = tmp_path / "incomplete" / "pretrained_model"
    _write_native_checkpoint(incomplete)
    (incomplete / "policy_postprocessor.json").unlink()
    with pytest.raises(FileNotFoundError, match="missing policy_postprocessor.json"):
        LeRobotEngine.export(incomplete, output_path=tmp_path / "export-incomplete")
    assert not (tmp_path / "export-incomplete").exists()

    unlocked = tmp_path / "unlocked" / "pretrained_model"
    _write_native_checkpoint(unlocked, policy="vqbet")
    pkg = LeRobotEngine.export(unlocked, output_path=tmp_path / "export-unlocked")
    assert (pkg / "vqbet.lerobot" / "pretrained_model" / "config.json").is_file()


def _write_ema_run(run_dir: Path, *, ema_enabled: bool = True) -> tuple[Path, Path, Path]:
    step_dir = run_dir / "checkpoints" / "000005"
    live_dir = step_dir / "pretrained_model"
    ema_dir = step_dir / "pretrained_model_ema"
    _write_native_checkpoint(live_dir, policy="diffusion")
    _write_native_checkpoint(ema_dir, policy="diffusion")
    (live_dir / "model.safetensors").write_bytes(b"live weights")
    (ema_dir / "model.safetensors").write_bytes(b"ema weights")
    ema_cfg: dict[str, Any] | None = {"type": "warmup"} if ema_enabled else None
    for model_dir in (live_dir, ema_dir):
        (model_dir / "train_config.json").write_text(
            json.dumps({"policy": {"type": "diffusion"}, "steps": 5, "ema": ema_cfg}),
            encoding="utf-8",
        )
    last_dir = run_dir / "checkpoints" / "last"
    last_dir.symlink_to("000005")
    return step_dir, live_dir, ema_dir


def test_ema_checkpoint_discovery_selection_and_explicit_path_precedence(tmp_path: Path) -> None:
    run_dir = tmp_path / "ema_run"
    step_dir, live_dir, ema_dir = _write_ema_run(run_dir, ema_enabled=True)

    # Run / step directory defaults to EMA when enabled & valid, and respects explicit use_ema.
    assert native_model_directory(run_dir) == ema_dir.resolve()
    assert native_model_directory(run_dir, use_ema=True) == ema_dir.resolve()
    assert native_model_directory(run_dir, use_ema=False) == live_dir.resolve()
    assert native_model_directory(run_dir / "checkpoints" / "last") == ema_dir.resolve()
    assert native_model_directory(step_dir, use_ema=False) == live_dir.resolve()

    # Run object respects use_ema=None / True / False regardless of whether Run.checkpoint points to EMA or live.
    ema_run = Run(
        framework="lerobot",
        output_dir=run_dir,
        checkpoint=run_dir / "checkpoints" / "last" / "pretrained_model_ema",
    )
    live_run = Run(
        framework="lerobot",
        output_dir=run_dir,
        checkpoint=run_dir / "checkpoints" / "last" / "pretrained_model",
    )
    assert native_model_directory(ema_run) == ema_dir.resolve()
    assert native_model_directory(ema_run, use_ema=False) == live_dir.resolve()
    assert native_model_directory(live_run) == ema_dir.resolve()
    assert native_model_directory(live_run, use_ema=False) == live_dir.resolve()

    # Explicit .../pretrained_model and .../pretrained_model_ema paths are ALWAYS respected verbatim.
    assert native_model_directory(live_dir) == live_dir.resolve()
    assert native_model_directory(live_dir, use_ema=True) == live_dir.resolve()
    assert native_model_directory(ema_dir) == ema_dir.resolve()
    assert native_model_directory(ema_dir, use_ema=False) == ema_dir.resolve()

    # Exporting a Run defaults to EMA weights and honors use_ema=False for live weights.
    pkg_ema = LeRobotEngine.export(ema_run, tmp_path / "pkg_ema")
    pkg_live = LeRobotEngine.export(ema_run, tmp_path / "pkg_live", use_ema=False)
    assert (pkg_ema / "diffusion.lerobot" / "pretrained_model" / "model.safetensors").read_bytes() == b"ema weights"
    assert (pkg_live / "diffusion.lerobot" / "pretrained_model" / "model.safetensors").read_bytes() == b"live weights"


def test_ema_missing_or_disabled_and_symlink_escape(tmp_path: Path) -> None:
    disabled_run = tmp_path / "disabled_ema_run"
    _, live_dir, _ = _write_ema_run(disabled_run, ema_enabled=False)
    assert native_model_directory(disabled_run) == live_dir.resolve()

    no_ema_run = tmp_path / "no_ema_run"
    _write_native_checkpoint(no_ema_run / "checkpoints" / "last" / "pretrained_model")
    with pytest.raises(FileNotFoundError, match=r"No EMA LeRobot config\.json"):
        native_model_directory(no_ema_run, use_ema=True)

    outside = tmp_path / "outside" / "pretrained_model_ema"
    _write_native_checkpoint(outside)
    escaping_run = tmp_path / "escaping_run"
    escaping_run.mkdir()
    (escaping_run / "pretrained_model_ema").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        native_model_directory(escaping_run, use_ema=True)


def _write_peft_checkpoint(
    model_dir: Path,
    *,
    base_model: object = "HuggingFaceVLA/smolvla_libero",
    adapter_overrides: dict[str, object] | None = None,
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps({"type": "smolvla", "use_peft": True}), encoding="utf-8")
    adapter_cfg: dict[str, object] = {
        "peft_type": "LORA",
        "base_model_name_or_path": base_model,
        "revision": None,
        "inference_mode": True,
        "r": 8,
        "lora_alpha": 8,
        "auto_mapping": {
            "base_model_class": "SmolVLAPolicy",
            "parent_library": "lerobot.policies.smolvla.modeling_smolvla",
        },
    }
    if adapter_overrides:
        adapter_cfg.update(adapter_overrides)
    (model_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg), encoding="utf-8")
    (model_dir / "adapter_model.safetensors").write_bytes(b"lora weights")
    _write_processors(model_dir)


def test_peft_packaging_and_validation_accepts_hub_and_local_bases(tmp_path: Path) -> None:
    hub_peft = tmp_path / "hub_peft" / "pretrained_model"
    _write_peft_checkpoint(hub_peft, base_model="HuggingFaceVLA/smolvla_libero")
    pkg = LeRobotEngine.export(hub_peft, tmp_path / "pkg_hub_peft")
    packaged = pkg / "smolvla.lerobot" / "pretrained_model"
    assert (packaged / "adapter_config.json").is_file()
    assert (packaged / "adapter_model.safetensors").is_file()
    assert not (packaged / "model.safetensors").exists()

    local_base = tmp_path / "local_base"
    local_base.mkdir()
    (local_base / "config.json").write_text('{"type": "smolvla"}', encoding="utf-8")
    (local_base / "model.safetensors").write_bytes(b"weights")
    local_peft = tmp_path / "local_peft" / "pretrained_model"
    _write_peft_checkpoint(local_peft, base_model=str(local_base))
    validate_peft_adapter_config(local_peft)


@pytest.mark.parametrize(
    ("adapter_overrides", "match"),
    [
        ({"base_model_name_or_path": "../outside"}, "cannot contain '..'"),
        ({"base_model_name_or_path": "/base/../etc"}, "cannot contain '..'"),
        ({"base_model_name_or_path": "https://evil.example/model"}, "unsafe base_model_name_or_path"),
        ({"base_model_name_or_path": "/nonexistent/local/model"}, "valid Hugging Face repo id or existing"),
        ({"base_model_name_or_path": ""}, "non-empty 'base_model_name_or_path'"),
        ({"trust_remote_code": True}, "trust_remote_code"),
        ({"auto_mapping": {"base_model_class": "Popen", "parent_library": "subprocess"}}, "disallowed auto_mapping"),
        ({"megatron_core": "os"}, "disallowed megatron_core"),
        ({"revision": "../main"}, "invalid revision"),
    ],
)
def test_peft_validation_rejects_unsafe_adapter_configs(
    tmp_path: Path,
    adapter_overrides: dict[str, object],
    match: str,
) -> None:
    model_dir = tmp_path / "bad_peft" / "pretrained_model"
    _write_peft_checkpoint(model_dir, adapter_overrides=adapter_overrides)
    with pytest.raises(ValueError, match=match):
        LeRobotEngine.export(model_dir, tmp_path / "pkg_should_not_exist")
    assert not (tmp_path / "pkg_should_not_exist").exists()


def test_peft_validation_rejects_symlinks_invalid_json_and_missing_weights(tmp_path: Path) -> None:
    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"weights")

    missing_weights = tmp_path / "missing_weights"
    _write_peft_checkpoint(missing_weights)
    (missing_weights / "adapter_model.safetensors").unlink()
    with pytest.raises(FileNotFoundError, match=r"missing adapter_model\.safetensors"):
        validate_peft_adapter_config(missing_weights)

    symlink_weights = tmp_path / "symlink_weights"
    _write_peft_checkpoint(symlink_weights)
    (symlink_weights / "adapter_model.safetensors").unlink()
    (symlink_weights / "adapter_model.safetensors").symlink_to(outside)
    with pytest.raises(ValueError, match="symbolic link"):
        validate_peft_adapter_config(symlink_weights)

    symlink_cfg = tmp_path / "symlink_cfg"
    _write_peft_checkpoint(symlink_cfg)
    outside_cfg = tmp_path / "outside.json"
    outside_cfg.write_text("{}", encoding="utf-8")
    (symlink_cfg / "adapter_config.json").unlink()
    (symlink_cfg / "adapter_config.json").symlink_to(outside_cfg)
    with pytest.raises(ValueError, match="symbolic link"):
        validate_peft_adapter_config(symlink_cfg)

    bad_json = tmp_path / "bad_json"
    _write_peft_checkpoint(bad_json)
    (bad_json / "adapter_config.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        validate_peft_adapter_config(bad_json)


def _make_hf_snapshot(hub: Path, repo_folder: str = "models--org--repo") -> tuple[Path, Path, Path]:
    repo = hub / repo_folder
    blobs, snap = repo / "blobs", repo / "snapshots" / "0123456789abcdef"
    blobs.mkdir(parents=True, exist_ok=True)
    snap.mkdir(parents=True, exist_ok=True)
    (blobs / "cfg").write_text('{"type": "smolvla"}', encoding="utf-8")
    (blobs / "w").write_bytes(b"w")
    return repo, blobs, snap


def test_peft_validation_accepts_hf_cache_snapshots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hub = tmp_path / "hub"
    for repo_folder, use_abs in (
        ("models--org--repo", False),
        ("models--org--_model", False),
        ("models--org--abs", True),
    ):
        _, blobs, snap = _make_hf_snapshot(hub, repo_folder)
        (snap / "config.json").symlink_to((blobs / "cfg") if use_abs else Path("../../blobs/cfg"))
        (snap / "model.safetensors").symlink_to(Path("../../blobs/w"))
        _write_peft_checkpoint(tmp_path / f"peft_{repo_folder}", base_model=str(snap))
        validate_peft_adapter_config(tmp_path / f"peft_{repo_folder}")

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    _, _, t_snap = _make_hf_snapshot(tmp_path / "home" / ".cache" / "huggingface" / "hub")
    (t_snap / "config.json").symlink_to(Path("../../blobs/cfg"))
    _write_peft_checkpoint(
        tmp_path / "pt", base_model=f"~/.cache/huggingface/hub/models--org--repo/snapshots/{t_snap.name}"
    )
    validate_peft_adapter_config(tmp_path / "pt")
    monkeypatch.chdir(t_snap.parent.parent)
    _write_peft_checkpoint(tmp_path / "pr", base_model=f"snapshots/{t_snap.name}")
    validate_peft_adapter_config(tmp_path / "pr")


def test_peft_validation_rejects_unsafe_hf_and_local_symlinks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outside, outside_dir = tmp_path / "outside.json", tmp_path / "outside_dir"
    outside.write_text('{"type": "smolvla"}', encoding="utf-8")
    outside_dir.mkdir()
    (outside_dir / "cfg").write_text('{"type": "smolvla"}', encoding="utf-8")

    def _reject(base_arg: str) -> None:
        _write_peft_checkpoint(tmp_path / "peft", base_model=base_arg)
        with pytest.raises(ValueError):
            validate_peft_adapter_config(tmp_path / "peft")

    hub = tmp_path / "hub"
    _make_hf_snapshot(hub, "models--other--repo")
    repo, blobs, snap = _make_hf_snapshot(hub)
    (hub / "outside.json").write_text('{"type": "smolvla"}', encoding="utf-8")
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text('{"type": "smolvla"}', encoding="utf-8")
    (tmp_path / "relay.json").symlink_to(blobs / "cfg")
    (blobs / "relay").symlink_to(Path("cfg"))
    for target, exists in (
        (Path("../../../outside.json"), True),
        (Path("/etc/passwd") if Path("/etc/passwd").is_file() else outside, True),
        (Path("../../refs/main"), True),
        (Path("../../blobs/missing"), False),
        (Path("../../../models--other--repo/blobs/cfg"), True),
        (tmp_path / "relay.json", True),
        (Path("../../blobs/relay"), True),
    ):
        (snap / "config.json").unlink(missing_ok=True)
        (snap / "config.json").symlink_to(target)
        assert not exists or (snap / "config.json").resolve(strict=True).is_file()
        _reject(str(snap))
    (snap / "config.json").unlink()
    (snap / "config.json").symlink_to(Path("../../blobs/cfg"))
    (snap / "model.safetensors").symlink_to(outside)
    _reject(str(snap))

    for subdir, link_target in (("snapshots", tmp_path / "real_snaps"), ("blobs", outside_dir)):
        sr, sb, ss = _make_hf_snapshot(tmp_path / f"spoof_{subdir}")
        shutil.rmtree(sr / subdir)
        (tmp_path / "real_snaps" / ss.name).mkdir(parents=True, exist_ok=True)
        (sr / subdir).symlink_to(link_target, target_is_directory=True)
        (ss / "config.json").symlink_to((sb / "cfg") if subdir == "snapshots" else Path("../../blobs/cfg"))
        assert (ss / "config.json").resolve(strict=True).is_file()
        _reject(str(ss))

    for sub, arg in (
        (tmp_path / "non_hf", str(tmp_path / "non_hf")),
        (tmp_path / "sh" / "snapshots" / "evil", "snapshots/evil"),
    ):
        sub.mkdir(parents=True)
        (sub / "config.json").symlink_to(outside)
        if arg.startswith("snapshots/"):
            monkeypatch.chdir(tmp_path / "sh")
        _reject(arg)

    extra_dir = tmp_path / "non_hf_extra"
    extra_dir.mkdir()
    (extra_dir / "config.json").write_text('{"type": "smolvla"}', encoding="utf-8")
    (extra_dir / "model.safetensors").write_bytes(b"w")
    (extra_dir / "extra.safetensors").symlink_to(outside)
    _reject(str(extra_dir))


def test_native_manifest_populates_features_and_effective_chunk_size(tmp_path: Path) -> None:
    def _export_cfg(name: str, cfg: dict[str, Any]) -> dict[str, Any]:
        d = tmp_path / name / "pretrained_model"
        _write_native_checkpoint(d, policy=str(cfg["type"]))
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        return json.loads((LeRobotEngine.export(d, tmp_path / f"pkg_{name}") / "manifest.json").read_text("utf-8"))

    act_m = _export_cfg(
        "act",
        {
            "type": "act",
            "n_obs_steps": 1,
            "chunk_size": 100,
            "n_action_steps": 50,
            "input_features": {
                "observation.image": {"type": "VISUAL", "shape": [3, 96, 96]},
                "observation.state": {"type": "STATE", "shape": [2]},
            },
            "output_features": {"action": {"type": "ACTION", "shape": [2]}},
        },
    )
    assert [f["init_args"] for f in act_m["model"]["input_features"]] == [
        {"ftype": "VISUAL", "shape": [3, 96, 96], "name": "images", "dtype": "float32"},
        {"ftype": "STATE", "shape": [2], "name": "state", "dtype": "float32"},
    ]
    assert act_m["model"]["output_features"][0]["init_args"]["shape"] == [50, 2]
    assert "chunk_size" not in act_m["model"]

    # Multi-camera preserves declared training camera order.
    vla_m = _export_cfg(
        "vla",
        {
            "type": "smolvla",
            "n_obs_steps": 1,
            "chunk_size": 50,
            "n_action_steps": 25,
            "input_features": {
                "observation.images.zebra": {"type": "VISUAL", "shape": [3, 64, 64]},
                "observation.images.alpha": {"type": "VISUAL", "shape": [3, 64, 64]},
                "observation.state": {"type": "STATE", "shape": [8]},
            },
            "output_features": {"action": {"type": "ACTION", "shape": [7]}},
        },
    )
    assert [f["init_args"]["name"] for f in vla_m["model"]["input_features"]] == [
        "images.zebra",
        "images.alpha",
        "state",
    ]
    assert vla_m["model"]["output_features"][0]["init_args"]["shape"] == [25, 7]

    # Temporal-ensemble, history (n_obs_steps > 1), and 1-step policies declare [1, action_dim].
    base_io = {
        "input_features": {"observation.state": {"type": "STATE", "shape": [2]}},
        "output_features": {"action": {"type": "ACTION", "shape": [2]}},
    }
    for name, overrides in (
        (
            "te",
            {"type": "act", "n_obs_steps": 1, "chunk_size": 100, "n_action_steps": 1, "temporal_ensemble_coeff": 0.01},
        ),
        ("hist", {"type": "diffusion", "n_obs_steps": 2, "horizon": 16, "n_action_steps": 8}),
        ("diff1", {"type": "diffusion", "n_obs_steps": 1, "horizon": 8, "n_action_steps": 4}),
        ("one", {"type": "tdmpc", "n_obs_steps": 1, "n_action_steps": 1}),
    ):
        assert _export_cfg(name, {**overrides, **base_io})["model"]["output_features"][0]["init_args"]["shape"] == [
            1,
            2,
        ]

    # Empty-camera placeholders are excluded; postprocessors adjust ACTION width and 3D chunking.
    xvla_dir = tmp_path / "xvla" / "pretrained_model"
    _write_native_checkpoint(xvla_dir, policy="xvla")
    (xvla_dir / "config.json").write_text(
        json.dumps({
            "type": "xvla",
            "n_obs_steps": 1,
            "chunk_size": 8,
            "n_action_steps": 8,
            "empty_cameras": 1,
            "input_features": {
                "observation.images.top": {"type": "VISUAL", "shape": [3, 64, 64]},
                "observation.images.empty_camera_0": {"type": "VISUAL", "shape": [3, 64, 64]},
                "observation.state": {"type": "STATE", "shape": [7]},
            },
            "output_features": {"action": {"type": "ACTION", "shape": [10]}},
        }),
        encoding="utf-8",
    )
    (xvla_dir / "policy_postprocessor.json").write_text(
        json.dumps({
            "steps": [{"registry_name": "xvla_rotation_6d_to_axis_angle", "config": {"expected_action_dim": 10}}]
        }),
        encoding="utf-8",
    )
    xvla_m = json.loads((LeRobotEngine.export(xvla_dir, tmp_path / "pkg_xvla") / "manifest.json").read_text("utf-8"))
    assert [f["init_args"]["name"] for f in xvla_m["model"]["input_features"]] == ["images.top", "state"]
    assert xvla_m["model"]["output_features"][0]["init_args"]["shape"] == [1, 7]

    for policy, step, shape in (
        ("evo1", {"registry_name": "evo1_action_processor", "config": {"action_dim": 7}}, 7),
        ("wall_oss_05", {"registry_name": "wall_oss_05_crop_action", "config": {"action_dim": 6}}, 6),
        ("g05", {"registry_name": "g05_inverse_action_projection", "config": {"action_slots": [0, 1, 2, 6]}}, 4),
    ):
        d = tmp_path / policy / "pretrained_model"
        _write_native_checkpoint(d, policy=policy)
        (d / "config.json").write_text(
            json.dumps({
                "type": policy,
                "n_obs_steps": 1,
                "chunk_size": 4,
                "n_action_steps": 4,
                **base_io,
                "output_features": {"action": {"type": "ACTION", "shape": [24]}},
            }),
            encoding="utf-8",
        )
        (d / "policy_postprocessor.json").write_text(json.dumps({"steps": [step]}), encoding="utf-8")
        m = json.loads((LeRobotEngine.export(d, tmp_path / f"pkg_{policy}") / "manifest.json").read_text("utf-8"))
        assert m["model"]["output_features"][0]["init_args"]["shape"] == [4, shape]


def test_packaging_stays_free_of_torch_lerobot_and_training_modules(tmp_path: Path) -> None:
    import numpy as np
    from safetensors.numpy import save_file as save_safetensors

    native_dir = tmp_path / "native" / "pretrained_model"
    _write_native_checkpoint(native_dir, policy="act")
    cfg = {
        "type": "act",
        "n_obs_steps": 1,
        "chunk_size": 10,
        "n_action_steps": 4,
        "input_features": {
            "observation.image": {"type": "VISUAL", "shape": [3, 32, 32]},
            "observation.state": {"type": "STATE", "shape": [2]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [2]}},
    }
    (native_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    exp = {
        "format_version": 1,
        "backend": "openvino",
        "runtime": "openvino",
        "runtime_imports": ["openvino"],
        "programs": {},
        "runs": [],
        "action_scale": [1.0, 1.0],
        "tolerance": 1e-4,
        "test_case": "test.safetensors",
    }
    (bundle_dir / "export.json").write_text(json.dumps(exp), encoding="utf-8")
    tensors: dict[str, np.ndarray] = {
        "observation.image": np.zeros((32, 32, 3), dtype=np.uint8),
        "observation.state": np.zeros((2,), dtype=np.float32),
        "action": np.zeros((4, 2), dtype=np.float32),
    }
    save_safetensors(tensors, str(bundle_dir / "test.safetensors"))
    script = (
        "import sys; from pathlib import Path; "
        "from physicalai_lerobot_policy_plugin.engine.packaging import "
        "package_lerobot_checkpoint, package_lerobot_bundle; "
        f"package_lerobot_checkpoint(Path({str(native_dir)!r}), Path({str(tmp_path / 'out_n')!r})); "
        f"package_lerobot_bundle(Path({str(bundle_dir)!r}), Path({str(tmp_path / 'out_b')!r}), "
        "policy_name='act', export_backend='openvino'); "
        "forbidden = ('torch', 'lerobot', 'lightning', 'physicalai.policies', 'physicalai.train'); "
        "bad = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)]; "
        "assert not bad, bad"
    )
    res = subprocess.run([sys.executable, "-P", "-c", script], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr + res.stdout


def test_native_vla_manifest_populates_language_feature_from_preprocessor_and_config(tmp_path: Path) -> None:
    from physicalai.benchmark.performance.input_sources import RandomInputSource
    from physicalai.inference.component_factory import instantiate_component
    from physicalai.inference.data.features import InferenceFeature
    from physicalai.inference.manifest import Manifest

    base_io = {
        "input_features": {
            "observation.images.image": {"type": "VISUAL", "shape": [3, 64, 64]},
            "observation.state": {"type": "STATE", "shape": [8]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [7]}},
    }

    def _export_native(
        name: str, cfg: dict[str, Any], pre_steps: list[dict[str, object]]
    ) -> tuple[Path, dict[str, Any]]:
        d = tmp_path / name / "pretrained_model"
        _write_native_checkpoint(d, policy=str(cfg["type"]))
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (d / "policy_preprocessor.json").write_text(json.dumps({"name": "pre", "steps": pre_steps}), encoding="utf-8")
        pkg = LeRobotEngine.export(d, tmp_path / f"pkg_{name}")
        return pkg, json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))

    # SmolVLA-style preprocessor (tokenizer_processor + smolvla_new_line_processor) + VLM config keys -> single LANGUAGE.
    smol_pkg, smol_m = _export_native(
        "smolvla",
        {
            "type": "smolvla",
            "n_obs_steps": 1,
            "chunk_size": 50,
            "n_action_steps": 25,
            "vlm_model_name": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
            "tokenizer_max_length": 48,
            **base_io,
        },
        [
            {"registry_name": "smolvla_new_line_processor", "config": {}},
            {"registry_name": "tokenizer_processor", "config": {"task_key": "task", "max_length": 48}},
        ],
    )
    assert [f["init_args"] for f in smol_m["model"]["input_features"]] == [
        {"ftype": "VISUAL", "shape": [3, 64, 64], "name": "images.image", "dtype": "float32"},
        {"ftype": "STATE", "shape": [8], "name": "state", "dtype": "float32"},
        {"ftype": "LANGUAGE", "shape": [], "name": "task", "dtype": "string"},
    ]
    assert smol_m["model"]["output_features"][0]["init_args"]["shape"] == [25, 7]

    # Runtime's RandomInputSource consumes the manifest features directly and yields a string task prompt.
    manifest = Manifest.load(smol_pkg / "manifest.json")
    features = [instantiate_component(InferenceFeature, spec) for spec in manifest.model.input_features]
    sample = next(iter(RandomInputSource(features, seed=0, num_samples=1)))
    assert isinstance(sample["task"], list) and len(sample["task"]) == 1 and isinstance(sample["task"][0], str)
    assert sample["state"].shape == (1, 8)
    assert sample["images.image"].shape == (1, 3, 64, 64)

    # Pi0.5-style checkpoint (class-path step + empty_camera_0 excluded) emits LANGUAGE without empty cameras.
    _, pi05_m = _export_native(
        "pi05",
        {
            "type": "pi05",
            "n_obs_steps": 1,
            "chunk_size": 50,
            "n_action_steps": 50,
            "empty_cameras": 1,
            "input_features": {
                **base_io["input_features"],
                "observation.images.empty_camera_0": {"type": "VISUAL", "shape": [3, 64, 64]},
            },
            "output_features": base_io["output_features"],
        },
        [
            {"registry_name": "pi05_prepare_state_tokenizer_processor_step", "config": {}},
            {"class": "lerobot.processor.tokenizer_processor.TokenizerProcessorStep", "config": {"task_key": "task"}},
        ],
    )
    assert [f["init_args"]["name"] for f in pi05_m["model"]["input_features"]] == ["images.image", "state", "task"]
    assert pi05_m["model"]["input_features"][-1]["init_args"] == {
        "ftype": "LANGUAGE",
        "shape": [],
        "name": "task",
        "dtype": "string",
    }

    # Model-side language config keys (evo1, fastwam, flux3), custom task_key step, and explicit LANGUAGE input_feature.
    for case_name, cfg_extra, steps in (
        ("evo1_cfg", {"type": "evo1", "task_field": "task"}, []),
        ("fastwam_cfg", {"type": "fastwam", "prompt_template": "Do {task}"}, []),
        ("flux3_cfg", {"type": "flux3", "text_encoder_id": "org/text"}, []),
        ("custom_task_key", {"type": "xvla"}, [{"registry_name": "custom_prompt", "config": {"task_key": "task"}}]),
        (
            "explicit_lang",
            {
                "type": "smolvla",
                "vlm_model_name": "org/vlm",
                "input_features": {**base_io["input_features"], "task": {"type": "LANGUAGE", "shape": []}},
            },
            [{"registry_name": "tokenizer_processor", "config": {"task_key": "task"}}],
        ),
    ):
        cfg = {"n_obs_steps": 1, "chunk_size": 8, "n_action_steps": 8, **base_io, **cfg_extra}
        _, m = _export_native(case_name, cfg, steps)
        lang_feats = [f["init_args"] for f in m["model"]["input_features"] if f["init_args"]["ftype"] == "LANGUAGE"]
        assert lang_feats == [{"ftype": "LANGUAGE", "shape": [], "name": "task", "dtype": "string"}], case_name

    # Non-VLA checkpoints stay free of spurious LANGUAGE features, and disabled fastwam text encoder does not emit one.
    for non_vla, extra in (
        ("act_plain", {"type": "act"}),
        ("diff_plain", {"type": "diffusion"}),
        (
            "fastwam_no_text",
            {
                "type": "fastwam",
                "load_text_encoder": False,
                "text_encoder_device": "cpu",
                "prompt_template": "Do {task}",
            },
        ),
    ):
        _, m = _export_native(non_vla, {"n_obs_steps": 1, "chunk_size": 4, "n_action_steps": 4, **base_io, **extra}, [])
        assert not any(f["init_args"]["ftype"] == "LANGUAGE" for f in m["model"]["input_features"]), non_vla

    # Packaging a native VLA checkpoint stays torch/lerobot-free in a clean python -P subprocess.
    vla_src = tmp_path / "smolvla" / "pretrained_model"
    script = (
        "import json, sys; from pathlib import Path; "
        "from physicalai_lerobot_policy_plugin.engine.packaging import package_lerobot_checkpoint; "
        f"out = package_lerobot_checkpoint(Path({str(vla_src)!r}), Path({str(tmp_path / 'out_vla_sub')!r})); "
        "m = json.loads((out / 'manifest.json').read_text(encoding='utf-8')); "
        "assert any(f['init_args']['ftype'] == 'LANGUAGE' and f['init_args']['name'] == 'task' "
        "for f in m['model']['input_features']); "
        "forbidden = ('torch', 'lerobot', 'lightning', 'physicalai.policies', 'physicalai.train'); "
        "bad = [k for k in sys.modules if any(k == f or k.startswith(f + '.') for f in forbidden)]; "
        "assert not bad, bad"
    )
    res = subprocess.run([sys.executable, "-P", "-c", script], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr + res.stdout
