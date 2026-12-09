# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Handing runs to RLinf and importing its results, with tiny real safetensors checkpoints."""

import json
from pathlib import Path

import pytest

from physicalai_starvla_policy_plugin import envs as environments
from physicalai_starvla_policy_plugin import rlinf
from physicalai_starvla_policy_plugin.runtime.descriptor import ARTIFACT, RUN_INFO, IoSpec
from physicalai_starvla_policy_plugin.runtime.native import load_descriptor

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")


@pytest.fixture
def run(tmp_path: Path, backbone: Path, io: IoSpec) -> Path:
    """A plugin run of QwenOFT on Qwen3-VL: bf16 VLM weights and an fp32 head, as StarVLA saves them.

    Returns:
        The run directory.
    """
    root = tmp_path / "run"
    (root / "final_model").mkdir(parents=True)
    weights = {
        "qwen_vl_interface.model.embed.weight": torch.arange(6, dtype=torch.bfloat16).reshape(3, 2),
        "qwen_vl_interface.model.lm_head.weight": torch.arange(6, dtype=torch.bfloat16).reshape(3, 2),
        "action_model.proj.weight": torch.full((2, 2), 0.1),
    }
    safetensors_torch.save_file(weights, str(root / "final_model" / "model.safetensors"))
    (root / "config.yaml").write_text("framework:\n  name: QwenOFT\n")
    (root / "dataset_statistics.json").write_text('{"franka": {}}')
    (root / "io.json").write_text(json.dumps({"cameras": io.cameras, "state": io.state, "action": io.action}))
    record = {"environment": environments.QWENGR00T.provenance(), "backbone_path": str(backbone)}
    record["unnorm_key"] = "franka"
    (root / RUN_INFO).write_text(json.dumps(record))
    return root


def test_a_run_is_handed_to_rlinf_in_starvlas_layout(run: Path, tmp_path: Path) -> None:
    checkpoint = rlinf.export_for_rlinf(run, tmp_path / "rlinf")

    # StarVLA's loader reads config.yaml and dataset_statistics.json next to checkpoints/.
    assert checkpoint == tmp_path / "rlinf" / "checkpoints" / "steps_0_model.safetensors"
    assert (checkpoint.parents[1] / "config.yaml").read_text() == (run / "config.yaml").read_text()
    assert (checkpoint.parents[1] / "dataset_statistics.json").is_file()
    assert checkpoint.read_bytes() == (run / "final_model" / "model.safetensors").read_bytes()
    with pytest.raises(FileExistsError):
        rlinf.export_for_rlinf(run, tmp_path / "rlinf")


@pytest.mark.parametrize(
    ("config", "backbone_path", "match"),
    [
        ("framework:\n  name: QwenFast\n", "/m/Qwen3-VL-4B-Instruct-Action", "this run is QwenFast"),
        ("framework:\n  name: QwenOFT\n", "/m/Qwen3.5-0.8B", "on qwen3_5"),
        ("framework:\n  name: CosmoPredict2GR00T\n", "/m/Cosmos-Predict2-2B", "CosmoPredict2GR00T on cosmos_predict2"),
    ],
)
def test_runs_rlinf_cannot_run_are_refused(
    run: Path,
    tmp_path: Path,
    config: str,
    backbone_path: str,
    match: str,
) -> None:
    (run / "config.yaml").write_text(config)
    record = json.loads((run / RUN_INFO).read_text())
    (run / RUN_INFO).write_text(json.dumps({**record, "backbone_path": backbone_path}))

    with pytest.raises(ValueError, match=match):
        rlinf.export_for_rlinf(run, tmp_path / "rlinf")


def _rlinf_policy(run: Path, path: Path, *, extra: dict | None = None) -> Path:
    """RLinf's trained policy as safetensors: the StarVLA weights under its prefix in bf16, plus its own.

    Returns:
        The safetensors file.
    """
    base = safetensors_torch.load_file(str(run / "final_model" / "model.safetensors"))
    state = {f"starvla_model.{key}": (value.float() * 2).to(torch.bfloat16) for key, value in base.items()}
    state["actor_logstd"] = torch.zeros(7)
    state["value_head.weight"] = torch.zeros(1, 2)
    state.update(extra or {})
    safetensors_torch.save_file(state, str(path))
    return path


def test_rlinfs_policy_becomes_a_run_that_exports(run: Path, tmp_path: Path) -> None:
    trained = _rlinf_policy(run, tmp_path / "rl.safetensors")

    output = rlinf.import_from_rlinf(trained, run, tmp_path / "rl-run")

    weights = safetensors_torch.load_file(str(output / "final_model" / "model.safetensors"))
    assert set(weights) == {
        "qwen_vl_interface.model.embed.weight",
        "qwen_vl_interface.model.lm_head.weight",
        "action_model.proj.weight",
    }
    head = weights["action_model.proj.weight"]
    assert head.dtype == torch.float32  # The starting run's dtype, holding RLinf's bf16 value.
    assert torch.equal(head, torch.full((2, 2), 0.2).to(torch.bfloat16).float())
    record = json.loads((output / RUN_INFO).read_text())
    assert record["post_training"]["framework"] == "rlinf"
    assert len(record["post_training"]["weights_sha256"]) == 64
    assert record["environment"] == environments.QWENGR00T.provenance()

    from physicalai.engine import Engine, Run  # ruff: ignore[import-outside-top-level]

    package = Engine.get("starvla").export(
        Run("starvla", output, output / "final_model" / "model.safetensors"),
        tmp_path / "pkg",
    )
    assert load_descriptor(package / ARTIFACT)["policy"] == "QwenOFT"


def test_a_bare_starvla_state_dict_is_accepted(run: Path, tmp_path: Path) -> None:
    bare = tmp_path / "bare.safetensors"
    bare.write_bytes((run / "final_model" / "model.safetensors").read_bytes())

    output = rlinf.import_from_rlinf(bare, run, tmp_path / "bare-run")

    assert (output / "final_model" / "model.safetensors").read_bytes() == bare.read_bytes()


def test_weights_that_do_not_match_the_starting_run_are_refused(run: Path, tmp_path: Path) -> None:
    extra = _rlinf_policy(run, tmp_path / "extra.safetensors", extra={"starvla_model.new.weight": torch.ones(1)})
    with pytest.raises(ValueError, match="1 unexpected"):
        rlinf.import_from_rlinf(extra, run, tmp_path / "a")
    wider = {"starvla_model.action_model.proj.weight": torch.ones(3, 2)}
    reshaped = _rlinf_policy(run, tmp_path / "shape.safetensors", extra=wider)
    with pytest.raises(ValueError, match="changed shape"):
        rlinf.import_from_rlinf(reshaped, run, tmp_path / "b")


def test_pickled_checkpoints_are_refused_unread(run: Path, tmp_path: Path) -> None:
    pickled = tmp_path / "rl.pt"
    pickled.write_bytes(b"not read")

    with pytest.raises(ValueError, match="safetensors only"):
        rlinf.import_from_rlinf(pickled, run, tmp_path / "pt-run")
    assert not (tmp_path / "pt-run").exists()


FLAG = "framework.action_model.diffusion_model_cfg.use_canonical_forward=false"


def test_overrides_reach_rlinfs_config_and_the_imported_run(run: Path, tmp_path: Path) -> None:
    """RLinf trains the model the override builds; the imported run keeps building it."""
    import yaml  # ruff: ignore[import-outside-top-level]
    from physicalai.engine import Engine, Run  # ruff: ignore[import-outside-top-level]

    (run / "config.full.yaml").write_text((run / "config.yaml").read_text())
    trained_config = (run / "config.yaml").read_text()

    start = rlinf.export_for_rlinf(run, tmp_path / "rlinf", overrides=[FLAG])

    def flag(config: Path) -> object:
        return yaml.safe_load(config.read_text(encoding="utf-8"))["framework"]["action_model"]["diffusion_model_cfg"][
            "use_canonical_forward"
        ]

    assert flag(start.parents[1] / "config.yaml") is False
    assert (run / "config.yaml").read_text() == trained_config
    output = rlinf.import_from_rlinf(
        _rlinf_policy(run, tmp_path / "rl.safetensors"),
        run,
        tmp_path / "rl-run",
        overrides=[FLAG],
    )
    assert flag(output / "config.yaml") is False
    assert flag(output / "config.full.yaml") is False
    assert json.loads((output / RUN_INFO).read_text())["post_training"]["config_overrides"] == [FLAG]
    # Exporting the imported run builds the same model without repeating the override.
    package = Engine.get("starvla").export(
        Run("starvla", output, output / "final_model" / "model.safetensors"),
        tmp_path / "pkg",
    )
    assert flag(package / ARTIFACT / "model" / "config.yaml") is False
    assert "config_overrides" not in load_descriptor(package / ARTIFACT)


def test_overrides_of_settings_the_runs_are_built_from_are_refused(run: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"framework\.name"):
        rlinf.export_for_rlinf(run, tmp_path / "rlinf", overrides=["framework.name=QwenPI"])
    assert not (tmp_path / "rlinf").exists()
    trained = _rlinf_policy(run, tmp_path / "rl.safetensors")
    with pytest.raises(ValueError, match="include_state"):
        rlinf.import_from_rlinf(trained, run, tmp_path / "rl-run", overrides=["datasets.vla_data.include_state=true"])
    assert not (tmp_path / "rl-run").exists()


def test_the_command_line_takes_repeated_overrides(run: Path, tmp_path: Path) -> None:
    import yaml  # ruff: ignore[import-outside-top-level]

    rlinf.main(["export", str(run), str(tmp_path / "rlinf"), "--override", FLAG, "--override", "trainer.steps=3"])

    config = yaml.safe_load((tmp_path / "rlinf" / "config.yaml").read_text())
    assert config["framework"]["action_model"]["diffusion_model_cfg"]["use_canonical_forward"] is False
    assert config["trainer"]["steps"] == 3


def test_rlinf_export_and_import_clean_up_on_error_so_retries_succeed(
    run: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Export fails mid-staging when dataset_statistics.json is missing; no partial output or temp dir remains.
    stats_path = run / "dataset_statistics.json"
    saved_stats = stats_path.read_text()
    stats_path.unlink()
    export_out = tmp_path / "rlinf-export"
    with pytest.raises(FileNotFoundError):
        rlinf.export_for_rlinf(run, export_out)
    assert not export_out.exists()
    assert not list(tmp_path.glob(".rlinf-export.*"))

    # Restoring the missing file lets the retry succeed without FileExistsError.
    stats_path.write_text(saved_stats)
    assert rlinf.export_for_rlinf(run, export_out).is_file()

    # Import fails mid-staging when copy_config raises; no partial output or temp dir remains.
    trained = _rlinf_policy(run, tmp_path / "rl.safetensors")
    import_out = tmp_path / "rlinf-import"

    def fail_copy(*_args: object, **_kwargs: object) -> None:
        msg = "simulated write failure"
        raise OSError(msg)

    monkeypatch.setattr(rlinf, "copy_config", fail_copy)
    with pytest.raises(OSError, match="simulated write failure"):
        rlinf.import_from_rlinf(trained, run, import_out)
    assert not import_out.exists()
    assert not list(tmp_path.glob(".rlinf-import.*"))

    monkeypatch.undo()
    assert (rlinf.import_from_rlinf(trained, run, import_out) / "final_model" / "model.safetensors").is_file()
