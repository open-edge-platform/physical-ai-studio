# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for engine registration, settings, training, CLI, and export wiring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from physicalai.engine import Engine, Run, TrainingEngine

from physicalai_gr00t_policy_plugin import engine, envs
from physicalai_gr00t_policy_plugin.engine import Gr00tEngine
from physicalai_gr00t_policy_plugin.engine.config import Gr00tTrainConfig
from test_package import LIBERO_MODALITY


def test_engine_is_discovered_as_a_training_engine_with_the_openvino_enablement() -> None:
    assert Engine.get("gr00t") is Gr00tEngine
    assert issubclass(Gr00tEngine, TrainingEngine)
    assert Gr00tEngine.policies() == ["gr00t_n1d7"]
    capabilities = Gr00tEngine.capabilities("gr00t_n1d7")
    assert capabilities.training_accelerators == ("cuda",)
    assert capabilities.export_formats == ("native", "openvino")
    assert capabilities.enablements == ("robotics-ai-suite-openvino",)


def test_config_renders_native_flags() -> None:
    config = Gr00tTrainConfig(
        dataset_path="/data/libero",
        output_dir="/runs/a",
        embodiment_tag="LIBERO_PANDA",
        max_steps=5,
        save_only_model=True,
        backbone_source="Qwen/Qwen3-VL-2B-Instruct",
        extra_args=("--warmup-ratio", "0.1"),
    )
    argv = config.to_argv()
    assert argv[:6] == ["--dataset-path", "/data/libero", "--output-dir", "/runs/a", "--embodiment-tag", "LIBERO_PANDA"]
    assert "--save-only-model" in argv
    assert "--no-tune-llm" in argv
    assert "--tune-projector" in argv
    assert "--modality-config-path" not in argv
    assert "--backbone-source" not in " ".join(argv)
    assert argv[-2:] == ["--warmup-ratio", "0.1"]


def test_settings_schema_and_studio_paths() -> None:
    schema = Gr00tEngine.config_schema("gr00t_n1d7")
    assert set(schema["required"]) == {"dataset_path", "output_dir", "embodiment_tag"}
    assert schema["properties"]["max_steps"]["type"] == "integer"
    assert schema["properties"]["max_steps"]["default"] == 10000
    assert schema["properties"]["modality_config_path"]["anyOf"] == [{"type": "string"}, {"type": "null"}]
    assert schema["properties"]["extra_args"]["type"] == "array"
    config = Gr00tTrainConfig.from_settings(
        {"embodiment_tag": "LIBERO_PANDA", "max_steps": 3},
        dataset=Path("/d"),
        output_dir=Path("/o"),
    )
    assert (config.dataset_path, config.output_dir, config.max_steps) == ("/d", "/o", 3)
    with pytest.raises(ValueError, match="Unknown GR00T settings"):
        Gr00tTrainConfig.from_settings({"embodiment_tag": "x", "lr": 1}, dataset=Path("/d"), output_dir=Path("/o"))
    for bad_args in (
        ("--output-dir", "/elsewhere"),
        ("--output-dir=/elsewhere",),
        ("--dataset-path", "/other"),
        ("--dataset-path=/other",),
    ):
        with pytest.raises(ValueError, match="Studio-owned flag"):
            Gr00tTrainConfig.from_settings(
                {"embodiment_tag": "LIBERO_PANDA", "extra_args": bad_args},
                dataset=Path("/d"),
                output_dir=Path("/o"),
            )
    with pytest.raises(ValueError, match="Unknown gr00t policy"):
        Gr00tEngine.config_schema("act")


def test_training_runs_the_native_worker_through_core_and_records_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    checkpoint = tmp_path / "run"
    checkpoint.mkdir()
    (checkpoint / "physicalai_run.json").write_text('{"embodiment_tag": "libero_sim"}', encoding="utf-8")
    calls: list[dict[str, Any]] = []

    def fake_run_worker(env: object, entrypoint: object, **kwargs: Any) -> Run:  # ruff: ignore[any-type]
        calls.append({"env": env, "entrypoint": entrypoint, **kwargs})
        return Run(framework="gr00t", output_dir=checkpoint, checkpoint=checkpoint)

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(engine, "run_worker", fake_run_worker)
    run = Gr00tEngine(device="cuda:1").train(
        Gr00tTrainConfig(
            dataset_path="/d",
            output_dir=str(checkpoint),
            embodiment_tag="LIBERO_PANDA",
            backbone_source="Qwen/Qwen3-VL-2B-Instruct",
        ),
    )

    assert run.checkpoint == checkpoint
    assert calls[0]["env"] is engine.NATIVE
    assert calls[0]["entrypoint"] == envs.WORKER_DIR
    assert calls[0]["handler"] == "gr00t_train_worker"
    assert "support_paths" not in calls[0]
    assert calls[0]["kwargs"]["argv"][:6] == [
        "--dataset-path",
        "/d",
        "--output-dir",
        str(checkpoint),
        "--embodiment-tag",
        "LIBERO_PANDA",
    ]
    assert calls[0]["interpreter"] is None
    assert calls[0]["extra_env"] == {
        "CUDA_VISIBLE_DEVICES": "1",
        "PHYSICALAI_GR00T_BACKBONE_SOURCE": "Qwen/Qwen3-VL-2B-Instruct",
    }
    record = json.loads((checkpoint / "physicalai_run.json").read_text(encoding="utf-8"))
    assert record["environment"] == envs.provenance(envs.NATIVE)
    with pytest.raises(ValueError, match="not a CUDA device"):
        Gr00tEngine.run({"embodiment_tag": "x"}, dataset=Path("/d"), output_dir=Path("/o"), device="xpu")


def test_cli_delegates_to_run_cli_with_the_train_worker_handler(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict[str, Any]] = []

    def fake_run_cli(env: object, command: Any, **kwargs: Any) -> int:  # ruff: ignore[any-type]
        seen.append({"env": env, "command": list(command), **kwargs})
        return 3

    monkeypatch.setattr(engine, "run_cli", fake_run_cli)

    assert Gr00tEngine.cli(["--help"]) == 3
    assert seen[0]["env"] is engine.NATIVE
    assert seen[0]["command"] == ["--help"]
    assert seen[0]["entrypoint"] == envs.WORKER_DIR
    assert seen[0]["handler"] == "gr00t_train_worker"
    assert seen[0]["interpreter"] is None
    assert "support_paths" not in seen[0]

    assert Gr00tEngine.cli(["--max-steps", "1"], interpreter="/opt/py") == 3
    assert seen[1]["interpreter"] == "/opt/py"


def test_openvino_export_runs_job_directly_and_packages_its_record(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta" / "modality.json").write_text(json.dumps(LIBERO_MODALITY), encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"model_name": "nvidia/Cosmos-Reason2-2B"}', encoding="utf-8")
    calls: list[dict[str, Any]] = []

    def fake_run_job(env: object, entrypoint: object, method: str, **kwargs: Any) -> dict[str, Any]:  # ruff: ignore[any-type]
        calls.append({"env": env, "entrypoint": entrypoint, "method": method, **kwargs})
        request = kwargs["kwargs"]
        ov_dir = Path(request["output_dir"])
        (ov_dir / "config").mkdir(parents=True)
        (ov_dir / "model_fp16.xml").write_text("<net/>", encoding="utf-8")
        return {
            "output_name": "model_fp16",
            "precision": "fp16",
            "llm_lang_tokens": 64,
            "verification": {"cosine": 1.0},
        }

    monkeypatch.setattr(engine, "run_job", fake_run_job)
    output = Gr00tEngine.export_openvino(
        checkpoint,
        tmp_path / "package",
        dataset_path=dataset,
        embodiment_tag="LIBERO_PANDA",
    )

    artifact = output / "gr00t_n1d7.gr00t"
    descriptor = json.loads((artifact / "package.json").read_text(encoding="utf-8"))
    assert calls[0]["env"] is engine.OPENVINO
    assert calls[0]["entrypoint"] == envs.WORKER_DIR
    assert calls[0]["method"] == "export"
    assert calls[0]["handler"] == "gr00t_export_worker"
    assert "support_paths" not in calls[0]
    assert calls[0]["kwargs"]["embodiment_tag"] == "LIBERO_PANDA"
    assert calls[0]["kwargs"]["dataset_path"] == str(dataset)
    assert descriptor["environment"] == envs.provenance(envs.OPENVINO)
    assert descriptor["export"]["verification"] == {"cosine": 1.0}
    assert descriptor["backbone_source"] == "nvidia/Cosmos-Reason2-2B"
    assert not (artifact / "openvino" / "physicalai_export.json").exists()


def test_export_forwards_backend_options(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def fake_openvino(cls: type, source: Any, output_path: Any, **kwargs: Any) -> Path:  # ruff: ignore[any-type]
        del cls
        seen.append(("openvino", (source, output_path), kwargs))
        return Path(output_path)

    def fake_native(cls: type, source: Any, output_path: Any, **kwargs: Any) -> Path:  # ruff: ignore[any-type]
        del cls
        seen.append(("native", (source, output_path), kwargs))
        return Path(output_path)

    monkeypatch.setattr(Gr00tEngine, "export_openvino", classmethod(fake_openvino))
    monkeypatch.setattr(Gr00tEngine, "export_native", classmethod(fake_native))

    ckpt = tmp_path / "ckpt"
    out = tmp_path / "out"
    Gr00tEngine.export(ckpt, out, "openvino", embodiment_tag="LIBERO_PANDA", precision="fp32")
    Gr00tEngine.export(ckpt, out, "native", embodiment_tag="LIBERO_PANDA", dataset_path=tmp_path / "ds")

    assert seen == [
        ("openvino", (ckpt, out), {"embodiment_tag": "LIBERO_PANDA", "precision": "fp32"}),
        ("native", (ckpt, out), {"embodiment_tag": "LIBERO_PANDA", "dataset_path": tmp_path / "ds"}),
    ]


def test_unknown_export_backends_are_rejected() -> None:
    with pytest.raises(ValueError, match="'native' or 'openvino'"):
        Gr00tEngine.export("/runs/a", "/exports/a", backend="onnx")


def test_export_aliases_dataset_cameras_to_processor_video_keys(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    modality = {
        **LIBERO_MODALITY,
        "video": {
            "front": {"original_key": "observation.images.front"},
            "wrist": {"original_key": "observation.images.wrist"},
        },
    }
    (dataset / "meta" / "modality.json").write_text(json.dumps(modality), encoding="utf-8")

    checkpoint = tmp_path / "checkpoint"
    (checkpoint / "processor").mkdir(parents=True)
    (checkpoint / "config.json").write_text('{"model_name": "nvidia/Cosmos-Reason2-2B"}', encoding="utf-8")
    processor_config = {
        "processor_kwargs": {
            "modality_configs": {
                "libero_sim": {"video": {"modality_keys": ["image", "wrist_image"]}},
            },
        },
    }
    (checkpoint / "processor" / "processor_config.json").write_text(json.dumps(processor_config), encoding="utf-8")

    output = Gr00tEngine.export_native(
        checkpoint,
        tmp_path / "package",
        dataset_path=dataset,
        embodiment_tag="libero_sim",
    )
    descriptor = json.loads((output / "gr00t_n1d7.gr00t" / "package.json").read_text(encoding="utf-8"))
    assert descriptor["io"]["cameras"] == {"image": "front", "wrist_image": "wrist"}

    # Mismatched camera counts still fail clearly.
    one_camera = {**modality, "video": {"front": {"original_key": "observation.images.front"}}}
    (dataset / "meta" / "modality.json").write_text(json.dumps(one_camera), encoding="utf-8")
    with pytest.raises(ValueError, match="counts must match"):
        Gr00tEngine.export_native(
            checkpoint,
            tmp_path / "bad_package",
            dataset_path=dataset,
            embodiment_tag="libero_sim",
        )
