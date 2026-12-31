# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for engine registration, settings, training, CLI, and export wiring."""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import os
import subprocess  # ruff: ignore[suspicious-subprocess-import]  # Fixed interpreter and probe script.
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from physicalai.engine import Engine, Run, TrainingEngine

from physicalai_gr00t_policy_plugin import engine, envs
from physicalai_gr00t_policy_plugin.engine import Gr00tEngine, config, finetune_config
from physicalai_gr00t_policy_plugin.engine.config import (
    DEFAULT_BASE_MODEL,
    FinetuneConfig,
    from_settings,
    to_argv,
)
from test_package import LIBERO_MODALITY


def test_engine_is_discovered_as_a_training_engine_with_the_openvino_enablement() -> None:
    assert Engine.get("gr00t") is Gr00tEngine
    assert issubclass(Gr00tEngine, TrainingEngine)
    assert Gr00tEngine.policies() == ["gr00t_n1d7"]
    capabilities = Gr00tEngine.capabilities("gr00t_n1d7")
    assert capabilities.training_accelerators == ("cuda",)
    assert capabilities.export_formats == ("native", "openvino")
    assert capabilities.enablements == ("robotics-ai-suite-openvino",)


_STUDIO_OWNED = {"dataset_path", "output_dir"}

# Every field set away from its default, so a round trip exercises each flag.
_FULL_CONFIG = FinetuneConfig(
    base_model_path="nvidia/GR00T-N1.7-LIBERO",
    dataset_path="/data/libero",
    embodiment_tag="LIBERO_PANDA",
    modality_config_path="so100_config.py",
    tune_llm=True,
    tune_visual=True,
    tune_projector=False,
    tune_diffusion_model=False,
    state_dropout_prob=0.3,
    random_rotation_angle=15,
    color_jitter_params={"brightness": 0.4, "contrast": 0.3, "saturation": 0.2, "hue": 0.1},
    extra_augmentation_config='{"background_noise_transforms": [{"target_mask_values": [0], "p": 0.9}]}',
    global_batch_size=32,
    dataloader_num_workers=4,
    learning_rate=3e-5,
    gradient_accumulation_steps=2,
    output_dir="/runs/a",
    experiment_name="libero-a",
    wandb_project="studio",
    save_steps=500,
    save_total_limit=2,
    num_gpus=2,
    use_wandb=True,
    max_steps=2000,
    weight_decay=0.01,
    warmup_ratio=0.1,
    shard_size=512,
    episode_sampling_rate=0.5,
    num_shards_per_epoch=1000,
    save_only_model=True,
    skip_weight_loading=True,
)


def test_vendored_finetune_config_matches_the_pinned_upstream_commit() -> None:
    vendored = Path(finetune_config.__file__)
    assert envs.UPSTREAM.revision == config.FINETUNE_CONFIG_REVISION
    assert hashlib.sha256(vendored.read_bytes()).hexdigest() == config.FINETUNE_CONFIG_SHA256


def test_to_argv_renders_every_field_as_native_flags() -> None:
    argv = to_argv(_FULL_CONFIG)
    assert argv[:6] == [
        "--base-model-path",
        "nvidia/GR00T-N1.7-LIBERO",
        "--dataset-path",
        "/data/libero",
        "--embodiment-tag",
        "LIBERO_PANDA",
    ]
    for flag in ("--tune-llm", "--no-tune-projector", "--use-wandb", "--save-only-model", "--skip-weight-loading"):
        assert flag in argv
    index = argv.index("--color-jitter-params")
    assert argv[index + 1 : index + 9] == ["brightness", "0.4", "contrast", "0.3", "saturation", "0.2", "hue", "0.1"]
    assert argv[argv.index("--learning-rate") + 1] == "3e-05"
    assert argv[argv.index("--num-shards-per-epoch") + 1] == "1000"
    assert {token for token in argv if token.startswith("--")} == {
        ("--" if value is not False else "--no-") + item.name.replace("_", "-")
        for item in dataclasses.fields(FinetuneConfig)
        if (value := getattr(_FULL_CONFIG, item.name)) is not None
    }


def test_to_argv_omits_none_and_renders_empty_dicts_as_a_bare_flag() -> None:
    argv = to_argv(FinetuneConfig(base_model_path="m", dataset_path="/d", embodiment_tag="e"))
    for flag in ("--modality-config-path", "--random-rotation-angle", "--color-jitter-params", "--experiment-name"):
        assert flag not in argv
    assert "--no-tune-llm" in argv
    assert "--tune-projector" in argv
    assert argv[argv.index("--output-dir") + 1] == "./outputs"

    argv = to_argv(FinetuneConfig(base_model_path="m", dataset_path="/d", embodiment_tag="e", color_jitter_params={}))
    index = argv.index("--color-jitter-params")
    assert argv[index + 1].startswith("--")


def test_settings_schema_is_finetune_config_without_studio_owned_paths() -> None:
    schema = Gr00tEngine.config_schema("gr00t_n1d7")
    names = {item.name for item in dataclasses.fields(FinetuneConfig)}
    assert set(schema["properties"]) == names - _STUDIO_OWNED
    assert schema["required"] == ["embodiment_tag"]
    assert schema["additionalProperties"] is False
    assert schema["title"] == "GR00T N1.7 fine-tuning"
    assert schema["properties"]["base_model_path"]["default"] == DEFAULT_BASE_MODEL
    assert schema["properties"]["max_steps"] == {"default": 10000, "title": "Max Steps", "type": "integer"}
    assert schema["properties"]["modality_config_path"]["anyOf"] == [{"type": "string"}, {"type": "null"}]
    assert schema["properties"]["color_jitter_params"]["anyOf"][0] == {
        "additionalProperties": {"type": "number"},
        "type": "object",
    }
    with pytest.raises(ValueError, match="Unknown gr00t policy"):
        Gr00tEngine.config_schema("act")


def test_from_settings_accepts_every_finetune_field_and_owns_paths() -> None:
    settings = {
        "embodiment_tag": "LIBERO_PANDA",
        "max_steps": 3,
        "weight_decay": 0.01,
        "warmup_ratio": 0.1,
        "gradient_accumulation_steps": 4,
        "color_jitter_params": {"brightness": 0.4},
        "state_dropout_prob": 0.0,
        "experiment_name": "a",
    }
    built = from_settings(settings, dataset=Path("/d"), output_dir=Path("/o"))
    assert isinstance(built, FinetuneConfig)
    assert (built.dataset_path, built.output_dir, built.base_model_path) == ("/d", "/o", DEFAULT_BASE_MODEL)
    assert (built.max_steps, built.weight_decay, built.warmup_ratio) == (3, 0.01, 0.1)
    assert built.gradient_accumulation_steps == 4
    assert built.color_jitter_params == {"brightness": 0.4}
    custom = from_settings(
        {"embodiment_tag": "x", "base_model_path": "nvidia/GR00T-N1.7-LIBERO"},
        dataset=Path("/d"),
        output_dir=Path("/o"),
    )
    assert custom.base_model_path == "nvidia/GR00T-N1.7-LIBERO"

    with pytest.raises(ValueError, match="Unknown GR00T settings: extra_args, lr"):
        from_settings({"embodiment_tag": "x", "lr": 1, "extra_args": []}, dataset=Path("/d"), output_dir=Path("/o"))
    for owned in _STUDIO_OWNED:
        with pytest.raises(ValueError, match="Studio-owned"):
            from_settings({"embodiment_tag": "x", owned: "/elsewhere"}, dataset=Path("/d"), output_dir=Path("/o"))
    for name in ("/elsewhere/x", "../other-run", "a/b", ".", ".."):
        with pytest.raises(ValueError, match="plain folder name"):
            from_settings({"embodiment_tag": "x", "experiment_name": name}, dataset=Path("/d"), output_dir=Path("/o"))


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
    run = Gr00tEngine(device="cuda:1", backbone_source="Qwen/Qwen3-VL-2B-Instruct").train(
        FinetuneConfig(
            base_model_path=DEFAULT_BASE_MODEL,
            dataset_path="/d",
            output_dir=str(checkpoint),
            embodiment_tag="LIBERO_PANDA",
        ),
    )

    assert run.checkpoint == checkpoint
    assert calls[0]["env"] is engine.NATIVE
    assert calls[0]["entrypoint"] == envs.WORKER_DIR
    assert calls[0]["handler"] == "gr00t_train_worker"
    assert "support_paths" not in calls[0]
    argv = calls[0]["kwargs"]["argv"]
    assert argv[:6] == [
        "--base-model-path",
        DEFAULT_BASE_MODEL,
        "--dataset-path",
        "/d",
        "--embodiment-tag",
        "LIBERO_PANDA",
    ]
    assert argv[argv.index("--output-dir") + 1] == str(checkpoint)
    assert calls[0]["interpreter"] is None
    assert calls[0]["extra_env"] == {
        "CUDA_VISIBLE_DEVICES": "1",
        "PHYSICALAI_GR00T_BACKBONE_SOURCE": "Qwen/Qwen3-VL-2B-Instruct",
    }
    record = json.loads((checkpoint / "physicalai_run.json").read_text(encoding="utf-8"))
    assert record["environment"] == envs.provenance(envs.NATIVE)
    with pytest.raises(ValueError, match="not a CUDA device"):
        Gr00tEngine.run({"embodiment_tag": "x"}, dataset=Path("/d"), output_dir=Path("/o"), device="xpu")

    Gr00tEngine(device="cuda:0").train(["--max-steps", "1"])
    assert calls[1]["kwargs"]["argv"] == ["--max-steps", "1"]
    assert calls[1]["extra_env"] == {"CUDA_VISIBLE_DEVICES": "0"}


_TYRO_PROBE = """
import dataclasses, json, sys
sys.path.insert(0, sys.argv[1])
import tyro
from gr00t.configs.finetune_config import FinetuneConfig
config = tyro.cli(FinetuneConfig, args=json.loads(sys.argv[2]))
print("PROBE " + json.dumps(dataclasses.asdict(config)))
"""


def _normalized_ast(source: str) -> str:
    # The vendored copy only strips trailing whitespace from upstream's docstrings.
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            node.value = "\n".join(line.rstrip() for line in node.value.split("\n"))
    return ast.dump(tree)


@pytest.mark.skipif(
    not os.environ.get("PHYSICALAI_RUN_GR00T_ENV_TESTS"),
    reason="Set PHYSICALAI_RUN_GR00T_ENV_TESTS=1: prepares the native GR00T environment.",
)
def test_vendored_config_and_argv_round_trip_through_upstream_tyro(tmp_path: Path) -> None:
    prepared = envs.NATIVE.prepare("cuda")
    upstream = Path(prepared.project) / "gr00t" / "configs" / "finetune_config.py"
    vendored = Path(finetune_config.__file__)
    assert _normalized_ast(vendored.read_text(encoding="utf-8")) == _normalized_ast(
        upstream.read_text(encoding="utf-8"),
    )

    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]  # Prepared interpreter, fixed probe.
        [str(prepared.python), "-I", "-c", _TYRO_PROBE, str(prepared.project), json.dumps(to_argv(_FULL_CONFIG))],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
        env={"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", str(tmp_path))},
    )
    lines = [line for line in result.stdout.splitlines() if line.startswith("PROBE ")]
    assert lines, result.stderr[-4000:]
    assert json.loads(lines[-1].removeprefix("PROBE ")) == dataclasses.asdict(_FULL_CONFIG)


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
    assert calls[0]["kwargs"]["dataset_path"] == str(dataset.resolve())
    assert descriptor["environment"] == envs.provenance(envs.OPENVINO)
    assert descriptor["export"]["verification"] == {"cosine": 1.0}
    assert descriptor["backbone_source"] == "nvidia/Cosmos-Reason2-2B"
    assert not (artifact / "openvino" / "physicalai_export.json").exists()


def test_openvino_export_compresses_weights_in_the_nncf_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta" / "modality.json").write_text(json.dumps(LIBERO_MODALITY), encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"model_name": "nvidia/Cosmos-Reason2-2B"}', encoding="utf-8")
    requests: list[tuple[str, str | None]] = []

    def fake_run_job(*_args: object, **kwargs: Any) -> dict[str, Any]:  # ruff: ignore[any-type]
        request = kwargs["kwargs"]
        requests.append((request["precision"], request["nncf_python"]))
        (Path(request["output_dir"]) / "config").mkdir(parents=True)
        return {"precision": "int8" if request["nncf_python"] else request["precision"]}

    def fake_prepare(env: object, accelerator: str) -> SimpleNamespace:
        assert (env, accelerator) == (envs.NNCF, "cpu")
        return SimpleNamespace(python=Path("/nncf/python"))

    monkeypatch.setattr(engine, "run_job", fake_run_job)
    monkeypatch.setattr(engine, "prepare", fake_prepare)
    options = {"dataset_path": dataset, "embodiment_tag": "LIBERO_PANDA"}
    for precision in ("int8", "fp32"):
        output = Gr00tEngine.export_openvino(checkpoint, tmp_path / precision, precision=precision, **options)
        descriptor = json.loads((output / "gr00t_n1d7.gr00t" / "package.json").read_text(encoding="utf-8"))
        assert descriptor["export"]["precision"] == precision
    assert requests == [("fp16", "/nncf/python"), ("fp32", None)]

    with pytest.raises(ValueError, match="fp16, fp32, int8, got 'int4'"):
        Gr00tEngine.export_openvino(checkpoint, tmp_path / "int4", precision="int4", **options)


def test_openvino_export_expands_user_dataset_path_for_worker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta" / "modality.json").write_text(json.dumps(LIBERO_MODALITY), encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"model_name": "nvidia/Cosmos-Reason2-2B"}', encoding="utf-8")
    calls: list[dict[str, Any]] = []

    def fake_run_job(env: object, entrypoint: object, method: str, **kwargs: Any) -> dict[str, Any]:  # ruff: ignore[any-type]
        del env, entrypoint, method
        calls.append(kwargs)
        ov_dir = Path(kwargs["kwargs"]["output_dir"])
        (ov_dir / "config").mkdir(parents=True)
        (ov_dir / "model_fp16.xml").write_text("<net/>", encoding="utf-8")
        return {"output_name": "model_fp16", "precision": "fp16", "llm_lang_tokens": 64}

    monkeypatch.setattr(engine, "run_job", fake_run_job)
    Gr00tEngine.export_openvino(
        checkpoint,
        tmp_path / "package",
        dataset_path="~/dataset",
        embodiment_tag="LIBERO_PANDA",
    )

    assert calls[0]["kwargs"]["dataset_path"] == str(dataset.resolve())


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


def _camera_export(tmp_path: Path) -> tuple[Path, Path]:
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta" / "modality.json").write_text(json.dumps(LIBERO_MODALITY), encoding="utf-8")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"model_name": "nvidia/Cosmos-Reason2-2B"}', encoding="utf-8")
    return checkpoint, dataset


@pytest.mark.parametrize("backend", ["native", "openvino"])
def test_export_renames_dataset_cameras(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, backend: str) -> None:
    checkpoint, dataset = _camera_export(tmp_path)

    def fake_run_job(*_args: object, **kwargs: Any) -> dict[str, Any]:  # ruff: ignore[any-type]
        ov_dir = Path(kwargs["kwargs"]["output_dir"])
        (ov_dir / "config").mkdir(parents=True)
        (ov_dir / "model_fp16.xml").write_text("<net/>", encoding="utf-8")
        return {"precision": "fp16"}

    monkeypatch.setattr(engine, "run_job", fake_run_job)
    output = Gr00tEngine.export(
        checkpoint,
        tmp_path / "package",
        backend,
        dataset_path=dataset,
        embodiment_tag="LIBERO_PANDA",
        cameras={"wrist_image": "image2"},
    )

    descriptor = json.loads((output / "gr00t_n1d7.gr00t" / "package.json").read_text(encoding="utf-8"))
    assert descriptor["io"]["cameras"] == {"image": "image", "wrist_image": "image2"}
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    names = [feature["init_args"]["name"] for feature in manifest["model"]["input_features"]]
    assert names == ["images.image", "images.image2", "state", "task"]


def test_export_can_swap_camera_names(tmp_path: Path) -> None:
    checkpoint, dataset = _camera_export(tmp_path)
    output = Gr00tEngine.export_native(
        checkpoint,
        tmp_path / "package",
        dataset_path=dataset,
        embodiment_tag="LIBERO_PANDA",
        cameras={"image": "wrist_image", "wrist_image": "image"},
    )
    descriptor = json.loads((output / "gr00t_n1d7.gr00t" / "package.json").read_text(encoding="utf-8"))
    assert descriptor["io"]["cameras"] == {"image": "wrist_image", "wrist_image": "image"}


@pytest.mark.parametrize(
    ("cameras", "message"),
    [
        ({"wrist": "image2"}, r"Cannot rename cameras \['wrist'\]: the dataset has \['image', 'wrist_image'\]"),
        ({"wrist_image": "image"}, "the same name"),
        ({"wrist_image": ""}, "non-empty strings"),
    ],
)
def test_export_rejects_invalid_camera_names(tmp_path: Path, cameras: dict[str, str], message: str) -> None:
    checkpoint, dataset = _camera_export(tmp_path)
    with pytest.raises(ValueError, match=message):
        Gr00tEngine.export_native(
            checkpoint,
            tmp_path / "package",
            dataset_path=dataset,
            embodiment_tag="LIBERO_PANDA",
            cameras=cameras,
        )
    assert not (tmp_path / "package").exists()
