# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Engine discovery and native training/export routing without provisioning CUDA."""

import json
import tomllib
from pathlib import Path
from unittest.mock import Mock

import pytest
from physicalai import isolate
from physicalai.engine import Engine, Run, prune, visible_devices
from physicalai.inference.utils import ModalityIoSpec

from physicalai_starvla_policy_plugin import engine
from physicalai_starvla_policy_plugin import envs as environments
from physicalai_starvla_policy_plugin.engine import openvino_packaging as openvino_package
from physicalai_starvla_policy_plugin.runtime.descriptor import ARTIFACT, RUN_INFO, IoSpec, framework_from_config
from physicalai_starvla_policy_plugin.runtime.native import load_descriptor


def test_entry_point_and_pins() -> None:
    env = engine.StarVLAEngine.environment_for_policy("QwenGR00T")
    assert Engine.get("starvla") is engine.StarVLAEngine
    assert engine.StarVLAEngine.policies() == [
        "CosmoPredict2GR00T",
        "CosmoPredict2OFT",
        "CosmoPredict2PI",
        "QwenFast",
        "QwenGR00T",
        "QwenOFT",
        "QwenPI",
        "WanGR00T",
        "WanOFT",
        "WanPI",
    ]
    assert env.locked_version() == "1.0.1"
    assert env.accelerators == ("cuda",)
    assert engine.StarVLAEngine.capabilities("QwenGR00T").training_accelerators == ("cuda",)
    assert len(environments.QWENGR00T.provenance()["lock_sha256"]) == 64
    assert len(environments.QWENGR00T.revision) == 40


@pytest.mark.parametrize(
    "spec",
    [
        *environments.POLICY_ENVIRONMENTS.values(),
        *environments.OPENVINO_EXPORT_ENVIRONMENTS.values(),
        *environments.QWEN35_ENVIRONMENTS.values(),
    ],
    ids=lambda spec: f"{spec.name}-{spec.policy}",
)
def test_duplicated_pins_agree(spec: environments.PolicyEnvironment) -> None:
    """Each framework's commit, version and environment are declared in several places; keep them in sync."""
    project = Path(str(spec.project))
    pyproject = tomllib.loads((project / "pyproject.toml").read_text())
    lock = tomllib.loads((project / "uv.lock").read_text())
    (starvla,) = [package for package in lock["package"] if package["name"] == "starvla"]
    assert project.name == spec.name
    assert pyproject["tool"]["uv"]["sources"]["starvla"]["rev"] == spec.revision
    assert starvla["source"]["git"].endswith(f"#{spec.revision}")
    assert starvla["version"] == spec.version
    assert spec.env.locked_version() == spec.version
    if spec.policy in engine.StarVLAEngine.policy_envs and spec is environments.POLICY_ENVIRONMENTS[spec.policy]:
        env = engine.StarVLAEngine.environment_for_policy(spec.policy)
        assert env is spec.env
        assert env.name == spec.name
        assert env.locked_version() == spec.version


def test_openvino_export_environment_only_adds_the_converter() -> None:
    """Every package shared with the training environment keeps its locked version."""
    for policy, export in environments.OPENVINO_EXPORT_ENVIRONMENTS.items():
        train = environments.POLICY_ENVIRONMENTS[policy]
        locks = [
            {p["name"]: p["version"] for p in tomllib.loads((Path(str(s.project)) / "uv.lock").read_text())["package"]}
            for s in (train, export)
        ]
        shared = set(locks[0]) & set(locks[1])
        assert {name for name in shared if locks[0][name] != locks[1][name]} == set()
        assert {"openvino", "nncf"} <= set(locks[1]) - set(locks[0])
        assert set(locks[0]) - set(locks[1]) == {"physicalai-starvla-worker"}


def test_frameworks_with_the_same_dependencies_share_one_environment_and_there_is_no_default() -> None:
    assert engine.StarVLAEngine.env is None
    # QwenPI shares QwenGR00T's locked project, so the engine lists (and prepares) it once.
    assert [env.name for env in engine.StarVLAEngine.environments()] == ["qwengr00t", "qwengr00t-openvino"]
    assert engine.StarVLAEngine.environment_for_policy("QwenPI") == engine.StarVLAEngine.environment_for_policy(
        "QwenGR00T",
    )
    assert environments.QWENPI.env.key() == environments.QWENGR00T.env.key()
    assert environments.QWENPI.provenance() == environments.QWENGR00T.provenance()
    assert environments.QWENOFT.env.key() == environments.QWENGR00T.env.key()
    with pytest.raises(ValueError, match="no worker environment"):
        environments.for_policy("QwenAdapter")
    assert environments.for_policy(None) is environments.QWENGR00T


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--help"], None),
        (["--config_yaml", "CONFIG"], "QwenGR00T"),
        (["--config_yaml=CONFIG", "framework.name=QwenOFT"], "QwenOFT"),
        (["--config_yaml", "missing.yaml", "--framework.name=QwenPI"], "QwenPI"),
    ],
)
def test_framework_is_read_from_the_config_and_overrides(tmp_path: Path, argv: list[str], expected: str | None) -> None:
    config = tmp_path / "train.yaml"
    config.write_text("framework:\n  name: QwenGR00T\n")

    cli_args = [token.replace("CONFIG", str(config)) for token in argv]
    assert framework_from_config(*engine._config_from_cli(cli_args)) == expected


def test_unsupported_framework_is_rejected_before_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "train.yaml"
    config.write_text("framework:\n  name: QwenAdapter\n")
    runner = Mock()
    monkeypatch.setattr(engine, "run_worker", runner)
    cli_runner = Mock(return_value=0)
    monkeypatch.setattr(engine, "run_cli", cli_runner)

    with pytest.raises(ValueError, match="'QwenAdapter' has no worker environment"):
        engine.StarVLAEngine.run(
            {"config_yaml": str(config)},
            dataset=tmp_path,
            output_dir=tmp_path / "out",
            device="cuda",
        )
    with pytest.raises(ValueError, match="'QwenAdapter' has no worker environment"):
        engine.StarVLAEngine.cli(["--config_yaml", str(config)])
    runner.assert_not_called()
    cli_runner.assert_not_called()


@pytest.mark.parametrize(
    ("mask", "device", "expected"),
    [
        (None, "cuda:2", {"CUDA_VISIBLE_DEVICES": "2"}),
        ("1", "cuda:0", {"CUDA_VISIBLE_DEVICES": "1"}),
        ("2,3", "cuda:1", {"CUDA_VISIBLE_DEVICES": "3"}),
        ("GPU-aaa, GPU-bbb", "cuda:1", {"CUDA_VISIBLE_DEVICES": "GPU-bbb"}),
        ("1", "cuda", {}),
        ("1", "auto", {}),
    ],
)
def test_cuda_index_selects_within_an_existing_device_mask(
    monkeypatch: pytest.MonkeyPatch,
    mask: str | None,
    device: str,
    expected: dict[str, str],
) -> None:
    """``cuda:N`` is a logical index, so it must index the caller's mask, not replace it."""
    if mask is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)

    assert visible_devices(device) == expected


@pytest.mark.parametrize(("mask", "device"), [("1", "cuda:1"), ("", "cuda:0"), ("2,3", "cuda:2")])
def test_cuda_index_outside_the_device_mask_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    mask: str,
    device: str,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)

    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        visible_devices(device)


@pytest.mark.parametrize("framework", ["QwenGR00T", "QwenPI", "QwenOFT", "QwenFast"])
def test_headless_settings_are_overridden_by_studio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    framework: str,
) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    config = tmp_path / "train.yaml"
    config.write_text(f"framework:\n  name: {framework}\n")
    runner = Mock(return_value=Run("starvla", tmp_path, None))
    monkeypatch.setattr(engine, "run_worker", runner)
    result = engine.StarVLAEngine.run(
        {"config_yaml": str(config), "overrides": ["run_id=ignored", "trainer.max_train_steps=20"]},
        dataset=tmp_path,
        output_dir=tmp_path / "studio",
        device="cuda:2",
    )
    assert result.framework == "starvla"
    args, kwargs = runner.call_args
    assert args[0] is environments.QWENGR00T_ENV
    assert args[1] == environments.WORKER_DIR
    assert kwargs["handler"] == "starvla_train_worker"
    argv = kwargs["kwargs"]["argv"]
    assert argv[-1] == "run_id=studio"
    assert "trainer.max_train_steps=20" in argv
    assert kwargs["extra_env"]["CUDA_VISIBLE_DEVICES"] == "2"
    assert kwargs["extra_env"]["PHYSICALAI_STARVLA_FRAMEWORK"] == framework
    assert kwargs["accelerator"] == "cuda"


@pytest.mark.parametrize(
    "settings",
    [{}, {"config_yaml": "x", "unknown": True}, {"config_yaml": "x", "overrides": "x=y"}],
)
def test_bad_settings(tmp_path: Path, settings: dict) -> None:
    with pytest.raises(ValueError, match=r"settings|overrides"):
        engine.StarVLAEngine.run(settings, dataset=tmp_path, output_dir=tmp_path / "out", device="cuda")


def test_unsupported_device(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="CUDA"):
        engine.StarVLAEngine.run(
            {"config_yaml": "unused"},
            dataset=tmp_path,
            output_dir=tmp_path / "out",
            device="cpu",
        )


def test_export_from_run(checkpoint: Path, backbone: Path, io: IoSpec, tmp_path: Path) -> None:
    root = checkpoint.parents[1]
    (root / "io.json").write_text(json.dumps({"cameras": io.cameras, "state": io.state, "action": io.action}))
    (root / RUN_INFO).write_text(
        json.dumps({
            "environment": environments.QWENGR00T.provenance(),
            "backbone_path": str(backbone),
            "unnorm_key": "franka",
        }),
    )
    exported = engine.StarVLAEngine.export(Run("starvla", root, checkpoint), tmp_path / "out")
    assert load_descriptor(exported / ARTIFACT)["unnorm_key"] == "franka"
    with pytest.raises(ValueError, match="native or openvino"):
        engine.StarVLAEngine.export(
            checkpoint,
            tmp_path / "onnx",
            backend="onnx",
            backbone_path=backbone,
            io=io,
            unnorm_key="franka",
        )


def test_export_from_multidataset_run_requires_explicit_unnorm_key(
    checkpoint: Path,
    backbone: Path,
    io: IoSpec,
    tmp_path: Path,
) -> None:
    root = checkpoint.parents[1]
    (root / "io.json").write_text(json.dumps({"cameras": io.cameras, "state": io.state, "action": io.action}))
    (root / RUN_INFO).write_text(
        json.dumps({
            "environment": environments.QWENGR00T.provenance(),
            "backbone_path": str(backbone),
            "unnorm_key": None,
        }),
    )
    with pytest.raises(ValueError, match=r"multiple datasets.*pass unnorm_key"):
        engine.StarVLAEngine.export(Run("starvla", root, checkpoint), tmp_path / "out")


def test_export_options_come_as_keywords_or_one_object(
    checkpoint: Path,
    backbone: Path,
    io: IoSpec,
    tmp_path: Path,
) -> None:
    """A checkpoint without a run record (trained outside the plugin) takes all three settings."""
    by_keywords = engine.StarVLAEngine.export(
        checkpoint,
        tmp_path / "kw",
        backbone_path=backbone,
        io=io,
        unnorm_key="franka",
    )
    options = engine.StarVLAExportOptions(backbone_path=backbone, io=io, unnorm_key="franka")
    by_object = engine.StarVLAEngine.export(checkpoint, tmp_path / "obj", options=options)

    assert load_descriptor(by_keywords / ARTIFACT) == load_descriptor(by_object / ARTIFACT)
    with pytest.raises(ValueError, match="not both"):
        engine.StarVLAEngine.export(checkpoint, tmp_path / "both", options=options, unnorm_key="franka")
    with pytest.raises(ValueError, match=r"Unknown StarVLA export options \['weights'\]"):
        engine.StarVLAEngine.export(checkpoint, tmp_path / "typo", options=None, weights="int8")
    with pytest.raises(ValueError, match=r"no physicalai_run\.json.*pass unnorm_key"):
        engine.StarVLAEngine.export(checkpoint, tmp_path / "partial", backbone_path=backbone, io=io)


def test_export_accepts_io_as_json_path_or_modality_spec(
    checkpoint: Path,
    backbone: Path,
    tmp_path: Path,
) -> None:
    libero_io = Path(__file__).resolve().parents[2] / "configs" / "libero_io.json"
    expected_spec = IoSpec.from_dict(json.loads(libero_io.read_text(encoding="utf-8")))
    modality_spec = ModalityIoSpec.from_dict(json.loads(libero_io.read_text(encoding="utf-8")))

    by_spec = engine.StarVLAEngine.export(
        checkpoint,
        tmp_path / "spec",
        backbone_path=backbone,
        io=expected_spec,
        unnorm_key="franka",
    )
    by_path = engine.StarVLAEngine.export(
        checkpoint,
        tmp_path / "path",
        backbone_path=backbone,
        io=libero_io,
        unnorm_key="franka",
    )
    by_str = engine.StarVLAEngine.export(
        checkpoint,
        tmp_path / "str",
        backbone_path=backbone,
        io=str(libero_io),
        unnorm_key="franka",
    )
    by_modality = engine.StarVLAEngine.export(
        checkpoint,
        tmp_path / "modality",
        backbone_path=backbone,
        io=modality_spec,
        unnorm_key="franka",
    )

    expected = load_descriptor(by_spec / ARTIFACT)
    assert expected["io"]["cameras"] == {"video.primary_image": "front", "video.wrist_image": "wrist"}
    for exported in (by_path, by_str, by_modality):
        assert load_descriptor(exported / ARTIFACT) == expected


def test_export_passes_config_overrides_either_way(
    checkpoint: Path,
    backbone: Path,
    io: IoSpec,
    tmp_path: Path,
) -> None:
    settings = {"backbone_path": backbone, "io": io, "unnorm_key": "franka"}
    override = ["trainer.max_train_steps=40"]
    by_keywords = engine.StarVLAEngine.export(checkpoint, tmp_path / "kw", **settings, overrides=override)
    options = engine.StarVLAExportOptions(**settings, overrides=override)
    by_object = engine.StarVLAEngine.export(checkpoint, tmp_path / "obj", options=options)

    for exported in (by_keywords, by_object):
        assert load_descriptor(exported / ARTIFACT)["config_overrides"] == override
        assert "max_train_steps: 40" in (exported / ARTIFACT / "model" / "config.yaml").read_text()


@pytest.mark.parametrize(
    "option",
    [{"openvino_weights": "int8"}, {"image_size": (4, 4)}, {"interpreter": "/opt/python"}],
)
def test_openvino_options_are_refused_for_native_packages(
    checkpoint: Path,
    backbone: Path,
    io: IoSpec,
    tmp_path: Path,
    option: dict,
) -> None:
    with pytest.raises(ValueError, match="openvino backend only"):
        engine.StarVLAEngine.export(
            checkpoint,
            tmp_path / "out",
            backbone_path=backbone,
            io=io,
            unnorm_key="franka",
            **option,
        )


def test_options_replace_or_bypass_the_run_record(checkpoint: Path, backbone: Path, io: IoSpec, tmp_path: Path) -> None:
    root = checkpoint.parents[1]
    (root / "io.json").write_text(json.dumps({"cameras": io.cameras, "state": io.state, "action": io.action}))
    record = {"environment": {"revision": "old"}, "backbone_path": str(backbone), "unnorm_key": "franka"}
    (root / RUN_INFO).write_text(json.dumps(record))
    run = Run("starvla", root, checkpoint)
    # A run recorded with other pins (before the Python 3.11 move) does not supply settings...
    with pytest.raises(ValueError, match=r"pins differ.*pass backbone_path, io and unnorm_key"):
        engine.StarVLAEngine.export(run, tmp_path / "stale")
    # ...but exports with all three given.
    explicit = engine.StarVLAEngine.export(
        run,
        tmp_path / "explicit",
        backbone_path=backbone,
        io=io,
        unnorm_key="franka",
    )
    assert load_descriptor(explicit / ARTIFACT)["unnorm_key"] == "franka"

    (root / RUN_INFO).write_text(json.dumps({**record, "environment": environments.QWENGR00T.provenance()}))
    one_camera = IoSpec(cameras={"video.main": "front"}, state={}, action=io.action)
    replaced = engine.StarVLAEngine.export(run, tmp_path / "replaced", io=one_camera)
    assert load_descriptor(replaced / ARTIFACT)["io"]["cameras"] == {"video.main": "front"}


def test_cli_inherits_exit_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PHYSICALAI_STARVLA_FRAMEWORK", raising=False)
    cli_runner = Mock(return_value=7)
    monkeypatch.setattr(engine, "run_cli", cli_runner)
    assert engine.StarVLAEngine.cli(["--help"]) == 7
    args, kwargs = cli_runner.call_args
    assert args[0] is environments.QWENGR00T_ENV
    assert args[1] == ["--help"]
    assert kwargs["entrypoint"] == environments.WORKER_DIR
    assert kwargs["handler"] == "starvla_train_worker"
    assert "PHYSICALAI_STARVLA_FRAMEWORK" not in kwargs["extra_env"]


def test_cli_tells_the_worker_which_framework_it_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "train.yaml"
    config.write_text("framework:\n  name: QwenPI\n")
    cli_runner = Mock(return_value=0)
    monkeypatch.setattr(engine, "run_cli", cli_runner)

    assert engine.StarVLAEngine.cli(["--config_yaml", str(config)]) == 0

    args, kwargs = cli_runner.call_args
    assert args[0] is environments.QWENPI.env
    assert kwargs["extra_env"]["PHYSICALAI_STARVLA_FRAMEWORK"] == "QwenPI"


@pytest.mark.parametrize("framework", ["QwenPI", "QwenOFT"])
def test_qwenpi_and_qwenoft_export_to_openvino_like_qwengr00t(framework: str) -> None:
    capabilities = engine.StarVLAEngine.capabilities(framework)
    assert set(capabilities.export_formats) == {"native", "openvino"}
    assert set(capabilities.enablements) == {environments.QWENGR00T_OPENVINO.name, "qwen35"}
    assert environments.for_openvino_export(framework).name == environments.QWENGR00T_OPENVINO.name


@pytest.mark.parametrize("framework", ["QwenFast", "CosmoPredict2GR00T", "WanOFT"])
def test_frameworks_without_a_conversion_are_refused_before_staging(
    checkpoint: Path,
    backbone: Path,
    io: IoSpec,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    framework: str,
) -> None:
    capabilities = engine.StarVLAEngine.capabilities(framework)
    assert capabilities.export_formats == ("native",)
    assert environments.QWENGR00T_OPENVINO.name not in capabilities.enablements
    (checkpoint.parents[1] / "config.yaml").write_text(f"framework:\n  name: {framework}\n")

    # Refused before staging a native copy (the whole backbone) or preparing the conversion environment.
    staged = Mock()
    monkeypatch.setattr(openvino_package, "write_package", staged)
    with pytest.raises(ValueError, match=f"'{framework}' has no OpenVINO export"):
        engine.StarVLAEngine.export(
            checkpoint,
            tmp_path / "openvino",
            backend="openvino",
            backbone_path=backbone,
            io=io,
            unnorm_key="franka",
        )
    staged.assert_not_called()


def test_openvino_export_is_an_enablement_with_its_own_environment() -> None:
    capabilities = engine.StarVLAEngine.capabilities("QwenGR00T")
    export = engine.StarVLAEngine.environment(environments.QWENGR00T_OPENVINO.name)

    assert set(capabilities.export_formats) == {"native", "openvino"}
    assert set(capabilities.enablements) == {environments.QWENGR00T_OPENVINO.name, "qwen35"}
    assert export is environments.QWENGR00T_OPENVINO_ENV
    assert export.key() == environments.QWENGR00T_OPENVINO.env.key()


@pytest.mark.parametrize(
    "spec",
    [environments.QWENGR00T, environments.QWENGR00T_OPENVINO],
    ids=lambda spec: spec.name,
)
def test_declared_environments_are_retained_by_engine_prune(
    spec: environments.PolicyEnvironment,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Training, export and Runtime share one isolate.Environment, so engine prune keeps it."""
    key = spec.env.key()
    root = tmp_path / key
    (root / "venv" / "bin").mkdir(parents=True, exist_ok=True)
    (root / "venv" / "bin" / "python").write_bytes(b"python")
    entry = isolate.PreparedEnvironment(
        path=root,
        key=key,
        profile=spec.env.profile,
        labels={"env.owner": "starvla", "env.name": spec.name},
    )
    removed: list[isolate.PreparedEnvironment] = []
    monkeypatch.setattr(isolate, "list_prepared", lambda: [entry])
    monkeypatch.setattr(isolate, "remove_prepared", removed.append)

    assert prune() == []
    assert removed == []


def test_qwen35_backbones_use_the_frameworks_environment() -> None:
    """StarVLA's Qwen3.5 wrapper needs transformers 5, which the shared environment locks."""
    lock = tomllib.loads((Path(str(environments.QWENGR00T.project)) / "uv.lock").read_text())
    (transformers,) = [package["version"] for package in lock["package"] if package["name"] == "transformers"]
    assert int(transformers.split(".")[0]) >= 5
    # QwenPI and QwenOFT share it; QwenFast needs a Qwen3.5 "-Action" backbone StarVLA does not publish.
    assert set(environments.QWEN35_ENVIRONMENTS) == {"QwenGR00T", "QwenPI", "QwenOFT"}
    for spec in environments.QWEN35_ENVIRONMENTS.values():
        assert spec.env.key() == environments.QWENGR00T.env.key()
        assert spec.provenance() == environments.QWENGR00T.provenance()
    (enablement,) = [item for item in engine.StarVLAEngine.enablements if item.name == "qwen35"]
    assert enablement.env is None
    assert set(enablement.provides) == set(environments.QWEN35_ENVIRONMENTS)
    with pytest.raises(ValueError, match="no enablement environment 'qwen35'"):
        engine.StarVLAEngine.environment("qwen35")
    assert engine.StarVLAEngine.capabilities("QwenFast").enablements == ()
    with pytest.raises(ValueError, match=r"'QwenFast' has no Qwen3\.5 environment; Qwen3\.5 supports"):
        environments.for_policy("QwenFast", "qwen3_5")
    with pytest.raises(ValueError, match="backbone type 'molmo2'"):
        environments.for_policy("QwenGR00T", "molmo2")


@pytest.mark.parametrize(
    ("base_vlm", "expected"),
    [
        ("/models/Qwen3-VL-4B-Instruct", "qwen3_vl"),
        ("/models/Qwen3.5-0.8B", "qwen3_5"),
        ("/models/Qwen3-VL-2B/Qwen3.5-0.8B", "qwen3_vl"),  # StarVLA checks Qwen3-VL first.
        ("/models/Qwen2.5-VL-3B", "qwen3_vl"),  # Another VLM: the default, which the worker refuses.
        ("/home/nora/Qwen3.5-0.8B", "qwen3_vl"),  # StarVLA loads nora's Qwen2.5-VL wrapper first.
        (None, "qwen3_vl"),
    ],
)
def test_the_backbone_type_follows_starvlas_vlm_dispatch(base_vlm: str | None, expected: str) -> None:
    assert environments.backbone_for_path(base_vlm) == expected


@pytest.mark.parametrize("framework", ["QwenGR00T", "QwenPI", "QwenOFT"])
def test_qwen35_backbones_train_with_their_backbone_type(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    framework: str,
) -> None:
    config = tmp_path / "train.yaml"
    config.write_text(f"framework:\n  name: {framework}\n  qwenvl:\n    base_vlm: ./Qwen3-VL-4B-Instruct\n")
    runner = Mock(return_value=Run("starvla", tmp_path, None))
    monkeypatch.setattr(engine, "run_worker", runner)
    cli_runner = Mock(return_value=0)
    monkeypatch.setattr(engine, "run_cli", cli_runner)
    override = "framework.qwenvl.base_vlm=/models/Qwen3.5-0.8B"

    engine.StarVLAEngine.run(
        {"config_yaml": str(config), "overrides": [override]},
        dataset=tmp_path,
        output_dir=tmp_path / "studio",
        device="cuda",
    )
    engine.StarVLAEngine.cli(["--config_yaml", str(config), override])

    args, kwargs = runner.call_args
    assert args[0].name == "qwengr00t"
    assert kwargs["extra_env"]["PHYSICALAI_STARVLA_BACKBONE"] == "qwen3_5"
    assert kwargs["extra_env"]["PHYSICALAI_STARVLA_PROVENANCE"] == json.dumps(
        environments.QWENGR00T_QWEN35.provenance(),
    )
    assert cli_runner.call_args.args[0] is environments.QWEN35_ENVIRONMENTS[framework].env
    assert cli_runner.call_args.kwargs["extra_env"]["PHYSICALAI_STARVLA_BACKBONE"] == "qwen3_5"
    # Without the override, the worker is told to expect the config's Qwen3-VL backbone.
    engine.StarVLAEngine.run({"config_yaml": str(config)}, dataset=tmp_path, output_dir=tmp_path / "vl", device="cuda")
    assert runner.call_args.args[0].name == "qwengr00t"
    assert runner.call_args.kwargs["extra_env"]["PHYSICALAI_STARVLA_BACKBONE"] == "qwen3_vl"


def test_qwenfast_on_qwen35_is_refused_before_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "train.yaml"
    config.write_text("framework:\n  name: QwenFast\n  qwenvl:\n    base_vlm: /models/Qwen3.5-0.8B-Action\n")
    runner = Mock()
    monkeypatch.setattr(engine, "run_worker", runner)

    with pytest.raises(ValueError, match=r"no Qwen3\.5 environment"):
        engine.StarVLAEngine.run(
            {"config_yaml": str(config)},
            dataset=tmp_path,
            output_dir=tmp_path / "o",
            device="cuda",
        )
    runner.assert_not_called()


def test_export_from_a_qwen35_run(checkpoint: Path, io: IoSpec, tmp_path: Path) -> None:
    backbone = tmp_path / "Qwen3.5-0.8B"
    backbone.mkdir()
    (backbone / "config.json").write_text('{"model_type": "qwen3_5"}')
    (backbone / "model.safetensors-00001-of-00001.safetensors").write_bytes(b"tiny fake backbone")
    root = checkpoint.parents[1]
    (root / "io.json").write_text(json.dumps({"cameras": io.cameras, "state": io.state, "action": io.action}))
    record = {
        "environment": {**environments.QWENGR00T.provenance(), "lock_sha256": "0" * 64},
        "backbone_path": str(backbone),
        "unnorm_key": "franka",
    }
    (root / RUN_INFO).write_text(json.dumps(record))
    with pytest.raises(ValueError, match="pins differ"):
        engine.StarVLAEngine.export(Run("starvla", root, checkpoint), tmp_path / "stale")

    (root / RUN_INFO).write_text(json.dumps({**record, "environment": environments.QWENGR00T_QWEN35.provenance()}))
    exported = engine.StarVLAEngine.export(Run("starvla", root, checkpoint), tmp_path / "out")

    descriptor = load_descriptor(exported / ARTIFACT)
    assert descriptor["backbone"] == "Qwen3.5"
    assert descriptor["environment"] == environments.QWENGR00T_QWEN35.provenance()
    assert (exported / ARTIFACT / "Qwen3.5" / "model.safetensors-00001-of-00001.safetensors").is_file()


def test_all_devices_trains_on_every_gpu_the_caller_exposes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    config = tmp_path / "train.yaml"
    config.write_text("framework:\n  name: QwenGR00T\n")
    runner = Mock(return_value=Run("starvla", tmp_path, None))
    monkeypatch.setattr(engine, "run_worker", runner)
    settings = {"config_yaml": str(config), "all_devices": True}

    engine.StarVLAEngine.run(settings, dataset=tmp_path, output_dir=tmp_path / "ddp", device="cuda")

    _, kwargs = runner.call_args
    assert kwargs["kwargs"]["argv"][-1] == "--all_devices"
    assert "CUDA_VISIBLE_DEVICES" not in kwargs["extra_env"]
    assert engine.StarVLAEngine.config_schema("QwenGR00T")["properties"]["all_devices"] == {"type": "boolean"}
    with pytest.raises(ValueError, match="all_devices trains on every visible GPU"):
        engine.StarVLAEngine.run(settings, dataset=tmp_path, output_dir=tmp_path / "one", device="cuda:1")
    with pytest.raises(TypeError, match="true or false"):
        engine.StarVLAEngine.run(
            {**settings, "all_devices": "yes"},
            dataset=tmp_path,
            output_dir=tmp_path / "bad",
            device="cuda",
        )
    engine.StarVLAEngine.run({"config_yaml": str(config)}, dataset=tmp_path, output_dir=tmp_path / "one", device="cuda")
    assert "--all_devices" not in runner.call_args.kwargs["kwargs"]["argv"]


def _cosmos_folder(root: Path) -> Path:
    """A Cosmos-Predict2 diffusers folder, with the original checkpoints the package must leave out.

    Returns:
        The folder.
    """
    folder = root / "Cosmos-Predict2-2B-Video2World"
    for part, name in (
        ("transformer", "diffusion_pytorch_model.safetensors"),
        ("text_encoder", "model.safetensors"),
        ("vae", "diffusion_pytorch_model.safetensors"),
    ):
        (folder / part).mkdir(parents=True)
        (folder / part / "config.json").write_text("{}")
        (folder / part / name).write_bytes(b"weights")
    (folder / "tokenizer").mkdir()
    (folder / "tokenizer" / "spiece.model").write_bytes(b"spm")
    (folder / "scheduler").mkdir()
    (folder / "scheduler" / "scheduler_config.json").write_text("{}")
    (folder / "model_index.json").write_text('{"_class_name": "Cosmos2VideoToWorldPipeline"}')
    (folder / "config.json").write_text('{"_class_name": "Cosmos2VideoToWorldPipeline"}')
    (folder / "model.pt").write_bytes(b"pickle")
    (folder / ".cache" / "huggingface").mkdir(parents=True)
    (folder / ".cache" / "huggingface" / "download.json").write_text("{}")
    return folder


def test_world_model_frameworks_train_in_the_shared_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / "train.yaml"
    config.write_text(
        "framework:\n  name: CosmoPredict2GR00T\n  world_model:\n    base_wm: /models/Cosmos-Predict2-2B-Video2World\n",
    )
    runner = Mock(return_value=Run("starvla", tmp_path, None))
    monkeypatch.setattr(engine, "run_worker", runner)

    engine.StarVLAEngine.run({"config_yaml": str(config)}, dataset=tmp_path, output_dir=tmp_path / "wm", device="cuda")

    args, kwargs = runner.call_args
    assert args[0].name == "qwengr00t"
    assert kwargs["extra_env"]["PHYSICALAI_STARVLA_BACKBONE"] == "cosmos_predict2"
    assert kwargs["extra_env"]["PHYSICALAI_STARVLA_PROVENANCE"] == json.dumps(environments.QWENGR00T.provenance())
    assert environments.for_policy("CosmoPredict2PI").backbone == "cosmos_predict2"
    assert engine.StarVLAEngine.capabilities("CosmoPredict2GR00T").export_formats == ("native",)
    with pytest.raises(ValueError, match=r"no Qwen3\.5 environment"):
        environments.for_policy("CosmoPredict2GR00T", "qwen3_5")
    with pytest.raises(ValueError, match="no Cosmos-Predict2 environment"):
        environments.for_policy("QwenGR00T", "cosmos_predict2")


@pytest.mark.parametrize(
    ("policy", "path", "expected"),
    [
        ("CosmoPredict2GR00T", "/models/Cosmos-Predict2-2B-Video2World", "cosmos_predict2"),
        ("CosmoPredict2OFT", "/models/nvidia/cosmos-predict2-2b", "cosmos_predict2"),  # Case-insensitive upstream.
        ("CosmoPredict2GR00T", "/models/Wan2.2-TI2V-5B", "wan2_2"),  # No Cosmos framework runs it: refused.
        ("WanGR00T", "/models/Wan2.2-TI2V-5B-Diffusers", "wan2_2"),
        ("WanOFT", "/models/wan2.1-t2v-1.3b", "wan2_2"),  # StarVLA dispatches it; its VAE check refuses it.
        ("WanPI", "/models/Qwen3-VL-4B", "wan2_2"),  # Another model: the framework's own type, refused later.
        ("QwenGR00T", "/models/Cosmos-Predict2-2B-Video2World", "qwen3_vl"),
    ],
)
def test_the_world_model_type_follows_starvlas_dispatch(policy: str, path: str, expected: str) -> None:
    assert environments.backbone_for(policy, path) == expected


def test_export_from_a_world_model_run(checkpoint: Path, io: IoSpec, tmp_path: Path) -> None:
    cosmos = _cosmos_folder(tmp_path)
    root = checkpoint.parents[1]
    (root / "config.yaml").write_text("framework:\n  name: CosmoPredict2GR00T\n")
    (root / "io.json").write_text(json.dumps({"cameras": io.cameras, "state": io.state, "action": io.action}))
    record = {"environment": environments.QWENGR00T.provenance(), "backbone_path": str(cosmos), "unnorm_key": "franka"}
    (root / RUN_INFO).write_text(json.dumps(record))

    exported = engine.StarVLAEngine.export(Run("starvla", root, checkpoint), tmp_path / "out")

    artifact = exported / ARTIFACT
    descriptor = load_descriptor(artifact)
    assert descriptor["backbone"] == "Cosmos-Predict2"
    assert descriptor["policy"] == "CosmoPredict2GR00T"
    copied = sorted(
        str(path.relative_to(artifact / "Cosmos-Predict2")) for path in (artifact / "Cosmos-Predict2").rglob("*.*")
    )
    assert "model.pt" not in copied
    assert not any(name.startswith(".cache") for name in copied)
    assert {"model_index.json", "tokenizer/spiece.model", "transformer/diffusion_pytorch_model.safetensors"} <= set(
        copied,
    )
    with pytest.raises(ValueError, match="has no OpenVINO export"):
        engine.StarVLAEngine.export(Run("starvla", root, checkpoint), tmp_path / "ov", backend="openvino")


def test_a_cosmos_framework_on_a_wan_path_is_refused_before_training() -> None:
    with pytest.raises(ValueError, match=r"no Wan2\.2-TI2V environment"):
        environments.for_policy("CosmoPredict2GR00T", environments.backbone_for("CosmoPredict2GR00T", "/m/Wan2.2-TI2V"))
    assert environments.for_policy("WanPI").name == "qwengr00t"
    assert environments.for_policy("WanPI").backbone == "wan2_2"
