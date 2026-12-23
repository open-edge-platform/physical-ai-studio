# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""LeRobot engine trust boundaries: settings, unified environment selection, and policy validation.

Training, packaging and loading through a real worker environment are covered by
``library/tests/regression/test_plugin.py``. These tests stop before a worker starts.
"""

from __future__ import annotations

import json
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest
from physicalai.engine import Engine, Environment, Run

from physicalai_lerobot_policy_plugin import engine as lerobot_engine_module
from physicalai_lerobot_policy_plugin.engine import LeRobotEngine, settings_to_flags

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, list[str]]]:
    """Record the environment, accelerator or device, and arguments of each worker instead of starting it."""
    calls: list[tuple[str, str, list[str]]] = []

    def fake_run_cli(env: Environment, command: list[str], **kwargs: object) -> int:
        calls.append((env.name or "default", str(kwargs.get("accelerator")), list(command)))
        return 0

    def fake_run_worker(env: Environment, entrypoint: object, method: str = "train", /, **kwargs: object) -> Run:
        del entrypoint, method
        call_kwargs = kwargs.get("kwargs") or {}
        argv = call_kwargs.get("argv", []) if isinstance(call_kwargs, dict) else []
        calls.append((env.name or "default", str(kwargs["device"]), list(argv)))
        return Run(framework="lerobot", output_dir=None, checkpoint=None)

    monkeypatch.setattr(lerobot_engine_module, "run_cli", fake_run_cli)
    monkeypatch.setattr(lerobot_engine_module, "run_worker", fake_run_worker)
    return calls


def test_engine_is_a_lightweight_framework_specific_engine_class() -> None:
    assert issubclass(LeRobotEngine, Engine)
    assert LeRobotEngine.framework == "lerobot"
    assert LeRobotEngine.env is not None
    assert LeRobotEngine.env.owner == "lerobot"


def test_lerobot_engine_is_discovered_with_full_policy_catalog_and_unified_envs() -> None:
    schema = LeRobotEngine.config_schema("act")

    assert Engine.get("lerobot") is LeRobotEngine
    policies = set(LeRobotEngine.policies())
    assert {"act", "diffusion", "smolvla", "pi05", "groot", "xvla", "vqbet", "tdmpc"} <= policies
    assert schema["title"] == "TrainPipelineConfig"
    assert schema["properties"]["policy"]["title"] == "ACTConfig"
    assert [env.name for env in LeRobotEngine.environments()] == ["train", "export"]
    assert LeRobotEngine.environment_for_policy("pi0").name == "train"
    assert LeRobotEngine.environment_for_policy("groot").name == "train"
    assert set(LeRobotEngine.capabilities("groot").export_formats) == {"native", "openvino", "executorch_openvino"}


def test_lerobot_engine_import_does_not_import_training_dependencies() -> None:
    code = (
        "import sys; from physicalai_lerobot_policy_plugin.engine import LeRobotEngine; "
        "heavy = ('torch', 'lerobot', 'lightning'); "
        "assert not [name for name in sys.modules if any(name == item or name.startswith(item + '.') for item in heavy)]"
    )
    result = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)

    assert result.returncode == 0, result.stderr


def test_native_settings_are_flattened_without_shell_interpretation() -> None:
    flags = settings_to_flags(
        {
            "policy": {"type": "act", "name": "pick up; echo unsafe"},
            "steps": 3,
            "resume": False,
            "dataset": {"episodes": [1, 2]},
        },
    )

    assert flags == [
        "--policy.type=act",
        "--policy.name=pick up; echo unsafe",
        "--steps=3",
        "--resume=false",
        "--dataset.episodes=[1,2]",
    ]
    with pytest.raises(ValueError, match="Invalid LeRobot setting name"):
        settings_to_flags({"../unsafe": True})
    deeply_nested: dict[str, object] = {"value": True}
    for _ in range(11):
        deeply_nested = {"nested": deeply_nested}
    with pytest.raises(ValueError, match="maximum nesting depth"):
        settings_to_flags(deeply_nested)


@pytest.mark.parametrize(
    "settings",
    [
        {"policy": {"type": "smolvla", "device": "cpu"}, "dataset": {"repo_id": "hub/repo", "root": "wrong"}},
        {"policy.type": "smolvla", "policy.device": "cpu", "dataset.repo_id": "hub/repo", "output_dir": "wrong"},
    ],
    ids=["nested", "dotted"],
)
def test_run_reads_nested_or_dotted_settings_and_owns_dataset_output_and_device(
    settings: dict[str, object],
    started: list[tuple[str, str, list[str]]],
    tmp_path: Path,
) -> None:
    LeRobotEngine.run(settings, dataset=tmp_path / "data", output_dir=tmp_path / "out", device="auto")

    ((environment, device, flags),) = started
    assert (environment, device) == ("train", "cpu")
    assert {
        "--dataset.repo_id=local",
        f"--dataset.root={tmp_path / 'data'}",
        f"--output_dir={tmp_path / 'out'}",
    } <= set(flags)
    assert not any("hub/repo" in flag or "wrong" in flag for flag in flags)


@pytest.mark.parametrize("policy_type", ["smolvla", "pi05", "act", "groot", "xvla"])
def test_cli_routes_all_policies_to_unified_train_environment(
    started: list[tuple[str, str, list[str]]],
    policy_type: str,
) -> None:
    argv = [f"--policy.type={policy_type}", "--policy.device=cpu"]

    assert LeRobotEngine.cli(argv) == 0
    assert started == [("train", "cpu", argv)]


def test_cli_reads_policy_type_and_device_from_local_configs(
    started: list[tuple[str, str, list[str]]],
    tmp_path: Path,
) -> None:
    """``--policy.path`` wins over ``--policy.type``, and a native device flag over a config's device."""
    checkpoint = tmp_path / "pretrained_model"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"type": "pi05", "device": "xpu"}', encoding="utf-8")
    train_config = tmp_path / "train_config.json"
    train_config.write_text('{"policy": {"type": "smolvla", "device": "xpu"}}', encoding="utf-8")

    for argv in (
        ["--policy.path", str(checkpoint)],
        [f"--config_path={train_config}"],
        [f"--policy.path={checkpoint}", "--policy.type=act", "--policy.device=cpu"],
    ):
        assert LeRobotEngine.cli(argv) == 0
    assert [call[:2] for call in started] == [("train", "xpu"), ("train", "xpu"), ("train", "cpu")]


def test_cli_routes_hub_checkpoint_without_host_network_calls(
    started: list[tuple[str, str, list[str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unified envs/train/ routes Hub checkpoints directly to the worker without host Hub lookups."""
    import huggingface_hub

    def fail_download(*args: object, **kwargs: object) -> None:
        del args, kwargs
        pytest.fail("Host must not call hf_hub_download during cli().")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fail_download)

    assert LeRobotEngine.cli(["--policy.path=lerobot/smolvla_base", "--policy.device=cpu"]) == 0
    assert [call[0] for call in started] == ["train"]


@pytest.mark.parametrize("policy_type", ["../escape", "bad policy", "act;rm"])
def test_invalid_policy_identifiers_are_rejected_before_a_worker_starts(
    started: list[tuple[str, str, list[str]]],
    policy_type: str,
    tmp_path: Path,
) -> None:
    class _Policy:
        type = policy_type
        device = "cpu"

    class _Config:
        policy = _Policy()

        def save_pretrained(self, directory: Path) -> None:
            pytest.fail("An invalid policy identifier must not be serialized.")

    match = "LeRobot policy type must match"
    with pytest.raises(ValueError, match=match):
        LeRobotEngine.cli([f"--policy.type={policy_type}", "--policy.device=cpu"])
    with pytest.raises(ValueError, match=match):
        LeRobotEngine().train(_Config())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=match):
        LeRobotEngine.run({"policy": {"type": policy_type}}, dataset=tmp_path, output_dir=tmp_path, device="cpu")
    assert started == []


def test_help_still_validates_explicit_policy_type_and_allows_plain_help(
    started: list[tuple[str, str, list[str]]],
) -> None:
    with pytest.raises(ValueError, match="LeRobot policy type must match"):
        LeRobotEngine.cli(["--job_name", "--help", "--policy.type=../escape"])
    assert started == []
    assert LeRobotEngine.cli(["--help"]) == 0
    assert [call[0] for call in started] == ["train"]


def test_reward_model_training_is_rejected_before_a_worker_starts(
    started: list[tuple[str, str, list[str]]],
    tmp_path: Path,
) -> None:
    """LeRobot trains a configured reward model instead of the policy, so a reward model is rejected."""

    class _Policy:
        type = "act"
        device = "cpu"

    class _Config:
        policy = _Policy()
        reward_model = object()

        def save_pretrained(self, directory: Path) -> None:
            pytest.fail("A reward-model config must not be serialized.")

    match = "reward-model training is not supported"
    with pytest.raises(ValueError, match=match):
        LeRobotEngine.cli(["--policy.type=act", "--reward_model.type=reward_classifier", "--policy.device=cpu"])
    with pytest.raises(ValueError, match=match):
        LeRobotEngine().train(_Config())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=match):
        LeRobotEngine.run(
            {"policy": {"type": "act"}, "reward_model": {"type": "reward_classifier"}},
            dataset=tmp_path,
            output_dir=tmp_path,
            device="cpu",
        )
    assert started == []

    # A schema-driven form may send an unset reward model; that still trains the policy.
    LeRobotEngine.run(
        {"policy": {"type": "act"}, "reward_model": None}, dataset=tmp_path, output_dir=tmp_path, device="cpu"
    )
    assert [call[0] for call in started] == ["train"]


def test_run_supports_hub_and_streaming_datasets_without_local_override(
    started: list[tuple[str, str, list[str]]],
    tmp_path: Path,
) -> None:
    LeRobotEngine.run(
        {
            "policy": {"type": "diffusion"},
            "dataset": {"repo_id": "lerobot/pusht", "streaming": True},
            "steps": 10,
        },
        dataset=None,
        output_dir=tmp_path / "out",
        device="cpu",
    )

    ((environment, device, flags),) = started
    assert (environment, device) == ("train", "cpu")
    assert {
        "--policy.type=diffusion",
        "--dataset.repo_id=lerobot/pusht",
        "--dataset.streaming=true",
        "--steps=10",
        f"--output_dir={tmp_path / 'out'}",
        "--policy.device=cpu",
    } <= set(flags)
    assert "--dataset.repo_id=local" not in flags
    assert not any(flag.startswith("--dataset.root=") for flag in flags)


def test_run_supports_resume_with_config_path_without_clobbering_checkpoint_config(
    started: list[tuple[str, str, list[str]]],
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    ckpt_model_dir = run_dir / "checkpoints" / "last" / "pretrained_model"
    ckpt_model_dir.mkdir(parents=True)
    train_config = ckpt_model_dir / "train_config.json"
    train_config.write_text(json.dumps({"policy": {"type": "act", "device": "xpu"}}), encoding="utf-8")

    # Passing config_path as checkpoint dir resolves train_config.json, preserves dataset/output_dir,
    # and picks up policy.device from train_config.json when device="auto".
    LeRobotEngine.run({"resume": True, "config_path": run_dir, "steps": 20})

    ((environment, device, flags),) = started
    assert (environment, device) == ("train", "xpu")
    assert {
        "--resume=true",
        f"--config_path={train_config}",
        "--steps=20",
        "--policy.device=xpu",
    } == set(flags)

    # When config_path is omitted but output_dir has checkpoints/last/pretrained_model/train_config.json,
    # run() discovers it automatically and honors explicit device overrides.
    started.clear()
    LeRobotEngine.run({"resume": True, "steps": 30}, output_dir=run_dir, device="cpu")
    ((_, device2, flags2),) = started
    assert device2 == "cpu"
    assert {
        "--resume=true",
        f"--config_path={train_config}",
        "--steps=30",
        f"--output_dir={run_dir}",
        "--policy.device=cpu",
    } == set(flags2)


def test_run_rejects_missing_dataset_and_conflicting_policy_resume_flags(
    started: list[tuple[str, str, list[str]]],
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="requires `dataset`"):
        LeRobotEngine.run({"policy": {"type": "act"}}, device="cpu")

    with pytest.raises(ValueError, match=r"Cannot specify both `policy\.path` and `policy\.type`"):
        LeRobotEngine.run(
            {"policy": {"type": "act", "path": "lerobot/act_pusht"}},
            dataset=tmp_path,
            output_dir=tmp_path,
            device="cpu",
        )

    with pytest.raises(ValueError, match=r"Cannot combine `resume=True` with `policy\.path`"):
        LeRobotEngine.run(
            {
                "resume": True,
                "config_path": "org/repo",
                "policy": {"path": "lerobot/act_pusht"},
            },
            device="cpu",
        )

    assert started == []

    # Unset optional fields (`None`) must not emit `--policy.path=null` / `--policy.type=null`.
    LeRobotEngine.run(
        {"policy": {"path": "lerobot/act_pusht", "type": None}, "config_path": None},
        dataset=tmp_path,
        output_dir=tmp_path,
        device="cpu",
    )
    ((_, _, flags),) = started
    assert "--policy.path=lerobot/act_pusht" in flags
    assert not any(flag.startswith(("--policy.type=", "--config_path=")) for flag in flags)


def test_export_bundle_raises_actionable_error_for_peft_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    peft_dir = tmp_path / "pretrained_model"
    peft_dir.mkdir()
    (peft_dir / "config.json").write_text(json.dumps({"type": "smolvla", "use_peft": True}), encoding="utf-8")
    (peft_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "base_model_name_or_path": "HuggingFaceVLA/smolvla_libero"}),
        encoding="utf-8",
    )
    (peft_dir / "adapter_model.safetensors").write_bytes(b"adapter")
    (peft_dir / "policy_preprocessor.json").write_text(json.dumps({"steps": []}), encoding="utf-8")
    (peft_dir / "policy_postprocessor.json").write_text(json.dumps({"steps": []}), encoding="utf-8")

    def fail_run_job(*args: object, **kwargs: object) -> dict[str, str]:
        del args, kwargs
        msg = "lerobot worker raised RuntimeError: size of tensor a (6) must match tensor b (8)"
        raise RuntimeError(msg)

    monkeypatch.setattr(lerobot_engine_module, "run_job", fail_run_job)

    with pytest.raises(RuntimeError, match=r"Failed to export PEFT/LoRA checkpoint.*base_model_name_or_path"):
        LeRobotEngine.export(peft_dir, tmp_path / "pkg_ov", backend="openvino")


class _ExportStoppedError(Exception):
    """Raised by the fake export worker once it has recorded its arguments."""


def _local_dataset(root: Path) -> Path:
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text("{}", encoding="utf-8")
    return root


def _export_argv(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    train_config: dict[str, object] | None,
    link_train_config: bool = False,
    hub_repo_id: str | None = None,
    **export_options: object,
) -> list[str]:
    """Export a minimal SmolVLA checkpoint, from the Hub if *hub_repo_id* is set, stopping where the export worker would start.

    Returns:
        The ``lerobot-export`` arguments the worker would get.
    """
    model_dir = tmp_path / "pretrained_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"type": "smolvla"}), encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"weights")
    (model_dir / "policy_preprocessor.json").write_text(json.dumps({"steps": []}), encoding="utf-8")
    (model_dir / "policy_postprocessor.json").write_text(json.dumps({"steps": []}), encoding="utf-8")
    if train_config is not None:
        train_config_file = tmp_path / "linked.json" if link_train_config else model_dir / "train_config.json"
        train_config_file.write_text(json.dumps(train_config), encoding="utf-8")
        if link_train_config:
            (model_dir / "train_config.json").symlink_to(train_config_file)
    if hub_repo_id is not None:
        monkeypatch.setattr("huggingface_hub.snapshot_download", lambda **_: str(model_dir))
    argv: list[str] = []

    def record_run_job(*args: object, **kwargs: object) -> dict[str, str]:
        del args
        job_kwargs = kwargs["kwargs"]
        assert isinstance(job_kwargs, dict)
        argv.extend(job_kwargs["argv"])
        raise _ExportStoppedError

    monkeypatch.setattr(lerobot_engine_module, "run_job", record_run_job)
    with pytest.raises(_ExportStoppedError):
        LeRobotEngine.export(hub_repo_id or model_dir, tmp_path / "pkg", backend="openvino", **export_options)
    return argv


def test_export_reads_robot_observations_from_the_recorded_training_dataset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A fine-tuned VLA's config.json keeps pretrained cameras; the training dataset gives the robot's."""
    dataset = _local_dataset(tmp_path / "datasets" / "so101")

    argv = _export_argv(
        monkeypatch,
        tmp_path,
        train_config={"dataset": {"repo_id": "local/so101", "root": str(dataset)}},
    )

    assert {"--dataset.repo_id=local", f"--dataset.root={dataset.resolve()}"} <= set(argv)


def test_export_falls_back_to_config_features_when_the_training_dataset_is_elsewhere(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    missing = tmp_path / "trained-on-another-machine"

    with caplog.at_level("WARNING"):
        argv = _export_argv(
            monkeypatch,
            tmp_path,
            train_config={"dataset": {"repo_id": "local/so101", "root": str(missing)}},
        )

    assert not any(flag.startswith("--dataset.") for flag in argv)
    assert str(missing) in caplog.text


@pytest.mark.parametrize(
    "train_config",
    [None, {"dataset": {"repo_id": "lerobot/pusht", "root": None}}, {"dataset": None}],
    ids=["no-train-config", "hub-dataset", "no-dataset"],
)
def test_export_without_a_local_training_dataset_passes_no_dataset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    train_config: dict[str, object] | None,
) -> None:
    argv = _export_argv(monkeypatch, tmp_path, train_config=train_config)

    assert not any(flag.startswith("--dataset.") for flag in argv)


@pytest.mark.parametrize("root", ["~no-such-user/so101", "x" * 5000], ids=["unknown-user", "name-too-long"])
def test_export_ignores_a_recorded_dataset_path_that_is_invalid(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    root: str,
) -> None:
    argv = _export_argv(monkeypatch, tmp_path, train_config={"dataset": {"repo_id": "local/so101", "root": root}})

    assert not any(flag.startswith("--dataset.") for flag in argv)


def test_export_ignores_a_recorded_directory_that_is_not_a_dataset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    folder = tmp_path / "not-a-dataset"
    folder.mkdir()

    with caplog.at_level("WARNING"):
        argv = _export_argv(
            monkeypatch,
            tmp_path,
            train_config={"dataset": {"repo_id": "local/so101", "root": str(folder)}},
        )

    assert not any(flag.startswith("--dataset.") for flag in argv)
    assert str(folder) in caplog.text


@pytest.mark.parametrize(
    "source",
    [{"hub_repo_id": "someone/smolvla"}, {"link_train_config": True}],
    ids=["hub-checkpoint", "linked-train-config"],
)
def test_export_does_not_follow_the_dataset_of_an_untrusted_train_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    source: dict[str, object],
) -> None:
    dataset = _local_dataset(tmp_path / "datasets" / "so101")

    argv = _export_argv(
        monkeypatch,
        tmp_path,
        train_config={"dataset": {"repo_id": "local/so101", "root": str(dataset)}},
        **source,
    )

    assert not any(flag.startswith("--dataset.") for flag in argv)


def test_export_follows_a_linked_training_dataset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    dataset = _local_dataset(tmp_path / "big-disk" / "so101")
    link = tmp_path / "so101"
    link.symlink_to(dataset, target_is_directory=True)

    argv = _export_argv(
        monkeypatch,
        tmp_path,
        train_config={"dataset": {"repo_id": "local/so101", "root": str(link)}},
    )

    assert f"--dataset.root={dataset.resolve()}" in argv


def test_export_dataset_option_wins_over_the_recorded_training_dataset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    recorded = _local_dataset(tmp_path / "recorded")

    argv = _export_argv(
        monkeypatch,
        tmp_path,
        train_config={"dataset": {"repo_id": "local/recorded", "root": str(recorded)}},
        dataset="lerobot/pusht",
    )

    assert "--dataset.repo_id=lerobot/pusht" in argv
    assert not any(flag.startswith("--dataset.root=") for flag in argv)


def test_new_runs_keep_the_policy_and_trackio_logs_off_the_hub_unless_settings_say_otherwise(
    started: list[tuple[str, str, list[str]]],
    tmp_path: Path,
) -> None:
    LeRobotEngine.run({"policy": {"type": "act"}}, dataset=tmp_path / "data", output_dir=tmp_path / "a", device="cpu")
    LeRobotEngine.run(
        {"policy": {"type": "act", "push_to_hub": True, "repo_id": "me/act"}, "trackio.push_to_hub": True},
        dataset=tmp_path / "data",
        output_dir=tmp_path / "b",
        device="cpu",
    )

    (_, _, defaults), (_, _, overridden) = started
    assert {"--policy.push_to_hub=false", "--trackio.push_to_hub=false"} <= set(defaults)
    assert {"--policy.push_to_hub=true", "--policy.repo_id=me/act", "--trackio.push_to_hub=true"} <= set(overridden)
    assert "--policy.push_to_hub=false" not in overridden
    assert "--trackio.push_to_hub=false" not in overridden


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"policy": {"push_to_hub": True}, "trackio": {"push_to_hub": True}}, set()),
        ({"policy": {"type": "act", "push_to_hub": True}}, {"--trackio.push_to_hub=false"}),
        ({"policy": {"type": "act"}, "trackio": None}, {"--policy.push_to_hub=false", "--trackio.push_to_hub=false"}),
        # LeRobot reads a config this process cannot, such as one on the Hub, so its settings stand.
        (None, set()),
    ],
)
def test_hub_defaults_do_not_override_a_config_file(
    started: list[tuple[str, str, list[str]]],
    tmp_path: Path,
    config: dict[str, object] | None,
    expected: set[str],
) -> None:
    config_path = "me/act"
    if config is not None:
        config_file = tmp_path / "train_config.json"
        config_file.write_text(json.dumps(config), encoding="utf-8")
        config_path = str(config_file)

    LeRobotEngine.run({"config_path": config_path}, dataset=tmp_path / "data", output_dir=tmp_path / "a", device="cpu")

    ((_, _, argv),) = started
    assert {flag for flag in argv if "push_to_hub" in flag} == expected


def test_lerobot_policies_discovery_is_torch_and_lerobot_free_in_clean_subprocess() -> None:
    code = (
        "import sys; "
        "from physicalai.engine import Engine; "
        "from physicalai_lerobot_policy_plugin.validation import REMOTE_CODE_POLICIES; "
        "engine_cls = Engine.get('lerobot'); "
        "policies = engine_cls.policies(); "
        "assert len(policies) >= 29 and set(REMOTE_CODE_POLICIES) <= set(policies); "
        "assert {'act', 'diffusion', 'smolvla', 'pi05', 'groot', 'xvla'} <= set(policies); "
        "assert set(engine_cls.capabilities('act').export_formats) == {'native', 'openvino', 'executorch_openvino'}; "
        "assert set(engine_cls.capabilities('groot').export_formats) == {'native', 'openvino', 'executorch_openvino'}; "
        "assert [env.name for env in engine_cls.environments()] == ['train', 'export']; "
        "heavy = ('torch', 'lerobot', 'lightning', 'transformers', 'diffusers', "
        "'physicalai.policies', 'physicalai.train'); "
        "bad = [m for m in sys.modules if any(m == h or m.startswith(h + '.') for h in heavy)]; "
        "assert not bad, bad"
    )
    result = subprocess.run([sys.executable, "-P", "-c", code], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr + result.stdout


def test_lerobot_policies_falls_back_to_locked_catalog_when_lerobot_unavailable() -> None:
    code = (
        "import importlib.util, sys; "
        "sys.modules['lerobot'] = None; "
        "sys.modules['torch'] = None; "
        "orig_find_spec = importlib.util.find_spec; "
        "importlib.util.find_spec = lambda name, *a, **kw: None if name == 'lerobot' else orig_find_spec(name, *a, **kw); "
        "from physicalai_lerobot_policy_plugin.engine import LeRobotEngine; "
        "from physicalai_lerobot_policy_plugin.validation import REMOTE_CODE_POLICIES; "
        "policies = LeRobotEngine.policies(); "
        "assert len(policies) == 31; "
        "assert {'act', 'diffusion', 'smolvla', 'pi05', 'xvla'} <= set(policies); "
        "assert set(REMOTE_CODE_POLICIES) <= set(policies); "
        "assert set(LeRobotEngine.capabilities('pi05').export_formats) == {'native', 'openvino', 'executorch_openvino'}; "
        "assert sys.modules['lerobot'] is None and sys.modules['torch'] is None"
    )
    result = subprocess.run([sys.executable, "-P", "-c", code], check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr + result.stdout


def test_lerobot_static_policy_catalog_matches_installed_registry_and_ast_guards(tmp_path: Path) -> None:
    import lerobot.policies  # noqa: F401
    from lerobot.configs.policies import PreTrainedConfig

    installed = sorted(k for k in PreTrainedConfig.get_known_choices() if isinstance(k, str))
    assert LeRobotEngine.policies() == installed
    assert list(lerobot_engine_module._LOCKED_POLICIES) == installed

    # AST scanner picks up PreTrainedConfig registrations (positional + keyword + dotted),
    # ignores other ChoiceRegistries, and ignores symlinks escaping the policies root.
    policies_root = tmp_path / "policies"
    (policies_root / "custom").mkdir(parents=True)
    (policies_root / "custom" / "configuration_custom.py").write_text(
        "\n".join([
            "@PreTrainedConfig.register_subclass('custom_a')",
            "class CustomAConfig: pass",
            "@cfg.PreTrainedConfig.register_subclass(name='custom_b')",
            "class CustomBConfig: pass",
            "@OptimizerConfig.register_subclass('ignored_opt')",
            "class IgnoredOpt: pass",
            "@PreTrainedConfig.register_subclass('../bad')",
            "class BadName: pass",
        ]),
        encoding="utf-8",
    )
    outside = tmp_path / "configuration_outside.py"
    outside.write_text("@PreTrainedConfig.register_subclass('escaped')\nclass Escaped: pass\n", encoding="utf-8")
    (policies_root / "custom" / "configuration_link.py").symlink_to(outside)

    scanned = lerobot_engine_module._scan_policy_dir(str(policies_root.resolve()))
    assert scanned == ("custom_a", "custom_b")
