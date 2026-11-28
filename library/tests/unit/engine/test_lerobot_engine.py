# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Public LeRobot engine contract tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from packaging.version import Version

pytest.importorskip("physicalai_lerobot_policy_plugin", reason="needs the lerobot extra: uv sync --extra lerobot")

from physicalai import isolate
from physicalai.engine import Engine, Run, TrainHooks, WorkerEnv, prune_prepared
from physicalai_lerobot_policy_plugin import engine as lerobot_engine_module
from physicalai_lerobot_policy_plugin.engine import LeRobotEngine, settings_to_flags


def test_lerobot_engine_is_discovered_as_an_engine_subclass() -> None:
    assert issubclass(LeRobotEngine, Engine)
    assert Engine.get("lerobot") is LeRobotEngine
    assert LeRobotEngine.framework == "lerobot"
    assert LeRobotEngine.env is not None
    assert LeRobotEngine.env.framework == "lerobot"


def test_lerobot_schema_and_policy_catalog_come_from_native_config_types() -> None:
    """LeRobot policies and schemas are derived from its config registry."""
    policies = LeRobotEngine.policies()
    schema = LeRobotEngine.config_schema("act")

    assert "act" in policies
    assert "diffusion" in policies
    assert "groot" in policies
    assert "xvla" in policies
    assert schema["title"] == "TrainPipelineConfig"
    assert schema["properties"]["policy"]["title"] == "ACTConfig"


def test_lerobot_cli_uses_native_device_for_worker_extra_and_passes_args_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The managed CLI runs lerobot-train through the worker script's native-CLI mode."""
    calls: list[tuple[list[str], bool, str | None]] = []
    prepared: list[str] = []

    def fake_interpreter_for(env: object, *, accelerator: str, interpreter: str | Path | None) -> Path:
        del env, interpreter
        prepared.append(accelerator)
        return Path("/env/bin/python")

    def fake_call(command: list[str], *, env: dict[str, str], shell: bool) -> int:
        calls.append((command, shell, env.get("PHYSICALAI_LEROBOT_NATIVE_CLI")))
        return 2

    monkeypatch.setattr(lerobot_engine_module, "interpreter_for", fake_interpreter_for)
    monkeypatch.setattr(lerobot_engine_module.subprocess, "call", fake_call)

    argv = ["--help", "--policy.device", "cuda", "--policy.type=act"]
    result = LeRobotEngine.cli(argv)

    assert result == 2
    assert prepared == ["cuda"]
    assert calls == [(["/env/bin/python", "-P", str(LeRobotEngine.env.worker), *argv], False, "1")]


def test_lerobot_cli_auto_selects_worker_extra_when_device_is_unspecified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected: list[str] = []

    def fake_resolve(accelerator: str, *, allowed: tuple[str, ...]) -> str:
        selected.append(accelerator)
        assert "cuda" in allowed
        return "cuda"

    def fake_interpreter_for(env: object, *, accelerator: str, interpreter: str | Path | None) -> Path:
        del env, interpreter
        assert accelerator == "cuda"
        return Path("/env/bin/python")

    monkeypatch.setattr(lerobot_engine_module, "resolve_accelerator", fake_resolve)
    monkeypatch.setattr(lerobot_engine_module, "interpreter_for", fake_interpreter_for)
    monkeypatch.setattr(lerobot_engine_module.subprocess, "call", lambda command, **_kwargs: 0)

    assert LeRobotEngine.cli(["--policy.type=act", "--steps=2"]) == 0
    assert selected == ["auto"]


def test_lerobot_cli_uses_native_config_device_to_select_worker_extra(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = tmp_path / "train_config.json"
    config.write_text('{"policy":{"type":"act","device":"xpu"}}', encoding="utf-8")
    prepared: list[str] = []
    def fake_interpreter_for(env: object, *, accelerator: str, interpreter: str | Path | None) -> Path:
        del env, interpreter
        prepared.append(accelerator)
        return Path("/env/bin/python")

    monkeypatch.setattr(lerobot_engine_module, "interpreter_for", fake_interpreter_for)
    monkeypatch.setattr(lerobot_engine_module.subprocess, "call", lambda command, **_kwargs: 0)

    assert LeRobotEngine.cli(["--config_path", str(config)]) == 0
    assert prepared == ["xpu"]


def test_lerobot_cli_uses_policy_path_config_to_select_worker_extra(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    policy_path = tmp_path / "pretrained_model"
    policy_path.mkdir()
    (policy_path / "config.json").write_text('{"type":"act","device":"xpu"}', encoding="utf-8")
    prepared: list[str] = []

    def fake_interpreter_for(env: object, *, accelerator: str, interpreter: str | Path | None) -> Path:
        del env, interpreter
        prepared.append(accelerator)
        return Path("/env/bin/python")

    monkeypatch.setattr(lerobot_engine_module, "interpreter_for", fake_interpreter_for)
    monkeypatch.setattr(lerobot_engine_module.subprocess, "call", lambda command, **_kwargs: 0)

    assert LeRobotEngine.cli(["--policy.path", str(policy_path)]) == 0
    assert prepared == ["xpu"]


def test_lerobot_cli_native_flag_overrides_device_in_config_without_rewriting_argv(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config = tmp_path / "train_config.json"
    config.write_text('{"policy":{"type":"act","device":"xpu"}}', encoding="utf-8")
    prepared: list[str] = []
    calls: list[list[str]] = []

    def fake_interpreter_for(env: object, *, accelerator: str, interpreter: str | Path | None) -> Path:
        del env, interpreter
        prepared.append(accelerator)
        return Path("/env/bin/python")

    def fake_call(command: list[str], **_kwargs: object) -> int:
        calls.append(command)
        return 0

    monkeypatch.setattr(lerobot_engine_module, "interpreter_for", fake_interpreter_for)
    monkeypatch.setattr(lerobot_engine_module.subprocess, "call", fake_call)
    argv = [f"--config_path={config}", "--policy.device=cuda"]

    assert LeRobotEngine.cli(argv) == 0
    assert prepared == ["cuda"]
    assert calls == [["/env/bin/python", "-P", str(LeRobotEngine.env.worker), *argv]]


def test_lerobot_constructor_no_longer_accepts_worker_accelerator() -> None:
    with pytest.raises(TypeError, match="accelerator"):
        LeRobotEngine(accelerator="xpu")


def test_lerobot_train_serializes_native_config_and_checks_exact_worker_version(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    config_file = tmp_path / "train_config.json"
    events: list[tuple[object, ...]] = []
    expected_run = Run(framework="lerobot", output_dir=tmp_path / "run", checkpoint=None)

    class _Policy:
        type = "act"
        device = "xpu"

    class _Config:
        policy = _Policy()
        steps = 4

        def save_pretrained(self, directory: Path) -> None:
            (directory / "train_config.json").write_text("{}", encoding="utf-8")
            events.append(("saved", directory))

    def fake_run_worker(
        env: object,
        args: list[str],
        *,
        device: str,
        hooks: TrainHooks | None,
        accelerator: str,
        interpreter: Path | None,
        expected_version: Version,
    ) -> Run:
        events.append(("run", env, args, device, hooks, accelerator, interpreter, expected_version))
        assert Path(args[0].partition("=")[2]).is_file()
        return expected_run

    hooks = object()
    monkeypatch.setattr(lerobot_engine_module, "_host_lerobot_version", lambda env: Version("0.6.1"))
    monkeypatch.setattr(lerobot_engine_module, "run_worker", fake_run_worker)

    result = LeRobotEngine().train(_Config(), hooks=hooks)  # type: ignore[arg-type]

    assert result is expected_run
    assert events[0][0] == "saved"
    assert events[1][0] == "run"
    assert events[1][3:] == ("xpu", hooks, "xpu", None, Version("0.6.1"))
    assert not config_file.exists()


def test_lerobot_train_auto_selects_a_matching_worker_for_unspecified_policy_device(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    events: list[tuple[str, str]] = []

    class _Policy:
        type = "act"
        device = None

    class _Config:
        policy = _Policy()

        def save_pretrained(self, directory: Path) -> None:
            (directory / "train_config.json").write_text("{}", encoding="utf-8")

    def fake_run_worker(
        env: object,
        args: list[str],
        *,
        device: str,
        hooks: TrainHooks | None,
        accelerator: str,
        interpreter: Path | None,
        expected_version: Version,
    ) -> Run:
        del env, args, hooks, interpreter, expected_version
        events.append((device, accelerator))
        return Run(framework="lerobot", output_dir=tmp_path / "run", checkpoint=None)

    def fake_resolve(requested: str, *, allowed: tuple[str, ...]) -> str:
        assert requested == "auto"
        assert "cuda" in allowed
        return "cuda"

    monkeypatch.setattr(lerobot_engine_module, "_host_lerobot_version", lambda env: Version("0.6.1"))
    monkeypatch.setattr(lerobot_engine_module, "resolve_accelerator", fake_resolve)
    monkeypatch.setattr(lerobot_engine_module, "run_worker", fake_run_worker)

    LeRobotEngine().train(_Config())  # type: ignore[arg-type]

    assert events == [("cuda", "cuda")]


def test_lerobot_run_overrides_dataset_output_and_device_settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[tuple[list[str], dict[str, object]]] = []
    expected_run = Run(framework="lerobot", output_dir=tmp_path / "run", checkpoint=None)

    def fake_run_worker(env: object, args: list[str], **kwargs: object) -> Run:
        del env
        calls.append((args, kwargs))
        return expected_run

    monkeypatch.setattr(lerobot_engine_module, "run_worker", fake_run_worker)
    settings = {
        "policy": {"type": "act", "device": "cuda"},
        "dataset": {"repo_id": "hub/repo", "root": "wrong"},
        "steps": 8,
    }

    result = LeRobotEngine.run(
        settings,
        dataset=tmp_path / "snapshot",
        output_dir=tmp_path / "output",
        device="cpu",
        interpreter=Path("/custom/python"),
    )

    assert result is expected_run
    args = calls[0][0]
    assert "--policy.type=act" in args
    assert "--steps=8" in args
    assert "--dataset.repo_id=local" in args
    assert f"--dataset.root={tmp_path / 'snapshot'}" in args
    assert f"--output_dir={tmp_path / 'output'}" in args
    assert "--policy.device=cpu" in args
    assert not any("hub/repo" in value or "wrong" in value or "cuda" in value for value in args)
    assert calls[0][1]["accelerator"] == "cpu"
    assert calls[0][1]["interpreter"] == Path("/custom/python")


def test_lerobot_run_auto_selects_device_and_matching_worker_extra(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[tuple[list[str], dict[str, object]]] = []
    expected_run = Run(framework="lerobot", output_dir=tmp_path / "run", checkpoint=None)

    def fake_run_worker(env: object, args: list[str], **kwargs: object) -> Run:
        del env
        calls.append((args, kwargs))
        return expected_run

    monkeypatch.setattr(lerobot_engine_module, "resolve_accelerator", lambda *_args, **_kwargs: "cuda")
    monkeypatch.setattr(lerobot_engine_module, "run_worker", fake_run_worker)

    result = LeRobotEngine.run(
        {"policy": {"type": "act"}},
        dataset=tmp_path / "snapshot",
        output_dir=tmp_path / "output",
        device="auto",
    )

    assert result is expected_run
    assert "--policy.device=cuda" in calls[0][0]
    assert calls[0][1]["device"] == "cuda"
    assert calls[0][1]["accelerator"] == "cuda"


def test_lerobot_run_auto_uses_native_settings_device_when_present(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[dict[str, object]] = []

    def fake_run_worker(env: object, args: list[str], **kwargs: object) -> Run:
        del env, args
        calls.append(kwargs)
        return Run(framework="lerobot", output_dir=tmp_path / "run", checkpoint=None)

    def fake_resolve(requested: str, *, allowed: tuple[str, ...]) -> str:
        assert requested == "cuda"
        assert "cuda" in allowed
        return "cuda"

    monkeypatch.setattr(lerobot_engine_module, "resolve_accelerator", fake_resolve)
    monkeypatch.setattr(lerobot_engine_module, "run_worker", fake_run_worker)

    LeRobotEngine.run(
        {"policy": {"type": "act", "device": "cuda"}},
        dataset=tmp_path / "snapshot",
        output_dir=tmp_path / "output",
        device="auto",
    )

    assert calls[0]["device"] == "cuda"
    assert calls[0]["accelerator"] == "cuda"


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


def test_lerobot_engine_import_does_not_import_training_dependencies() -> None:
    code = (
        "import sys; from physicalai_lerobot_policy_plugin.engine import LeRobotEngine; "
        "assert LeRobotEngine.framework == 'lerobot'; "
        "heavy = ('torch', 'lerobot', 'lightning'); "
        "assert not [name for name in sys.modules if any(name == item or name.startswith(item + '.') for item in heavy)]"
    )
    result = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)

    assert result.returncode == 0, result.stderr


def _capture_cli_environment(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Run ``LeRobotEngine.cli`` without a worker and record which environment it selects."""
    selected: list[str] = []

    def fake_interpreter_for(env: WorkerEnv, *, accelerator: str, interpreter: str | Path | None) -> Path:
        del accelerator, interpreter
        selected.append(env.name)
        return Path("/env/bin/python")

    monkeypatch.setattr(lerobot_engine_module, "interpreter_for", fake_interpreter_for)
    monkeypatch.setattr(lerobot_engine_module.subprocess, "call", lambda command, **_kwargs: 0)
    return selected


@pytest.mark.parametrize("policy_type", ["smolvla", "pi05", "act", "groot", "xvla", "molmoact2"])
def test_lerobot_cli_trains_all_policies_in_the_unified_environment(
    monkeypatch: pytest.MonkeyPatch,
    policy_type: str,
) -> None:
    selected = _capture_cli_environment(monkeypatch)

    assert LeRobotEngine.cli([f"--policy.type={policy_type}", "--policy.device=cpu"]) == 0
    assert selected == ["default"]


def test_lerobot_cli_reads_the_policy_type_of_a_local_checkpoint_and_train_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    selected = _capture_cli_environment(monkeypatch)
    checkpoint = tmp_path / "pretrained_model"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"type": "pi05", "device": "cpu"}', encoding="utf-8")
    train_config = tmp_path / "train_config.json"
    train_config.write_text('{"policy": {"type": "smolvla", "device": "cpu"}}', encoding="utf-8")

    assert LeRobotEngine.cli(["--policy.path", str(checkpoint)]) == 0
    assert LeRobotEngine.cli([f"--config_path={train_config}"]) == 0
    assert LeRobotEngine.cli([f"--policy.path={checkpoint}", "--policy.type=act"]) == 0
    assert selected == ["default", "default", "default"]


def test_lerobot_cli_reads_the_policy_type_of_a_hub_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import huggingface_hub

    selected = _capture_cli_environment(monkeypatch)
    config = tmp_path / "config.json"
    config.write_text('{"type": "smolvla"}', encoding="utf-8")
    downloads: list[tuple[str, str]] = []

    def fake_download(repo_id: str, filename: str) -> str:
        downloads.append((repo_id, filename))
        return str(config)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

    assert LeRobotEngine.cli(["--policy.path=lerobot/smolvla_base", "--policy.device=cpu"]) == 0
    assert downloads == [("lerobot/smolvla_base", "config.json")]
    assert selected == ["default"]


def test_lerobot_cli_rejects_a_hub_checkpoint_whose_type_it_cannot_read(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Without the policy type it cannot check the policy is supported, so it stops."""
    import huggingface_hub

    selected = _capture_cli_environment(monkeypatch)

    def unreachable(repo_id: str, filename: str) -> str:
        msg = f"offline: {repo_id}/{filename}"
        raise OSError(msg)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", unreachable)

    with pytest.raises(ValueError, match="Cannot determine the LeRobot policy type"):
        LeRobotEngine.cli(["--policy.path=lerobot/smolvla_base", "--policy.device=cpu"])
    assert selected == []
    assert "using the default LeRobot environment" in caplog.text


def test_lerobot_train_and_run_select_the_policys_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    selected: list[str] = []

    def fake_run_worker(env: WorkerEnv, *_args: object, **_kwargs: object) -> Run:
        selected.append(env.name)
        return Run(framework="lerobot", output_dir=tmp_path, checkpoint=None)

    class _Policy:
        type = "pi05"
        device = "cpu"

    class _Config:
        policy = _Policy()

        def save_pretrained(self, directory: Path) -> None:
            (directory / "train_config.json").write_text("{}", encoding="utf-8")

    versions: list[str] = []

    def fake_host_version(env: WorkerEnv) -> Version:
        versions.append(env.name)
        return Version("0.6.1")

    monkeypatch.setattr(lerobot_engine_module, "run_worker", fake_run_worker)
    monkeypatch.setattr(lerobot_engine_module, "_host_lerobot_version", fake_host_version)

    LeRobotEngine().train(_Config())  # type: ignore[arg-type]
    LeRobotEngine.run({"policy": {"type": "smolvla"}}, dataset=tmp_path, output_dir=tmp_path, device="cpu")
    LeRobotEngine.run({"policy": {"type": "act"}}, dataset=tmp_path, output_dir=tmp_path, device="cpu")

    assert versions == ["default"]
    assert selected == ["default", "default", "default"]


def test_lerobot_engine_lists_unified_default_and_export_environments() -> None:
    assert [env.name for env in LeRobotEngine.environments()] == ["default", "export"]


def test_lerobot_cli_with_an_interpreter_skips_managed_environment_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A user-managed interpreter bypasses environment selection, Hub lookups, and device checks."""
    calls: list[list[str]] = []

    def unexpected(*_args: object, **_kwargs: object) -> None:
        pytest.fail("A user-managed interpreter must not resolve managed environments.")

    def fake_call(command: list[str], *, shell: bool) -> int:
        assert not shell
        calls.append(command)
        return 0

    monkeypatch.setattr(lerobot_engine_module, "_hub_policy_type", unexpected)
    monkeypatch.setattr(lerobot_engine_module, "_resolve_worker_device", unexpected)
    monkeypatch.setattr(lerobot_engine_module, "interpreter_for", unexpected)
    monkeypatch.setattr(lerobot_engine_module.subprocess, "call", fake_call)

    argv = ["--policy.path=lerobot/smolvla_base", "--policy.device=mps"]
    assert LeRobotEngine.cli(argv, interpreter="/opt/lerobot/bin/python") == 0
    assert calls == [["/opt/lerobot/bin/lerobot-train", *argv]]


@pytest.mark.parametrize(
    "settings",
    [
        {"policy": {"type": "smolvla", "device": "cpu"}},
        {"policy.type": "smolvla", "policy.device": "cpu"},
    ],
    ids=["nested", "dotted"],
)
def test_lerobot_run_reads_policy_and_device_from_nested_or_dotted_settings(
    settings: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    selected: list[tuple[str, str]] = []

    def fake_run_worker(env: WorkerEnv, *_args: object, **kwargs: object) -> Run:
        selected.append((env.name, str(kwargs["device"])))
        return Run(framework="lerobot", output_dir=tmp_path, checkpoint=None)

    monkeypatch.setattr(lerobot_engine_module, "run_worker", fake_run_worker)

    LeRobotEngine.run(settings, dataset=tmp_path, output_dir=tmp_path, device="auto")

    assert selected == [("default", "cpu")]


@pytest.mark.parametrize("policy_type", ["pi0", "pi0_fast", "molmoact2", "groot", "wall_x", "xvla"])
def test_lerobot_unlocks_all_registered_policies(
    monkeypatch: pytest.MonkeyPatch,
    policy_type: str,
    tmp_path: Path,
) -> None:
    selected = _capture_cli_environment(monkeypatch)
    worker_envs: list[str] = []

    def fake_run_worker(env: WorkerEnv, *_args: object, **_kwargs: object) -> Run:
        worker_envs.append(env.name)
        return Run(framework="lerobot", output_dir=tmp_path, checkpoint=None)

    monkeypatch.setattr(lerobot_engine_module, "run_worker", fake_run_worker)
    monkeypatch.setattr(lerobot_engine_module, "_host_lerobot_version", lambda _env: Version("0.7.0"))

    class _Policy:
        type = policy_type
        device = "cpu"

    class _Config:
        policy = _Policy()

        def save_pretrained(self, directory: Path) -> None:
            (directory / "train_config.json").write_text("{}", encoding="utf-8")

    assert LeRobotEngine.cli([f"--policy.type={policy_type}", "--policy.device=cpu"]) == 0
    LeRobotEngine().train(_Config())  # type: ignore[arg-type]
    LeRobotEngine.run({"policy": {"type": policy_type}}, dataset=tmp_path, output_dir=tmp_path, device="cpu")
    assert selected == ["default"]
    assert worker_envs == ["default", "default"]
    assert policy_type in LeRobotEngine.policies()


def test_lerobot_help_needs_no_policy_type(monkeypatch: pytest.MonkeyPatch) -> None:
    selected = _capture_cli_environment(monkeypatch)

    assert LeRobotEngine.cli(["--help"]) == 0
    assert selected == ["default"]


def test_lerobot_rejects_invalid_policy_identifiers_before_starting_a_worker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    selected = _capture_cli_environment(monkeypatch)
    invalid = tmp_path / "bad_policy"
    invalid.mkdir()
    (invalid / "config.json").write_text('{"type": "../escape"}', encoding="utf-8")

    with pytest.raises(ValueError, match="must match"):
        LeRobotEngine.cli(["--policy.type=act", f"--policy.path={invalid}", "--policy.device=cpu"])
    with pytest.raises(ValueError, match="must match"):
        LeRobotEngine.run(
            {"policy": {"type": "act", "path": str(invalid)}},
            dataset=tmp_path,
            output_dir=tmp_path,
            device="cpu",
        )
    with pytest.raises(ValueError, match="must match"):
        LeRobotEngine.cli(["--job_name", "--help", "--policy.type=../escape"])
    assert selected == []


def test_lerobot_rejects_reward_model_training_before_starting_a_worker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """LeRobot trains a configured reward model instead of the policy, so a reward model is rejected."""
    cli_environments = _capture_cli_environment(monkeypatch)
    worker_environments: list[str] = []

    def fake_run_worker(env: WorkerEnv, *_args: object, **_kwargs: object) -> Run:
        worker_environments.append(env.name)
        return Run(framework="lerobot", output_dir=tmp_path, checkpoint=None)

    monkeypatch.setattr(lerobot_engine_module, "run_worker", fake_run_worker)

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
    assert cli_environments == []
    assert worker_environments == []

    # A schema-driven form may send an unset reward model; that still trains the policy.
    LeRobotEngine.run(
        {"policy": {"type": "act"}, "reward_model": None},
        dataset=tmp_path,
        output_dir=tmp_path,
        device="cpu",
    )
    assert worker_environments == ["default"]


def test_all_policies_resolve_to_unified_default_environment() -> None:
    """All LeRobot 0.7 policies share the single unified default training environment."""
    assert LeRobotEngine.environment_for_policy("pi0").name == "default"
    assert LeRobotEngine.environment_for_policy("molmoact2").name == "default"
    assert LeRobotEngine.environment_for_policy("groot").name == "default"


def test_prune_removes_retired_per_family_environments_and_keeps_unified_default_and_export(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Pruning via isolate labels cleans up retired smolvla/pi/molmoact2 caches and keeps current envs."""
    default_env = LeRobotEngine.environment()
    export_env = LeRobotEngine.environment("openvino")

    def entry(index: int, labels: dict[str, str]) -> isolate.PreparedEnvironment:
        return isolate.PreparedEnvironment(
            path=tmp_path / (str(index) * 64),
            key=str(index) * 64,
            profile=isolate.SyncProfile(),
            labels=labels,
        )

    def labels_for(name: str, key: str, accelerator: str = "cpu") -> dict[str, str]:
        return {
            "engine.framework": "lerobot",
            "engine.name": name,
            "engine.accelerator": accelerator,
            "engine.key": key,
            "engine.distribution": default_env.distribution,
        }

    current_default = entry(1, labels_for("default", default_env.key(), accelerator="cuda"))
    current_export = entry(2, labels_for("export", export_env.key(), accelerator="cpu"))
    retired_smolvla = entry(3, labels_for("smolvla", "a" * 64, accelerator="cuda"))
    retired_pi = entry(4, labels_for("pi", "b" * 64, accelerator="cuda"))
    stale_default = entry(5, labels_for("default", "c" * 64, accelerator="cuda"))
    runtime_only = entry(6, {})

    removed: list[isolate.PreparedEnvironment] = []
    monkeypatch.setattr(
        isolate,
        "list_prepared",
        lambda: [current_default, current_export, retired_smolvla, retired_pi, stale_default, runtime_only],
    )
    monkeypatch.setattr(isolate, "remove_prepared", removed.append)

    pruned = prune_prepared(LeRobotEngine.environments())

    expected = sorted([retired_smolvla.path, retired_pi.path, stale_default.path])
    assert pruned == expected
    assert sorted(item.path for item in removed) == expected
