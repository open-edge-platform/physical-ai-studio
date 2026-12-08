# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""LeRobot engine trust boundaries: settings, environment selection and the policy allowlist.

Training, packaging and loading through a real worker environment are covered by
``tests/regression/test_plugin.py``. These tests stop before a worker starts.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("physicalai_lerobot_policy_plugin", reason="needs the lerobot extra: uv sync --extra lerobot")

from physicalai.engine import Engine, Environment, Run
from physicalai_lerobot_policy_plugin import engine as lerobot_engine_module
from physicalai_lerobot_policy_plugin.engine import LeRobotEngine, settings_to_flags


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


def test_lerobot_engine_is_discovered_with_native_policies_and_schema() -> None:
    schema = LeRobotEngine.config_schema("act")

    assert Engine.get("lerobot") is LeRobotEngine
    assert {"act", "diffusion"} <= set(LeRobotEngine.policies())
    assert "groot" not in LeRobotEngine.policies()
    assert schema["title"] == "TrainPipelineConfig"
    assert schema["properties"]["policy"]["title"] == "ACTConfig"
    assert [env.name for env in LeRobotEngine.environments()] == ["default", "smolvla", "pi", "molmoact2"]
    # Families that are not supported yet keep their declared environments.
    assert LeRobotEngine.environment_for_policy("pi0").name == "pi"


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
    assert (environment, device) == ("smolvla", "cpu")
    assert {"--dataset.repo_id=local", f"--dataset.root={tmp_path / 'data'}", f"--output_dir={tmp_path / 'out'}"} <= set(flags)
    assert not any("hub/repo" in flag or "wrong" in flag for flag in flags)


@pytest.mark.parametrize(
    ("policy_type", "environment"),
    [("smolvla", "smolvla"), ("pi05", "pi"), ("act", "default")],
)
def test_cli_trains_each_policy_family_in_its_own_environment(
    started: list[tuple[str, str, list[str]]],
    policy_type: str,
    environment: str,
) -> None:
    argv = [f"--policy.type={policy_type}", "--policy.device=cpu"]

    assert LeRobotEngine.cli(argv) == 0
    assert started == [(environment, "cpu", argv)]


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
    assert [call[:2] for call in started] == [("pi", "xpu"), ("smolvla", "xpu"), ("pi", "cpu")]


def test_cli_reads_the_policy_type_of_a_hub_checkpoint(
    started: list[tuple[str, str, list[str]]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import huggingface_hub

    config = tmp_path / "config.json"
    config.write_text('{"type": "smolvla"}', encoding="utf-8")
    downloads: list[tuple[str, str]] = []

    def fake_download(repo_id: str, filename: str) -> str:
        downloads.append((repo_id, filename))
        return str(config)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)

    assert LeRobotEngine.cli(["--policy.path=lerobot/smolvla_base", "--policy.device=cpu"]) == 0
    assert downloads == [("lerobot/smolvla_base", "config.json")]
    assert [call[0] for call in started] == ["smolvla"]


def test_cli_rejects_a_hub_checkpoint_whose_type_it_cannot_read(
    started: list[tuple[str, str, list[str]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the policy type it cannot check the policy is supported, so it stops."""
    import huggingface_hub

    def unreachable(repo_id: str, filename: str) -> str:
        msg = f"offline: {repo_id}/{filename}"
        raise OSError(msg)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", unreachable)

    with pytest.raises(ValueError, match="Cannot determine the LeRobot policy type"):
        LeRobotEngine.cli(["--policy.path=lerobot/smolvla_base", "--policy.device=cpu"])
    assert started == []


@pytest.mark.parametrize("policy_type", ["pi0", "pi0_fast", "molmoact2", "groot", "wall_x"])
def test_unsupported_policies_are_rejected_before_a_worker_starts(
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
            pytest.fail("An unsupported policy must not be serialized.")

    match = f"LeRobot policy '{policy_type}' is not supported"
    with pytest.raises(ValueError, match=match):
        LeRobotEngine.cli([f"--policy.type={policy_type}", "--policy.device=cpu"])
    with pytest.raises(ValueError, match=match):
        LeRobotEngine().train(_Config())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=match):
        LeRobotEngine.run({"policy": {"type": policy_type}}, dataset=tmp_path, output_dir=tmp_path, device="cpu")
    assert started == []
    assert policy_type not in LeRobotEngine.policies()


def test_policy_path_and_help_cannot_bypass_the_allowlist(
    started: list[tuple[str, str, list[str]]],
    tmp_path: Path,
) -> None:
    groot = tmp_path / "groot"
    groot.mkdir()
    (groot / "config.json").write_text('{"type": "groot"}', encoding="utf-8")

    with pytest.raises(ValueError, match="LeRobot policy 'groot' is not supported"):
        LeRobotEngine.cli(["--policy.type=act", f"--policy.path={groot}", "--policy.device=cpu"])
    with pytest.raises(ValueError, match="LeRobot policy 'groot' is not supported"):
        LeRobotEngine.run({"policy": {"type": "act", "path": str(groot)}}, dataset=tmp_path, output_dir=tmp_path, device="cpu")
    with pytest.raises(ValueError, match="LeRobot policy 'groot' is not supported"):
        LeRobotEngine.cli(["--job_name", "--help", "--policy.type=groot"])
    assert started == []
    # Plain help needs no policy type.
    assert LeRobotEngine.cli(["--help"]) == 0
    assert [call[0] for call in started] == ["default"]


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
    LeRobotEngine.run({"policy": {"type": "act"}, "reward_model": None}, dataset=tmp_path, output_dir=tmp_path, device="cpu")
    assert [call[0] for call in started] == ["default"]
