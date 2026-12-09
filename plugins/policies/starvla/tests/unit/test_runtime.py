# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Observation mappings and flat StarVLARuntimeAdapter lifecycle with a real tiny worker process."""

import dataclasses
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from physicalai.inference import InferenceModel
from physicalai.inference.manifest import ComponentSpec, Manifest, ModelSpec, PolicySpec
from physicalai.isolate import Environment, Worker

from physicalai_starvla_policy_plugin import envs as environments
from physicalai_starvla_policy_plugin.runtime import native as runtime
from physicalai_starvla_policy_plugin.runtime.descriptor import ARTIFACT, IoSpec

_STANDIN_INFER_WORKER = """
from __future__ import annotations

import os
import numpy as np


class InferenceHandler:
    def __init__(self) -> None:
        self.mapping = None
        self.env_seen = None
        self.resets = 0

    def load(self, artifact: str, descriptor: dict, device: str) -> dict:
        del artifact, device
        if descriptor.get("unnorm_key") == "boom":
            msg = "simulated worker load failure"
            raise RuntimeError(msg)
        self.mapping = descriptor["io"]["action"]
        self.env_seen = {
            "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
            "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
        }
        return {"env": self.env_seen}

    def predict(
        self,
        video: dict[str, np.ndarray],
        state: dict[str, np.ndarray],
        task: str,
        seed: int | None = None,
    ) -> dict:
        del video, state, task
        value = 0 if seed is None else seed
        return {
            "actions": {
                key: np.full((2, end - start), value, dtype=np.float32)
                for key, (start, end) in self.mapping.items()
            },
        }

    def reset(self) -> dict:
        self.resets += 1
        return {"resets": self.resets}
"""


@pytest.fixture
def observation() -> dict:
    return {
        "images": {"front": np.zeros((8, 9, 3), np.uint8)},
        "observation.images.wrist": np.ones((3, 8, 9), np.float32),
        "state": np.array([0.1, 0.2], np.float32),
        "task": ["pick"],
    }


def test_observation(io: IoSpec, observation: dict) -> None:
    result = runtime.to_observation(observation, io)
    assert result["video"]["video.wrist"].shape == (8, 9, 3)
    assert result["video"]["video.wrist"].max() == 255
    np.testing.assert_allclose(result["state"]["state.arm"], [[0.1, 0.2]])
    assert result["task"] == "pick"


@pytest.mark.parametrize("field", ["state", "task", "images"])
def test_missing_observation(io: IoSpec, observation: dict, field: str) -> None:
    del observation[field]
    with pytest.raises((KeyError, ValueError)):
        runtime.to_observation(observation, io)


@pytest.mark.parametrize("task", [None, 123, ["a", "b"]])
def test_invalid_task_raises_value_error(io: IoSpec, observation: dict, task: object) -> None:
    observation["task"] = task
    with pytest.raises(ValueError, match="task instruction string"):
        runtime.to_observation(observation, io)


@pytest.mark.parametrize("image", [np.zeros((2, 2)), np.full((2, 2, 3), np.nan), np.full((2, 2, 3), 2.0)])
def test_bad_image(io: IoSpec, observation: dict, image: np.ndarray) -> None:
    observation["images"]["front"] = image
    with pytest.raises(ValueError, match=r"images|Images"):
        runtime.to_observation(observation, io)


def test_action_mapping(io: IoSpec) -> None:
    result = runtime.flatten_actions({"action.arm": np.ones((2, 2)), "action.gripper": np.full((2, 1), 9)}, io)
    assert result.shape == (1, 2, 3)
    np.testing.assert_array_equal(result[0, 0], [9, 1, 1])
    with pytest.raises(ValueError, match="horizons"):
        runtime.flatten_actions({"action.arm": np.zeros((1, 2)), "action.gripper": np.zeros((2, 1))}, io)
    with pytest.raises(ValueError, match="shape or values"):
        runtime.flatten_actions({"action.arm": np.full((2, 2), np.nan), "action.gripper": np.zeros((2, 1))}, io)
    with pytest.raises(ValueError, match="action keys"):
        runtime.flatten_actions(
            {"action.arm": np.ones((2, 2)), "action.gripper": np.ones((2, 1)), "action.extra": np.ones((2, 1))},
            io,
        )


@pytest.fixture
def standin_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    worker_dir = tmp_path / "standin_worker"
    worker_dir.mkdir()
    (worker_dir / "starvla_infer_worker.py").write_text(_STANDIN_INFER_WORKER, encoding="utf-8")
    monkeypatch.setattr(runtime.StarVLARuntimeAdapter, "entrypoint", worker_dir)
    original_package_env = runtime.package_environment

    def spec_without_package(descriptor: dict) -> environments.PolicyEnvironment:
        # Clear package verification only because the host test venv does not install `starvla`.
        spec = original_package_env(descriptor)
        env = spec.env
        return dataclasses.replace(
            spec,
            env=Environment(
                source=env.source,
                profile=env.profile,
                name=env.name,
                owner=env.owner,
                distribution=env.distribution,
                package=None,
            ),
        )

    monkeypatch.setattr(runtime, "package_environment", spec_without_package)
    return worker_dir


def test_runtime_manifest_load_predict_reset(package: Path, standin_worker: Path, observation: dict) -> None:
    del standin_worker
    model = InferenceModel(package, device="cuda", seed=10, interpreter=sys.executable)
    try:
        assert model.adapter.model == {"env": {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}}
        first = model(observation)["action"]
        second = model(observation)["action"]
        assert first.shape == (1, 2, 3)
        assert first.max() == 10
        assert second.max() == 11
        model.reset()
        np.testing.assert_array_equal(first, model(observation)["action"])
        model.reset()
        assert model.predict_action_chunk(observation).shape == (2, 3)
    finally:
        model.close()
    assert model.adapter._worker is None


@pytest.mark.parametrize(
    "legacy_callback",
    [False, True],
    ids=["no-callbacks", "legacy-reset-callback"],
)
def test_inference_model_reset_calls_adapter_reset_once(
    package: Path,
    standin_worker: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    legacy_callback: bool,
) -> None:
    """``InferenceModel.reset()`` calls ``adapter.reset()`` once even on legacy manifests with StarVLAResetCallback."""
    del standin_worker
    callbacks = (
        [ComponentSpec(class_path="physicalai_starvla_policy_plugin.runtime.StarVLAResetCallback")]
        if legacy_callback
        else []
    )
    Manifest(
        policy=PolicySpec(name="QwenGR00T"),
        model=ModelSpec(artifacts={"starvla": ARTIFACT}, callbacks=callbacks),
    ).save(package / "manifest.json")

    with InferenceModel(package, device="cuda", seed=5, interpreter=sys.executable) as model:
        reset_spy = Mock(wraps=model.adapter.reset)
        monkeypatch.setattr(model.adapter, "reset", reset_spy)
        worker_call_spy = Mock(wraps=model.adapter._worker.call)
        monkeypatch.setattr(model.adapter._worker, "call", worker_call_spy)

        model.reset()

        assert reset_spy.call_count == 1
        assert [call.args[0] for call in worker_call_spy.call_args_list] == ["reset"]


def test_atomic_reload_failure_preserves_existing_worker(
    package: Path,
    standin_worker: Path,
    observation: dict,
    tmp_path: Path,
) -> None:
    """A failed reload closes the new worker and keeps the previously loaded worker usable."""
    del standin_worker
    bad_artifact = tmp_path / "bad.starvla"
    bad_artifact.mkdir()
    # Copy descriptor from package with unnorm_key="boom" so the stand-in worker fails inside load().
    import shutil  # ruff: ignore[import-outside-top-level]

    shutil.copytree(package / ARTIFACT, bad_artifact, dirs_exist_ok=True)
    desc_path = bad_artifact / "package.json"
    desc = json.loads(desc_path.read_text())
    desc["unnorm_key"] = "boom"
    desc_path.write_text(json.dumps(desc))

    with runtime.StarVLARuntimeAdapter(device="cuda", seed=7, interpreter=sys.executable) as adapter:
        adapter.load(package / ARTIFACT)
        original_worker = adapter._worker
        before = adapter.predict(observation)["action"]
        assert before.max() == 7

        with pytest.raises(RuntimeError, match="simulated worker load failure"):
            adapter.load(bad_artifact)

        assert adapter._worker is original_worker
        assert not original_worker.closed
        after = adapter.predict(observation)["action"]
        assert after.max() == 8
    assert adapter._worker is None
    assert original_worker.closed


def test_packages_with_other_pins_are_refused_before_prepare(
    package: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    descriptor_path = package / ARTIFACT / "package.json"
    data = json.loads(descriptor_path.read_text())
    data["environment"]["lock_sha256"] = "0" * 64
    descriptor_path.write_text(json.dumps(data))
    monkeypatch.setattr(Environment, "prepare", pytest.fail)

    with pytest.raises(ValueError, match="pins differ"):
        runtime.StarVLARuntimeAdapter().load(package / ARTIFACT)


@pytest.mark.parametrize(
    ("requested", "expected_device"),
    [
        ("gpu", "cuda"),
        ("GPU", "cuda"),
        ("gpu:1", "cuda:1"),
        ("cuda", "cuda"),
        ("cuda:0", "cuda:0"),
        ("CUDA:2", "cuda:2"),
        ("auto", "auto"),
    ],
)
def test_runtime_adapter_normalizes_gpu_device_for_worker(
    package: Path,
    standin_worker: Path,
    monkeypatch: pytest.MonkeyPatch,
    requested: str,
    expected_device: str,
) -> None:
    del standin_worker
    seen_devices: list[str] = []
    original_call = Worker.call

    def spy_call(self: Worker, method: str, *args: object, **kwargs: object) -> object:
        if method == "load":
            seen_devices.append(str(kwargs["device"]))
        return original_call(self, method, *args, **kwargs)

    monkeypatch.setattr(Worker, "call", spy_call)
    with runtime.StarVLARuntimeAdapter(device=requested, interpreter=sys.executable) as adapter:
        adapter.load(package / ARTIFACT)
    assert seen_devices == [expected_device]
