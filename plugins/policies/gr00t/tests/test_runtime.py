# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit and stand-in-process tests for the GR00T RuntimeAdapter."""

from __future__ import annotations

import json
import logging
import os
import subprocess  # ruff: ignore[suspicious-subprocess-import]  # Fresh-interpreter regression test.
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from physicalai.benchmark.performance.inference_benchmark import InferenceLatencyBenchmark
from physicalai.inference.adapters.base import RuntimeAdapter
from physicalai.inference.manifest import Manifest, ModelSpec, PolicySpec
from physicalai.inference.model import InferenceModel
from physicalai.inference.utils import pack_action_chunk, split_observation
from physicalai.isolate import Environment

from physicalai_gr00t_policy_plugin import envs
from physicalai_gr00t_policy_plugin.engine import Gr00tEngine
from physicalai_gr00t_policy_plugin.runtime import adapter as adapter_mod
from physicalai_gr00t_policy_plugin.runtime import descriptor as descriptor_mod
from physicalai_gr00t_policy_plugin.runtime.descriptor import IoSpec

SPEC = IoSpec(
    cameras={"image": "front", "wrist_image": "wrist"},
    state={"x": (0, 1), "gripper": (1, 3)},
    action={"x": (0, 1), "gripper": (1, 2)},
)


_STANDIN_INFER_WORKER = """
from __future__ import annotations

import os
import numpy as np


class InferenceServer:
    def __init__(self) -> None:
        self.load_args = None
        self.resets = 0
        self.seeds = []

    def load(
        self,
        format: str,
        path: str,
        embodiment_tag: str,
        device: str = "auto",
        static_shape: bool = False,
        cache_dir: str | None = None,
    ) -> dict:
        self.load_args = {
            "format": format,
            "path": path,
            "embodiment_tag": embodiment_tag,
            "device": device,
            "static_shape": static_shape,
            "cache_dir": cache_dir,
            "project": os.environ.get("PHYSICALAI_WORKER_PROJECT"),
            "pgid": os.getpgid(0),
        }
        action_keys = ["x", "y"] if embodiment_tag == "bad_modalities" else ["x", "gripper"]
        return {
            "device": "CPU" if format == "openvino" else "cuda",
            "load_seconds": 0.1,
            "video_keys": ["image", "wrist_image"],
            "state_keys": ["x", "gripper"],
            "action_keys": action_keys,
            "video_horizon": 1,
            "state_horizon": 1,
            "load_args": self.load_args,
        }

    def predict(
        self,
        video: dict[str, np.ndarray],
        state: dict[str, np.ndarray],
        task: str,
        seed: int | None = None,
    ) -> dict:
        self.seeds.append(seed)
        seed_val = float(-1 if seed is None else seed)
        # Encode seed in x and reset count in gripper so host tests can verify both over PAI1.
        assert set(video) == {"image", "wrist_image"}, f"Unexpected video keys: {sorted(video)}"
        return {
            "actions": {
                "x": np.full((2, 1), seed_val, dtype=np.float32),
                "gripper": np.full((2, 1), float(self.resets), dtype=np.float32),
            },
            "latency_seconds": 0.01,
        }

    def reset(self) -> None:
        self.resets += 1
"""


def _write_artifact(
    root: Path,
    *,
    fmt: str = "native",
    embodiment_tag: str = "libero_sim",
    env_record: dict[str, Any] | None = None,
    backbone_override: bool = True,
    io: IoSpec = SPEC,
) -> Path:
    model_dir = "openvino" if fmt == "openvino" else "model"
    (root / model_dir).mkdir(parents=True, exist_ok=True)
    default_env = envs.OPENVINO if fmt == "openvino" else envs.NATIVE
    descriptor = {
        "format_version": 1,
        "policy": "gr00t_n1d7",
        "format": fmt,
        "model_dir": model_dir,
        "embodiment_tag": embodiment_tag,
        "io": io.to_dict(),
        "environment": env_record if env_record is not None else envs.provenance(default_env),
        "backbone_source": "Qwen/Qwen3-VL-2B-Instruct",
        "backbone_override": backbone_override,
    }
    (root / descriptor_mod.DESCRIPTOR_NAME).write_text(json.dumps(descriptor), encoding="utf-8")
    return root


def _standin_adapter_class(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> type[adapter_mod.Gr00tRuntimeAdapter]:
    worker_dir = tmp_path / "standin_worker"
    worker_dir.mkdir(exist_ok=True)
    (worker_dir / "gr00t_infer_worker.py").write_text(_STANDIN_INFER_WORKER, encoding="utf-8")

    real_match = envs.match_package_environment

    def _match_without_gr00t_package(record: dict[str, Any]) -> Environment:
        # Clear package verification only because the host test venv does not install `gr00t`.
        env = real_match(record)
        return Environment(
            source=env.source,
            profile=env.profile,
            name=env.name,
            owner=env.owner,
            distribution=env.distribution,
            package=None,
        )

    monkeypatch.setattr(envs, "match_package_environment", _match_without_gr00t_package)

    class _StandInAdapter(adapter_mod.Gr00tRuntimeAdapter):
        entrypoint = worker_dir

    return _StandInAdapter


def test_runtime_observations_become_gr00t_modalities() -> None:
    front = np.full((4, 5, 3), 7, dtype=np.uint8)
    wrist_chw = np.full((3, 4, 5), 0.5, dtype=np.float32)
    observation = split_observation(
        {
            "images": {"front": front},
            "observation.images.wrist": wrist_chw,
            "state": np.array([0.1, 0.2, 0.3], dtype=np.float64),
            "task": ["stack the cups"],
        },
        SPEC,
    )
    assert observation["video"]["image"].shape == (4, 5, 3)
    np.testing.assert_array_equal(observation["video"]["image"], front)
    assert observation["video"]["wrist_image"].dtype == np.uint8
    assert observation["video"]["wrist_image"].shape == (4, 5, 3)
    assert int(observation["video"]["wrist_image"].max()) == 128
    np.testing.assert_allclose(observation["state"]["gripper"], [[0.2, 0.3]])
    assert observation["state"]["x"].dtype == np.float32
    assert observation["task"] == "stack the cups"


def test_a_single_camera_image_feeds_the_only_mapped_camera() -> None:
    spec = IoSpec(cameras={"image": "front"}, state=SPEC.state, action=SPEC.action)
    front = np.full((1, 4, 5, 3), 9, dtype=np.uint8)
    observation = split_observation(
        {"images": front, "state": np.zeros((1, 3)), "task": ["t"]},
        spec,
    )
    assert observation["video"]["image"].shape == (4, 5, 3)
    np.testing.assert_array_equal(observation["video"]["image"], front[0])


@pytest.mark.parametrize(
    ("inputs", "error", "match"),
    [
        ({"images": {"front": np.zeros((2, 2, 3), np.uint8)}, "state": np.zeros(3), "task": "t"}, KeyError, "wrist"),
        ({"images": np.zeros((2, 2, 3), np.uint8), "state": np.zeros(3), "task": "t"}, KeyError, "front"),
        (
            {"images": {"front": np.zeros((2, 2, 3), np.uint8), "wrist": np.zeros((2, 2, 3), np.uint8)}, "task": "t"},
            KeyError,
            "state",
        ),
        (
            {
                "images": {"front": np.zeros((2, 2, 3), np.uint8), "wrist": np.zeros((2, 2, 3), np.uint8)},
                "state": np.zeros(2),
                "task": "t",
            },
            ValueError,
            "covering 3 values",
        ),
    ],
)
def test_incomplete_observations_are_rejected(inputs: dict, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        split_observation(inputs, SPEC)


def test_actions_are_flattened_by_their_modality_slices() -> None:
    chunk = pack_action_chunk(
        {"gripper": np.full((4, 1), 9.0, dtype=np.float32), "x": np.arange(4, dtype=np.float32)[:, None]},
        SPEC,
    )
    assert chunk.shape == (1, 4, 2)
    np.testing.assert_array_equal(chunk[0, :, 0], [0, 1, 2, 3])
    np.testing.assert_array_equal(chunk[0, :, 1], [9, 9, 9, 9])
    with pytest.raises(ValueError, match="expected"):
        pack_action_chunk({"x": np.zeros((4, 1)), "gripper": np.zeros((4, 2))}, SPEC)


def test_adapter_declarations_and_load_guard() -> None:
    assert issubclass(adapter_mod.Gr00tRuntimeAdapter, RuntimeAdapter)
    assert adapter_mod.Gr00tRuntimeAdapter.entrypoint == envs.WORKER_DIR
    assert adapter_mod.Gr00tRuntimeAdapter.handler == "gr00t_infer_worker:InferenceServer"

    adapter = adapter_mod.Gr00tRuntimeAdapter()
    assert adapter.input_names == []
    assert adapter.output_names == ["action"]
    assert adapter.default_device() == "auto"
    with pytest.raises(RuntimeError, match="not loaded"):
        adapter.predict({})


def test_standin_worker_lifecycle_seed_replay_and_reset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    artifact = _write_artifact(tmp_path / descriptor_mod.ARTIFACT_NAME)
    checkout = tmp_path / "checkout"
    adapter_cls = _standin_adapter_class(tmp_path, monkeypatch)

    observation = {
        "images": {"front": np.zeros((2, 2, 3), np.uint8), "wrist": np.zeros((2, 2, 3), np.uint8)},
        "state": np.zeros(3, np.float32),
        "task": "stack the cups",
    }
    with adapter_cls(interpreter=sys.executable, project=checkout, seed=10) as adapter:
        with caplog.at_level(logging.WARNING):
            adapter.load(artifact)
        assert "development backbone source" in caplog.text
        assert adapter.model_info is not None
        load_args = adapter.model_info["load_args"]
        assert load_args["format"] == "native"
        assert load_args["path"] == str((artifact / "model").resolve())
        assert load_args["embodiment_tag"] == "libero_sim"
        assert load_args["project"] == str(checkout)
        assert load_args["pgid"] != os.getpgid(0)

        first = adapter.predict(observation)
        second = adapter.predict(observation)
        adapter.reset()
        after_reset = adapter.predict(observation)

        assert first["action"].shape == (1, 2, 2)
        np.testing.assert_array_equal(first["action"][0, :, 0], [10.0, 10.0])
        np.testing.assert_array_equal(second["action"][0, :, 0], [11.0, 11.0])
        np.testing.assert_array_equal(after_reset["action"][0, :, 0], [10.0, 10.0])
        np.testing.assert_array_equal(first["action"][0, :, 1], [0.0, 0.0])
        np.testing.assert_array_equal(after_reset["action"][0, :, 1], [1.0, 1.0])

        worker = adapter._worker
        assert worker is not None
        assert not worker.closed

    assert worker.closed
    with pytest.raises(RuntimeError, match="not loaded"):
        adapter.predict(observation)


def test_inference_model_reset_calls_adapter_reset_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """``InferenceModel.reset()`` calls ``adapter.reset()`` once."""
    package_dir = tmp_path / "package"
    _write_artifact(package_dir / descriptor_mod.ARTIFACT_NAME)
    Manifest(
        policy=PolicySpec(name=descriptor_mod.POLICY),
        model=ModelSpec(
            artifacts={descriptor_mod.BACKEND: descriptor_mod.ARTIFACT_NAME},
        ),
    ).save(package_dir / "manifest.json")

    worker_calls: list[str] = []

    class _FakeWorker:
        closed = False

        @staticmethod
        def call(method: str, **_kwargs: Any) -> None:  # ruff: ignore[any-type]
            worker_calls.append(method)

        @staticmethod
        def close() -> None:
            pass

    def fake_load(self: adapter_mod.Gr00tRuntimeAdapter, model_path: Path | str) -> None:
        del model_path
        self._worker = _FakeWorker()  # type: ignore[assignment]
        self._calls = 3

    monkeypatch.setattr(adapter_mod.Gr00tRuntimeAdapter, "load", fake_load)

    model = InferenceModel(package_dir, device="cpu")
    reset_spy = Mock(wraps=model.adapter.reset)
    monkeypatch.setattr(model.adapter, "reset", reset_spy)

    model.reset()

    assert reset_spy.call_count == 1
    assert worker_calls == ["reset"]
    assert isinstance(model.adapter, adapter_mod.Gr00tRuntimeAdapter)
    assert model.adapter._calls == 0


def test_modality_mismatch_closes_worker_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good = _write_artifact(tmp_path / "good.gr00t")
    bad = _write_artifact(tmp_path / "bad.gr00t", embodiment_tag="bad_modalities")
    adapter_cls = _standin_adapter_class(tmp_path, monkeypatch)

    # First load failing leaves no active worker.
    fresh = adapter_cls(interpreter=sys.executable, project=tmp_path / "checkout")
    with pytest.raises(ValueError, match="action keys"):
        fresh.load(bad)
    assert fresh._worker is None
    assert fresh.descriptor is None

    # Failed reload preserves the previously loaded worker and descriptor.
    with adapter_cls(interpreter=sys.executable, project=tmp_path / "checkout") as loaded:
        loaded.load(good)
        previous_worker = loaded._worker
        with pytest.raises(ValueError, match="action keys"):
            loaded.load(bad)
        assert loaded._worker is previous_worker
        assert previous_worker is not None
        assert not previous_worker.closed
        assert loaded.descriptor is not None
        assert loaded.descriptor["embodiment_tag"] == "libero_sim"


def test_openvino_compile_cache_is_kept_outside_the_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = _write_artifact(tmp_path / descriptor_mod.ARTIFACT_NAME, fmt="openvino", backbone_override=False)
    monkeypatch.setenv("PHYSICALAI_GR00T_CACHE", str(tmp_path / "cache"))
    adapter_cls = _standin_adapter_class(tmp_path, monkeypatch)

    with adapter_cls(interpreter=sys.executable, project=tmp_path / "checkout") as adapter:
        adapter.load(artifact)
        assert adapter.model_info is not None
        load_args = adapter.model_info["load_args"]
        cache_dir = Path(load_args["cache_dir"])
        assert load_args["format"] == "openvino"
        assert cache_dir.is_relative_to(tmp_path / "cache" / "openvino-cache")
        assert not cache_dir.is_relative_to(artifact)

    monkeypatch.chdir(tmp_path)
    with adapter_cls(
        interpreter=sys.executable,
        project=tmp_path / "checkout",
        cache_dir="explicit",
    ) as explicit:
        explicit.load(artifact)
        assert explicit.model_info is not None
        assert explicit.model_info["load_args"]["cache_dir"] == str((tmp_path / "explicit").resolve())


def test_packages_built_from_other_pins_are_refused_before_prepare(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = _write_artifact(
        tmp_path / descriptor_mod.ARTIFACT_NAME,
        env_record={"name": "default", "key": "0" * 64},
    )
    monkeypatch.setattr(Environment, "prepare", pytest.fail)

    with pytest.raises(ValueError, match="different environment"):
        adapter_mod.Gr00tRuntimeAdapter().load(artifact)


def test_user_managed_environment_still_requires_its_gr00t_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = _write_artifact(tmp_path / descriptor_mod.ARTIFACT_NAME)
    monkeypatch.delenv("PHYSICALAI_WORKER_PROJECT", raising=False)
    adapter = adapter_mod.Gr00tRuntimeAdapter(interpreter="/opt/gr00t/bin/python")

    with pytest.raises(ValueError, match="Isaac-GR00T checkout"):
        adapter.load(artifact)


def test_camera_key_positional_aliasing_loads_and_rejects_count_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    dataset_io = IoSpec(
        cameras={"front": "front", "wrist": "wrist"},
        state=SPEC.state,
        action=SPEC.action,
    )
    artifact = _write_artifact(
        tmp_path / "aliased.gr00t",
        embodiment_tag="LIBERO_PANDA",
        backbone_override=False,
        io=dataset_io,
    )
    adapter_cls = _standin_adapter_class(tmp_path, monkeypatch)

    with adapter_cls(interpreter=sys.executable, project=tmp_path / "checkout", seed=4) as adapter:
        with caplog.at_level(logging.WARNING):
            adapter.load(artifact)
        assert "mapping by position" in caplog.text
        assert adapter.io is not None
        assert adapter.io.cameras == {"image": "front", "wrist_image": "wrist"}
        result = adapter.predict({
            "images": {"front": np.zeros((2, 2, 3), np.uint8), "wrist": np.zeros((2, 2, 3), np.uint8)},
            "state": np.zeros(3, np.float32),
            "task": "pick",
        })
        assert result["action"].shape == (1, 2, 2)

    one_camera_io = IoSpec(cameras={"front": "front"}, state=SPEC.state, action=SPEC.action)
    bad_count = _write_artifact(
        tmp_path / "bad_count.gr00t",
        embodiment_tag="LIBERO_PANDA",
        backbone_override=False,
        io=one_camera_io,
    )
    with (
        adapter_cls(interpreter=sys.executable, project=tmp_path / "checkout") as adapter,
        pytest.raises(ValueError, match="video keys"),
    ):
        adapter.load(bad_count)


def test_native_cpu_device_and_offline_env_passed_to_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = _write_artifact(tmp_path / descriptor_mod.ARTIFACT_NAME, backbone_override=False)
    worker_calls: list[dict[str, Any]] = []

    class _FakeWorker:
        closed = False

        @staticmethod
        def call(method: str, **_kwargs: Any) -> dict[str, Any]:  # ruff: ignore[any-type]
            assert method == "load"
            return {
                "device": "cpu",
                "load_seconds": 0.1,
                "video_keys": ["image", "wrist_image"],
                "state_keys": ["x", "gripper"],
                "action_keys": ["x", "gripper"],
                "video_horizon": 1,
                "state_horizon": 1,
            }

        def close(self) -> None:
            self.closed = True

    def fake_worker(self: Environment, entrypoint: object, **kwargs: Any) -> _FakeWorker:  # ruff: ignore[any-type]
        del self, entrypoint
        worker_calls.append(kwargs)
        return _FakeWorker()

    monkeypatch.setattr(Environment, "worker", fake_worker)

    with adapter_mod.Gr00tRuntimeAdapter(device="cpu") as adapter:
        adapter.load(artifact)
    assert worker_calls[0]["accelerator"] == "auto"
    assert worker_calls[0]["offline"] is False
    assert worker_calls[0]["extra_env"] is None

    with adapter_mod.Gr00tRuntimeAdapter(device="cpu", offline=True) as offline_adapter:
        offline_adapter.load(artifact)
    assert worker_calls[1]["accelerator"] == "auto"
    assert worker_calls[1]["offline"] is True
    assert worker_calls[1]["extra_env"] == {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}


def test_importing_runtime_submodule_first_does_not_break_adapter_discovery() -> None:
    script = """
import physicalai_gr00t_policy_plugin.runtime.descriptor
from physicalai.inference.adapters import adapter_registry

assert "gr00t" in adapter_registry.names(), adapter_registry.names()
"""
    completed = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]  # Fixed sys.executable command in test.
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, f"stdout={completed.stdout!r}\nstderr={completed.stderr!r}"
    assert "Failed to load adapter provider entry point 'gr00t'" not in completed.stderr


def test_exported_gr00t_package_exposes_chunk_size_and_runs_latency_benchmark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    modality = {
        "state": {"x": {"start": 0, "end": 1}, "gripper": {"start": 1, "end": 3}},
        "action": {"x": {"start": 0, "end": 1}, "gripper": {"start": 1, "end": 2}},
        "video": {
            "image": {"original_key": "observation.images.front"},
            "wrist_image": {"original_key": "observation.images.wrist"},
        },
        "annotation": {"human.action.task_description": {"original_key": "task_index"}},
    }
    (dataset / "meta" / "modality.json").write_text(json.dumps(modality), encoding="utf-8")

    checkpoint = tmp_path / "checkpoint"
    (checkpoint / "processor").mkdir(parents=True)
    (checkpoint / "config.json").write_text(
        json.dumps({"model_type": "Gr00tN1d7", "image_target_size": [16, 16], "action_horizon": 16}),
        encoding="utf-8",
    )
    (checkpoint / "processor" / "processor_config.json").write_text(
        json.dumps({
            "processor_kwargs": {
                "modality_configs": {
                    "libero_sim": {
                        "video": {"delta_indices": [0], "modality_keys": ["image", "wrist_image"]},
                        "action": {"delta_indices": [0, 1], "modality_keys": ["x", "gripper"]},
                    },
                },
            },
        }),
        encoding="utf-8",
    )

    full_pkg = Gr00tEngine.export_native(
        checkpoint,
        tmp_path / "pkg_full",
        dataset_path=dataset,
        embodiment_tag="LIBERO_PANDA",
    )
    trimmed_pkg = Gr00tEngine.export_native(
        checkpoint,
        tmp_path / "pkg_trimmed",
        dataset_path=dataset,
        embodiment_tag="LIBERO_PANDA",
        n_action_steps=1,
    )

    adapter_cls = _standin_adapter_class(tmp_path, monkeypatch)
    monkeypatch.setattr(adapter_mod.Gr00tRuntimeAdapter, "entrypoint", adapter_cls.entrypoint)
    checkout = tmp_path / "checkout"

    with InferenceModel(full_pkg, device="cpu", interpreter=sys.executable, project=checkout, seed=7) as model:
        assert model.chunk_size == 2
        assert [f.name for f in model.input_features] == ["images.front", "images.wrist", "state", "task"]
        metrics = InferenceLatencyBenchmark(max_iters=2, warmup_iters=1).run(model)
        assert metrics["num_iters"] == 2
        assert metrics["median_iter_time"] >= 0.0
        assert metrics["p95_iter_time"] >= 0.0

    with InferenceModel(trimmed_pkg, device="cpu", interpreter=sys.executable, project=checkout, seed=7) as trimmed:
        assert trimmed.chunk_size == 1
        chunk = trimmed.predict_action_chunk({
            "images": {
                "front": np.zeros((16, 16, 3), dtype=np.uint8),
                "wrist": np.zeros((16, 16, 3), dtype=np.uint8),
            },
            "state": np.zeros(3, dtype=np.float32),
            "task": "stack the cups",
        })
        assert chunk.shape == (1, 2)
