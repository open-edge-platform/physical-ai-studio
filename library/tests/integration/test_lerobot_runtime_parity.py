# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Opt-in recorded-observation parity through LeRobot and RobotRuntime execution.

Run from ``library/`` after syncing the LeRobot test environment with
``uv sync --frozen --extra tests --extra cu132 --extra lerobot``. CUDA requires
an available CUDA-enabled PyTorch build; CPU is also supported::

    PHYSICALAI_RUN_LEROBOT_RUNTIME_PARITY=1 \
    PHYSICALAI_LEROBOT_RUNTIME_PARITY_DEVICE=cuda \
    uv run --no-sync pytest -c pyproject.toml tests/integration/test_lerobot_runtime_parity.py -v -s

The fixture is a seeded synthetic LeRobot ACT checkpoint and a replayed observation
stream. It uses no physical robot, camera, or MuJoCo process. This execution-parity
check reuses existing APIs; it does not implement the proposed L0-L3 validation pipeline.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING

import numpy as np
import pytest

from physicalai.capture.camera import Camera, ColorMode
from physicalai.capture.frame import Frame
from physicalai.inference.model import InferenceModel
from physicalai.runtime import (
    ChunkedActionQueue,
    LinearInterpolator,
    PolicySource,
    ReplaceSmoother,
    RobotRuntime,
    SyncExecution,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from pathlib import Path

    from physicalai.runtime.events import InferenceEvent, TickEvent

pytestmark = pytest.mark.integration

_OPT_IN = "PHYSICALAI_RUN_LEROBOT_RUNTIME_PARITY"
_DEVICE_ENV = "PHYSICALAI_LEROBOT_RUNTIME_PARITY_DEVICE"
_OBSERVATION_SEED = 2026
_POLICY_SEED = 31415
_INFERENCE_SEED = 2718
_EPISODE_LENGTH = 7
_EPISODE_COUNT = 3
_CHUNK_SIZE = 3
_IMAGE_SIZE = 32
_ACTION_DIM = 2
_FPS = 100.0
_CPU_FLOAT32_ABS_TOL = 1e-6
# The A6000 path showed small, shape-dependent FP32 drift between per-action and chunk postprocessing.
_CUDA_FLOAT32_ABS_TOL = 2e-6
_REFILLS_PER_EPISODE = (_EPISODE_LENGTH - 1) // _CHUNK_SIZE


@dataclass(frozen=True)
class _Sample:
    state: np.ndarray
    image: np.ndarray


@dataclass(frozen=True)
class _RobotObservation:
    joint_positions: np.ndarray
    timestamp: float
    sensor_data: dict[str, np.ndarray] | None = None
    images: dict[str, Frame] | None = None

    @property
    def state(self) -> np.ndarray:
        return self.joint_positions


class _ReplayRobot:
    """Replay recorded state; the first read is Runtime's pre-loop initial-state sample."""

    def __init__(self, samples: Sequence[_Sample]) -> None:
        self.joint_names = ["joint_0", "joint_1"]
        self._samples = samples
        self._reads = 0
        self._connected = False
        self.sent_actions: list[np.ndarray] = []

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def get_observation(self) -> _RobotObservation:
        index = min(max(self._reads - 1, 0), len(self._samples) - 1)
        self._reads += 1
        return _RobotObservation(self._samples[index].state.copy(), time.monotonic())

    def send_action(self, action: np.ndarray, *, goal_time: float = 0.1) -> None:
        del goal_time
        self.sent_actions.append(np.asarray(action, dtype=np.float32).copy())

    def is_connected(self) -> bool:
        return self._connected

    @property
    def device_ids(self) -> tuple[str, ...]:
        return ("recorded:runtime-parity",)


class _ReplayCamera(Camera):
    def __init__(self, samples: Sequence[_Sample]) -> None:
        super().__init__(color_mode=ColorMode.RGB)
        self._samples = samples
        self._reads = 0
        self._connected = False

    def connect(self, timeout: float = 5.0) -> None:
        del timeout
        self._connected = True

    def _do_disconnect(self) -> None:
        self._connected = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def device_id(self) -> str:
        return "recorded:top-camera"

    def read(self, timeout: float = 2.0) -> Frame:
        del timeout
        return self.read_latest()

    def read_latest(self) -> Frame:
        index = min(self._reads, len(self._samples) - 1)
        self._reads += 1
        return Frame(self._samples[index].image.copy(), time.monotonic(), index)


class _ParityTrace:
    def __init__(
        self,
        source: PolicySource,
        samples: Sequence[_Sample],
    ) -> None:
        self._source = source
        self._samples = samples
        self.observed_states: list[np.ndarray] = []
        self.observed_images: list[np.ndarray] = []
        self.missing_action_steps: list[int] = []
        self.missing_camera_steps: list[int] = []
        self.callback_errors: list[Exception] = []
        self.refill_shapes: list[tuple[int, ...]] = []
        self.episode_summaries: list[dict[str, int]] = []
        self._episode_refills = 0

    def on_inference(self, event: InferenceEvent) -> None:
        self._episode_refills += 1
        self.refill_shapes.append(tuple(event.chunk.shape))

    def on_tick(self, event: TickEvent) -> None:
        if event.action_sent is None:
            self.missing_action_steps.append(event.step)
        self.observed_states.append(event.robot_state.state.copy())
        frame = event.camera_frames.get("top")
        if frame is None:
            self.missing_camera_steps.append(event.step)
        else:
            self.observed_images.append(frame.data.copy())
        if (event.step + 1) % _EPISODE_LENGTH == 0 and event.step + 1 < len(self._samples):
            self.episode_summaries.append(self._episode_summary())
            try:
                self._source.reset()
                _seed_inference_rng()
            except Exception as error:
                self.callback_errors.append(error)
            self._episode_refills = 0

    def finish(self) -> None:
        self.episode_summaries.append(self._episode_summary())

    def _episode_summary(self) -> dict[str, int]:
        return {
            "actions_popped": self._source.action_queue.total_pops,
            "queue_holds": self._source.action_queue.total_holds,
            "chunk_refills": self._episode_refills,
        }


def _recorded_episodes() -> list[list[_Sample]]:
    rng = np.random.default_rng(_OBSERVATION_SEED)
    return [
        [
            _Sample(
                state=rng.normal(0, 0.25, size=(2,)).astype(np.float32),
                image=rng.integers(0, 256, size=(_IMAGE_SIZE, _IMAGE_SIZE, 3), dtype=np.uint8),
            )
            for _ in range(_EPISODE_LENGTH)
        ]
        for _ in range(_EPISODE_COUNT)
    ]


def _create_tiny_act_checkpoint(path: Path) -> Path:
    import torch
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    torch.manual_seed(_POLICY_SEED)
    features = {
        "observation.images.top": PolicyFeature(type=FeatureType.VISUAL, shape=(3, _IMAGE_SIZE, _IMAGE_SIZE)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
    }
    config = ACTConfig(
        input_features=features,
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        device="cpu",
        chunk_size=5,
        n_action_steps=_CHUNK_SIZE,
        n_encoder_layers=1,
        n_decoder_layers=1,
        n_heads=2,
        dim_model=16,
        dim_feedforward=32,
        dropout=0.0,
        use_vae=False,
        pretrained_backbone_weights=None,
    )
    image_stats = {
        "mean": torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1),
        "std": torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1),
    }
    stats = {
        "observation.images.top": image_stats,
        "observation.state": {"mean": torch.zeros(2), "std": torch.ones(2)},
        "action": {"mean": torch.zeros(2), "std": torch.ones(2)},
    }
    policy = ACTPolicy(config)
    preprocessor, postprocessor = make_pre_post_processors(policy_cfg=config, dataset_stats=stats)
    path.mkdir(parents=True)
    policy.save_pretrained(path)
    preprocessor.save_pretrained(path)
    postprocessor.save_pretrained(path)
    return path


def _seed_inference_rng() -> None:
    import torch

    torch.manual_seed(_INFERENCE_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(_INFERENCE_SEED)


def _reference_actions(
    native_dir: Path,
    episodes: Sequence[Sequence[_Sample]],
    device: str,
) -> np.ndarray:
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.inference.dispatch import dispatch_tick
    from lerobot.inference.sync import SyncInferenceEngine
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.factory import get_policy_class
    from lerobot.utils.action_interpolator import ActionInterpolator

    config = PreTrainedConfig.from_pretrained(native_dir, cli_overrides=[f"--device={device}"])
    policy = get_policy_class(config.type).from_pretrained(native_dir, config=config).to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=str(native_dir),
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    engine = SyncInferenceEngine(
        policy=policy,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        dataset_features={},
        ordered_action_keys=["joint_0", "joint_1"],
        task="",
        device=device,
        robot_type="so101_follower",
    )
    interpolator = ActionInterpolator(multiplier=1)
    actions: list[np.ndarray] = []
    engine.start()
    try:
        for episode in episodes:
            engine.reset()
            interpolator.reset()
            _seed_inference_rng()
            for sample in episode:
                observation = {
                    "observation.state": sample.state.copy(),
                    "observation.images.top": sample.image.copy(),
                }
                sent: list[np.ndarray] = []
                target = dispatch_tick(
                    engine,
                    interpolator,
                    observation,
                    send=lambda action, output=sent: output.append(action.detach().cpu().numpy().reshape(-1).copy()),
                )
                if target is None or len(sent) != 1:
                    raise RuntimeError("LeRobot dispatch did not send exactly one policy action.")
                actions.append(sent[0])
    finally:
        engine.stop()
    return np.stack(actions)


@contextmanager
def _deterministic_float32(torch: ModuleType) -> Iterator[None]:
    previous = (
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        (
            torch.backends.cudnn.deterministic,
            torch.backends.cudnn.benchmark,
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
        ) = previous


def test_robot_runtime_sync_parity_matches_lerobot_rollout_reference_across_chunks_and_resets(
    tmp_path: Path,
    record_property: Callable[[str, object], None],
) -> None:
    """Replay the same observations through LeRobot's sync dispatcher and actual RobotRuntime."""
    if os.environ.get(_OPT_IN) != "1":
        pytest.skip(f"Set {_OPT_IN}=1 to run the LeRobot/RobotRuntime recorded-stream parity test.")

    import torch
    from physicalai_lerobot_policy_plugin.engine import LeRobotEngine

    device = os.environ.get(_DEVICE_ENV, "cuda").lower()
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA parity was requested but torch.cuda.is_available() is false.")
    if device != "cpu" and not device.startswith("cuda"):
        pytest.skip(f"This software-only parity slice supports CPU or CUDA, not {device!r}.")

    episodes = _recorded_episodes()
    samples = [sample for episode in episodes for sample in episode]
    checkpoint = _create_tiny_act_checkpoint(tmp_path / "checkpoint" / "pretrained_model")
    package = LeRobotEngine.export(checkpoint, tmp_path / "runtime-package", backend="native")
    native_dir = package / "act.lerobot" / "pretrained_model"
    model = InferenceModel(package, device=device)
    assert model.chunk_size == _CHUNK_SIZE

    with _deterministic_float32(torch):
        reference = _reference_actions(native_dir, episodes, device)
        _seed_inference_rng()
        execution = SyncExecution(request_threshold=0.0)
        source = PolicySource(model, execution, ChunkedActionQueue(ReplaceSmoother()))
        robot = _ReplayRobot(samples)
        trace = _ParityTrace(source, samples)
        runtime = RobotRuntime(
            robot=robot,
            action_source=source,
            fps=_FPS,
            cameras={"top": _ReplayCamera(samples)},
            callbacks=(trace,),
            interpolator=LinearInterpolator(multiplier=1),
        )
        with runtime:
            ticks = runtime.run(duration_s=len(samples) / _FPS)
        trace.finish()

    if trace.callback_errors:
        raise AssertionError("PolicySource.reset() failed at an episode boundary.") from trace.callback_errors[0]
    if trace.missing_action_steps:
        pytest.fail(f"RobotRuntime emitted no action on ticks {trace.missing_action_steps}.")
    if len(trace.observed_states) != len(samples):
        pytest.fail("Runtime callback did not observe every recorded state.")
    if trace.missing_camera_steps or len(trace.observed_images) != len(samples):
        pytest.fail(f"Runtime omitted top-camera frames on ticks {trace.missing_camera_steps}.")
    expected_states = np.stack([sample.state for sample in samples])
    expected_images = np.stack([sample.image for sample in samples])
    np.testing.assert_array_equal(np.stack(trace.observed_states), expected_states)
    np.testing.assert_array_equal(np.stack(trace.observed_images), expected_images)

    actual = np.stack(robot.sent_actions)
    difference = np.abs(actual - reference)
    per_episode = [
        difference[index * _EPISODE_LENGTH : (index + 1) * _EPISODE_LENGTH] for index in range(_EPISODE_COUNT)
    ]
    per_chunk_max = [
        float(chunk.max())
        for episode_diff in per_episode
        for start in range(0, _EPISODE_LENGTH, _CHUNK_SIZE)
        if (chunk := episode_diff[start : start + _CHUNK_SIZE]).size
    ]
    summary = {
        "observation_seed": _OBSERVATION_SEED,
        "policy_seed": _POLICY_SEED,
        "inference_seed": _INFERENCE_SEED,
        "device": device,
        "precision": "float32; TF32 disabled; no autocast",
        "episodes": _EPISODE_COUNT,
        "ticks_per_episode": _EPISODE_LENGTH,
        "actions": len(actual),
        "effective_chunk_size": model.chunk_size,
        "sync_request_threshold": 0.0,
        "interpolator_multiplier": 1,
        "runtime_ticks": ticks,
        "max_abs_action_diff": float(difference.max()),
        "max_abs_tolerance": _CUDA_FLOAT32_ABS_TOL if device.startswith("cuda") else _CPU_FLOAT32_ABS_TOL,
        "mean_abs_action_diff": float(difference.mean()),
        "per_chunk_max_abs_diff": per_chunk_max,
        "episode_runtime_queue": trace.episode_summaries,
        "runtime_refill_chunk_shapes": trace.refill_shapes,
    }
    record_property("lerobot_runtime_parity", summary)
    print(f"LeRobot/RobotRuntime parity: {summary}")

    assert reference.shape == actual.shape == (_EPISODE_LENGTH * _EPISODE_COUNT, 2)
    assert ticks == len(samples)
    assert len(trace.episode_summaries) == _EPISODE_COUNT
    assert all(item["actions_popped"] == _EPISODE_LENGTH for item in trace.episode_summaries)
    assert all(item["queue_holds"] == 0 for item in trace.episode_summaries)
    assert all(item["chunk_refills"] == _REFILLS_PER_EPISODE for item in trace.episode_summaries)
    assert all(shape == (_CHUNK_SIZE, _ACTION_DIM) for shape in trace.refill_shapes)
    tolerance = _CUDA_FLOAT32_ABS_TOL if device.startswith("cuda") else _CPU_FLOAT32_ABS_TOL
    np.testing.assert_allclose(actual, reference, rtol=0.0, atol=tolerance)
    assert np.isfinite(actual).all()
