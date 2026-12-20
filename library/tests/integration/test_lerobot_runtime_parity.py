# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Opt-in recorded-observation parity through LeRobot and RobotRuntime execution.

Run from ``library/`` after syncing the LeRobot test environment with
``uv sync --frozen --extra tests --extra cu132 --extra lerobot`` (or ``--extra xpu`` /
``--extra cpu``). CUDA and XPU require matching host PyTorch builds; CPU is also supported::

    PHYSICALAI_RUN_LEROBOT_RUNTIME_PARITY=1 \
    PHYSICALAI_LEROBOT_RUNTIME_PARITY_DEVICE=cuda \
    uv run --no-sync pytest -c pyproject.toml tests/integration/test_lerobot_runtime_parity.py -v -s

The optional headless MuJoCo test also needs `physicalai-mujoco-plugin[tests]`
installed from the Runtime checkout into the same environment, OpenVINO, and EGL
(optionally set ``PHYSICALAI_LEROBOT_OV_DEVICE=CPU|GPU|NPU|AUTO``, default ``CPU``)::

    uv pip install --python .venv/bin/python -e /path/to/runtime-checkout/plugins/robots/physicalai-mujoco-plugin[tests]
    PHYSICALAI_RUN_LEROBOT_MUJOCO_RUNTIME_PARITY=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
    .venv/bin/python -m pytest -c pyproject.toml tests/integration/test_lerobot_runtime_parity.py -k headless_mujoco -v -s

Set `PHYSICALAI_LEROBOT_EXPORT_INTERPRETER` to a LeRobot export-worker interpreter
with OpenVINO installed when validating an exporter OpenVINO version outside the locked
`EXPORT_ENV`; otherwise the existing pinned worker environment is used.

The ACT replay uses a seeded synthetic checkpoint and stream. The MuJoCo test exports
an ACT bundle and runs it against the real `conveyor_sort` SO-101 scene through
`RobotRuntime`. Neither test uses physical hardware. Both reuse existing APIs and do
not implement the proposed L0-L3 pipeline.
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
_OV_DEVICE_ENV = "PHYSICALAI_LEROBOT_OV_DEVICE"
_MUJOCO_OPT_IN = "PHYSICALAI_RUN_LEROBOT_MUJOCO_RUNTIME_PARITY"
_OBSERVATION_SEED = 2026
_POLICY_SEED = 31415
_INFERENCE_SEED = 2718
_EPISODE_LENGTH = 7
_EPISODE_COUNT = 3
_CHUNK_SIZE = 3
_IMAGE_SIZE = 32
_ACTION_DIM = 2
_FPS = 100.0
_MUJOCO_TICKS = 9
_MUJOCO_FPS = 50.0
_MUJOCO_REFILLS = (_MUJOCO_TICKS - 1) // _CHUNK_SIZE
_CPU_FLOAT32_ABS_TOL = 1e-6
# The A6000 path showed small, shape-dependent FP32 drift between per-action and chunk postprocessing.
_CUDA_FLOAT32_ABS_TOL = 2e-6
_XPU_FLOAT32_ABS_TOL = 1e-5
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


class _MuJoCoRenderCamera(Camera):
    def __init__(self, render: Callable[[], np.ndarray]) -> None:
        super().__init__(color_mode=ColorMode.RGB)
        self._render = render
        self._connected = False
        self._sequence = 0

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
        return "mujoco:so101-wrist"

    def read(self, timeout: float = 2.0) -> Frame:
        del timeout
        return self.read_latest()

    def read_latest(self) -> Frame:
        image = self._render()
        frame = Frame(image, time.monotonic(), self._sequence)
        self._sequence += 1
        return frame


class _MuJoCoRuntimeTrace:
    def __init__(self) -> None:
        self.actions: list[np.ndarray] = []
        self.states: list[np.ndarray] = []
        self.images: list[np.ndarray] = []
        self.missing_action_steps: list[int] = []
        self.missing_image_steps: list[int] = []

    def on_tick(self, event: TickEvent) -> None:
        if event.action_sent is None:
            self.missing_action_steps.append(event.step)
        else:
            self.actions.append(event.action_sent.copy())
        self.states.append(event.robot_state.state.copy())
        frame = event.camera_frames.get("wrist")
        if frame is None:
            self.missing_image_steps.append(event.step)
        else:
            self.images.append(frame.data.copy())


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


def _create_tiny_act_checkpoint(
    path: Path,
    *,
    action_dim: int = _ACTION_DIM,
    visual_name: str = "top",
    action_mean: tuple[float, ...] | None = None,
) -> Path:
    import torch
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy

    torch.manual_seed(_POLICY_SEED)
    if action_mean is not None and len(action_mean) != action_dim:
        raise ValueError(f"action_mean must contain {action_dim} values.")
    features = {
        f"observation.images.{visual_name}": PolicyFeature(
            type=FeatureType.VISUAL, shape=(3, _IMAGE_SIZE, _IMAGE_SIZE)
        ),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(action_dim,)),
    }
    config = ACTConfig(
        input_features=features,
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,))},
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
        f"observation.images.{visual_name}": image_stats,
        "observation.state": {"mean": torch.zeros(action_dim), "std": torch.ones(action_dim)},
        "action": {
            "mean": torch.tensor(action_mean or (0.0,) * action_dim),
            "std": torch.ones(action_dim),
        },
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
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.manual_seed_all(_INFERENCE_SEED)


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


def _ov_device(ov: ModuleType) -> str:
    device = os.environ.get(_OV_DEVICE_ENV, "CPU").strip().upper() or "CPU"
    if device in {"CPU", "AUTO"} or device.startswith("AUTO:"):
        return device
    available = ov.Core().available_devices
    if any(candidate == device or candidate.startswith(f"{device}.") for candidate in available):
        return device
    msg = f"{_OV_DEVICE_ENV}={device!r} requested, but OpenVINO available_devices={available!r}."
    raise RuntimeError(msg)


@contextmanager
def _deterministic_float32(torch: ModuleType, device: str) -> Iterator[None]:
    if not device.startswith("cuda"):
        prev_precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            yield
        finally:
            torch.set_float32_matmul_precision(prev_precision)
        return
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


@pytest.mark.requires_download
def test_headless_mujoco_conveyor_sort_runs_openvino_act_through_robot_runtime(
    tmp_path: Path,
    record_property: Callable[[str, object], None],
) -> None:
    """Run an OpenVINO ACT bundle through RobotRuntime on the real MuJoCo SO-101 scene."""
    if os.environ.get(_MUJOCO_OPT_IN) != "1":
        pytest.skip(f"Set {_MUJOCO_OPT_IN}=1 to run the optional headless MuJoCo Runtime smoke test.")

    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

    import mujoco
    import openvino as ov
    from physicalai_mujoco_plugin.robot import MuJoCoRobot
    from physicalai_lerobot_policy_plugin.engine import LeRobotEngine

    ov_device = _ov_device(ov)
    fps = _MUJOCO_FPS
    checkpoint = _create_tiny_act_checkpoint(
        tmp_path / "mujoco-checkpoint" / "pretrained_model",
        action_dim=6,
        visual_name="wrist",
        action_mean=(25.0, -20.0, 25.0, -35.0, 10.0, 55.0),
    )
    export_options: dict[str, object] = {
        "backend": "openvino",
        "device": "CPU",
        "tolerance": 0.2,
    }
    if export_interpreter := os.environ.get("PHYSICALAI_LEROBOT_EXPORT_INTERPRETER"):
        export_options["interpreter"] = export_interpreter
    package = LeRobotEngine.export(checkpoint, tmp_path / "mujoco-openvino-package", **export_options)
    model = InferenceModel(package, device=ov_device, ov_config={"INFERENCE_PRECISION_HINT": "f32"})
    if model.chunk_size != _CHUNK_SIZE:
        raise ValueError(f"Expected a {_CHUNK_SIZE}-step Runtime chunk, got {model.chunk_size}.")

    robot = MuJoCoRobot(
        "so101",
        scene="conveyor_sort",
        unit="normalized",
        cameras=[],
        seed=_OBSERVATION_SEED,
        substeps=10,
        rate_hz=fps,
        enable_viewer=False,
        http_port=0,
    )
    camera = _MuJoCoRenderCamera(lambda: robot.render_camera("wrist", _IMAGE_SIZE, _IMAGE_SIZE))
    execution = SyncExecution(request_threshold=0.0)
    source = PolicySource(model, execution, ChunkedActionQueue(ReplaceSmoother()))
    trace = _MuJoCoRuntimeTrace()
    runtime = RobotRuntime(
        robot=robot,
        action_source=source,
        fps=fps,
        cameras={"wrist": camera},
        callbacks=(trace,),
        interpolator=LinearInterpolator(multiplier=1),
    )

    try:
        runtime.connect()
        ticks = runtime.run(duration_s=_MUJOCO_TICKS / fps)
        final_state = robot.get_observation().state.copy()
    finally:
        try:
            runtime.disconnect()
        finally:
            model.close()

    if trace.missing_action_steps or trace.missing_image_steps:
        pytest.fail(
            f"Runtime missing actions at {trace.missing_action_steps} or wrist frames at {trace.missing_image_steps}."
        )
    actions = np.stack(trace.actions)
    states = np.stack(trace.states)
    images = np.stack(trace.images)
    joint_motion = float(np.max(np.abs(final_state - states[0])))
    summary = {
        "device": f"OpenVINO {ov_device}",
        "openvino_version": ov.__version__,
        "mujoco_version": mujoco.__version__,
        "seed": _OBSERVATION_SEED,
        "ticks": ticks,
        "chunk_size": model.chunk_size,
        "refill_count": execution.inference_count,
        "action_shape": list(actions.shape),
        "image_shape": list(images.shape),
        "max_joint_motion": joint_motion,
        "actions_finite": bool(np.isfinite(actions).all()),
        "states_finite": bool(np.isfinite(states).all() and np.isfinite(final_state).all()),
    }
    record_property("mujoco_runtime_rollout", summary)
    print(f"MuJoCo/RobotRuntime OpenVINO rollout: {summary}")

    assert ticks == _MUJOCO_TICKS
    assert actions.shape == (_MUJOCO_TICKS, 6)
    assert states.shape == (_MUJOCO_TICKS, 6)
    assert images.shape == (_MUJOCO_TICKS, _IMAGE_SIZE, _IMAGE_SIZE, 3)
    assert execution.inference_count == _MUJOCO_REFILLS
    assert source.action_queue.total_pops == _MUJOCO_TICKS
    assert source.action_queue.total_holds == 0
    assert np.isfinite(actions).all()
    assert np.isfinite(states).all() and np.isfinite(final_state).all()
    assert joint_motion > 1e-3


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
    if device.startswith("xpu") and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        pytest.skip("XPU parity was requested but torch.xpu.is_available() is false.")
    if device != "cpu" and not device.startswith(("cuda", "xpu")):
        pytest.skip(f"This software-only parity slice supports CPU, CUDA, or XPU, not {device!r}.")

    episodes = _recorded_episodes()
    samples = [sample for episode in episodes for sample in episode]
    checkpoint = _create_tiny_act_checkpoint(tmp_path / "checkpoint" / "pretrained_model")
    package = LeRobotEngine.export(checkpoint, tmp_path / "runtime-package", backend="native")
    native_dir = package / "act.lerobot" / "pretrained_model"
    model = InferenceModel(package, device=device)
    assert model.chunk_size == _CHUNK_SIZE

    with _deterministic_float32(torch, device):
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
    tolerance = (
        _CUDA_FLOAT32_ABS_TOL
        if device.startswith("cuda")
        else _XPU_FLOAT32_ABS_TOL
        if device.startswith("xpu")
        else _CPU_FLOAT32_ABS_TOL
    )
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
        "max_abs_tolerance": tolerance,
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
    np.testing.assert_allclose(actual, reference, rtol=0.0, atol=tolerance)
    assert np.isfinite(actual).all()
