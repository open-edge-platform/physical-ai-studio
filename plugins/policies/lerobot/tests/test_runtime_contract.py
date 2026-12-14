# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""RobotRuntime + PolicySource contract suite (Topologies A/B/C and runtime YAML templates)."""

from __future__ import annotations

import importlib
import json
import os
import signal
import socket
import subprocess  # ruff: ignore[suspicious-subprocess-import]  # nosec B404
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import yaml
from physicalai import isolate
from physicalai.capture.camera import Camera, ColorMode
from physicalai.capture.frame import Frame
from physicalai.config import validate_config
from physicalai.inference.model import InferenceModel
from physicalai.robot.interface import Robot, RobotObservation
from physicalai.runtime import (
    AsyncExecution,
    ChunkedActionQueue,
    LerpSmoother,
    LinearInterpolator,
    PolicySource,
    ReplaceSmoother,
    RobotRuntime,
    SyncExecution,
)

from physicalai_lerobot_policy_plugin import envs as envs_module
from physicalai_lerobot_policy_plugin.engine import LeRobotEngine
from physicalai_lerobot_policy_plugin.engine.packaging import package_lerobot_bundle
from physicalai_lerobot_policy_plugin.envs import EXPORT_ENV

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from physicalai.runtime.events import TickEvent

_TESTS_DIR = Path(__file__).resolve().parent
_CONFIGS_DIR = _TESTS_DIR.parent / "configs"


@dataclass
class MockObs:
    joint_positions: np.ndarray
    timestamp: float
    sensor_data: dict[str, np.ndarray] | None = None
    images: dict[str, Frame] | None = None

    @property
    def state(self) -> np.ndarray:
        return self.joint_positions


class MockRobot:
    def __init__(self, state_dim: int = 2, init: list[float] | None = None, delta: float = 0.0, **kw: Any) -> None:
        self.port, self._delta, self._connected, self.disconnect_count, self._step = (
            kw.get("port", "/dev/m"),
            delta,
            False,
            0,
            0,
        )
        self.joint_names = [f"j{i}" for i in range(state_dim)]
        self._init = (
            np.asarray(init, np.float32) if init is not None else np.arange(1, state_dim + 1, dtype=np.float32) * 0.25
        )
        self.sent_actions: list[np.ndarray] = []

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self.disconnect_count += self._connected
        self._connected = False

    def get_observation(self) -> RobotObservation:
        state = (self._init + self._step * self._delta).astype(np.float32, copy=True)
        self._step += 1
        return MockObs(joint_positions=state, timestamp=time.monotonic())

    def send_action(self, action: np.ndarray, *, goal_time: float = 0.1) -> None:
        del goal_time
        self.sent_actions.append(np.asarray(action, dtype=np.float32).copy())

    def is_connected(self) -> bool:
        return self._connected

    @property
    def device_ids(self) -> tuple[str, ...]:
        return (f"mock:{self.port}",)


class MockCamera(Camera):
    def __init__(
        self, device: str = "cam0", height: int = 32, width: int = 32, px: tuple[int, int, int] = (20, 40, 60)
    ) -> None:
        super().__init__(color_mode=ColorMode.RGB)
        self._dev, self._shape, self._px, self._conn, self._seq = device, (height, width, 3), px, False, 0

    def connect(self, timeout: float = 5.0) -> None:
        del timeout
        self._conn = True

    def _do_disconnect(self) -> None:
        self._conn = False

    @property
    def is_connected(self) -> bool:
        return self._conn

    @property
    def device_id(self) -> str:
        return self._dev

    def read(self, timeout: float = 2.0) -> Frame:
        del timeout
        return self.read_latest()

    def read_latest(self) -> Frame:
        self._seq += 1
        arr = np.broadcast_to(np.array(self._px, np.uint8), self._shape).copy()
        return Frame(data=arr, timestamp=time.monotonic(), sequence=self._seq - 1)


def _parity(model: InferenceModel, *, task: str | None = None) -> PolicySource:
    return PolicySource(model, SyncExecution(request_threshold=0.0), ChunkedActionQueue(ReplaceSmoother()), task=task)


def _run_ticks(rt: RobotRuntime, steps: int, on_step: Callable[[int], None] | None = None) -> None:
    class _Stop:
        def on_tick(self, event: TickEvent) -> None:  # ruff: ignore[no-self-use]
            if on_step is not None:
                on_step(event.step)
            if event.step + 1 >= steps:
                rt.stop()

    rt._bus._callbacks.append(_Stop())
    with rt:
        assert rt.run() == steps
    assert rt.last_run_reason == "stop_requested"


def _descendant_pids(root_pid: int) -> list[int]:
    children: dict[int, list[int]] = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                txt = (entry / "stat").read_text(encoding="utf-8", errors="replace")
                children.setdefault(int(txt[txt.rfind(")") + 2 :].split()[1]), []).append(int(entry.name))
            except (OSError, ValueError, IndexError):
                continue
    out, stack = [], list(children.get(root_pid, ()))
    while stack:
        pid = stack.pop()
        out.append(pid)
        stack.extend(children.get(pid, ()))
    return out


def _assert_exited(pids: list[int], timeout_s: float = 5.0) -> None:
    def _alive(pid: int) -> bool:
        try:
            txt = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
            return txt[txt.rfind(")") + 2 :].split()[0] != "Z"
        except (OSError, IndexError):
            return False

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and any(_alive(p) for p in pids):
        time.sleep(0.05)
    assert not any(_alive(p) for p in pids), f"Orphan PIDs: {[p for p in pids if _alive(p)]}"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _require_transport_deps() -> None:
    pytest.importorskip("zenoh")
    pytest.importorskip("msgpack")


def _start_server(
    tmp_path: Path, name: str, export_dir: Path, port: int, backend: str = "auto", device: str = "auto"
) -> subprocess.Popen[str]:
    from physicalai.inference.remote import RemoteInferenceModel  # ruff: ignore[import-outside-top-level]

    cli = Path(sys.executable).with_name("physicalai")
    base = [str(cli)] if cli.is_file() else [sys.executable, "-m", "physicalai.cli.main"]
    cmd = [
        *base,
        "inference",
        "serve",
        f"--name={name}",
        f"--export-dir={export_dir}",
        f"--backend={backend}",
        f"--device={device}",
        "--host=127.0.0.1",
        f"--port={port}",
    ]
    log = tmp_path / f"serve_{name}.log"
    env = {**os.environ, "no_proxy": "127.0.0.1,localhost", "NO_PROXY": "127.0.0.1,localhost"}
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, text=True, shell=False)  # ruff: ignore[subprocess-without-shell-equals-true]  # nosec B603
    probe = RemoteInferenceModel(name, host="127.0.0.1", port=port, request_timeout_s=0.5)
    try:
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(log.read_text(encoding="utf-8", errors="replace"))
            try:
                probe.connect()
            except Exception:  # ruff: ignore[blind-except]
                time.sleep(0.15)
            else:
                return proc
        raise TimeoutError(log.read_text(encoding="utf-8", errors="replace"))
    except BaseException:
        _stop_server(proc, signal.SIGTERM)
        raise
    finally:
        probe.close()


def _stop_server(
    proc: subprocess.Popen[str], sig: signal.Signals = signal.SIGINT, desc: list[int] | None = None
) -> int:
    pids = list(desc) if desc is not None else _descendant_pids(proc.pid)
    if proc.poll() is None:
        proc.send_signal(sig)
    rc = proc.wait(timeout=15.0)
    _assert_exited([proc.pid, *pids])
    return rc


def _tests_mod(name: str) -> Any:  # ruff: ignore[any-type]
    if str(_TESTS_DIR) not in sys.path:
        sys.path.insert(0, str(_TESTS_DIR))
    return importlib.import_module(name)


def _ov_pkg(out: Path, *, policy: str = "act", **kw: Any) -> Path:  # ruff: ignore[any-type]
    raw = out.parent / f".raw_{out.name}"
    _tests_mod("test_runtime_bundle")._write_visual_ov_bundle(raw, **kw)
    return package_lerobot_bundle(raw, out, policy_name=policy, export_backend="openvino")


def _carry_pkg(out: Path) -> Path:
    raw = out.parent / f".raw_{out.name}"
    _tests_mod("test_runtime_bundle")._write_ov_bundle(raw, with_carry=True)
    return package_lerobot_bundle(raw, out, policy_name="diffusion", export_backend="openvino")


@pytest.fixture(scope="module")
def real_pkgs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    nat = _tests_mod("test_runtime_native")
    root = tmp_path_factory.mktemp("real_lerobot")
    c1, c2 = root / "c1" / "pretrained_model", root / "c2" / "pretrained_model"
    nat._create_tiny_act_base(c1, visual_keys=("observation.image",), chunk_size=4, n_action_steps=3)
    nat._create_tiny_act_base(
        c2, visual_keys=("observation.images.cam_a", "observation.images.cam_b"), chunk_size=4, n_action_steps=3
    )
    pkgs = {k: LeRobotEngine.export(c, root / f"pkg_{k}") for k, c in (("native_1cam", c1), ("native_2cam", c2))}
    if os.environ.get("PHYSICALAI_LEROBOT_ALLOW_ENV_PREPARE") == "1" or any(
        e.key == EXPORT_ENV.key("cpu") for e in isolate.list_prepared()
    ):
        pkgs["ov_1cam"] = LeRobotEngine.export(c1, root / "pkg_ov1", backend="openvino")
        pkgs["ov_2cam"] = LeRobotEngine.export(c2, root / "pkg_ov2", backend="openvino")
        pkgs["et_1cam"] = LeRobotEngine.export(c1, root / "pkg_et1", backend="executorch_openvino")
    return pkgs


@pytest.mark.parametrize(
    ("src", "cams_spec", "chunk"),
    [
        ("synth_1", ("top",), 4),
        ("synth_2", ("cam_b", "cam_a"), 4),
        ("native_1cam", ("top",), 3),
        ("native_2cam", ("cam_b", "cam_a"), 3),
        ("ov_1cam", ("top",), 3),
        ("ov_2cam", ("cam_b", "cam_a"), 3),
        ("et_1cam", ("top",), 3),
    ],
)
def test_robot_runtime_1cam_and_2cam_reversed_order_packages(
    tmp_path: Path, real_pkgs: dict[str, Path], src: str, cams_spec: tuple[str, ...], chunk: int
) -> None:
    if src == "synth_1":
        pkg = _ov_pkg(tmp_path / "ov1", chunk_len=4)
    elif src == "synth_2":
        pkg = _ov_pkg(
            tmp_path / "ov2", visual_keys=("observation.images.cam_a", "observation.images.cam_b"), chunk_len=4
        )
    elif src in real_pkgs:
        pkg = real_pkgs[src]
    else:
        pytest.skip("EXPORT_ENV not cached")
    model = InferenceModel(pkg, device="cpu")
    assert model.chunk_size == chunk
    seen: list[list[str]] = []
    if len(cams_spec) == 2:
        orig = model._order_cameras

        def _spy(inp: dict[str, Any]) -> dict[str, Any]:
            out = orig(inp)
            seen.append([k for k in out if k.startswith("images.")])
            return out

        model._order_cameras = _spy  # type: ignore[method-assign]
    px = 8 if src.startswith("synth") else 32
    cams = {n: MockCamera(n, px, px, (20 + i * 30, 40, 60)) for i, n in enumerate(cams_spec)}
    robot = MockRobot()
    assert isinstance(robot, Robot)
    _run_ticks(RobotRuntime(robot, _parity(model), 150.0, cams, interpolator=LinearInterpolator(1)), 4)
    assert len(robot.sent_actions) == 4 and all(a.shape == (2,) and np.isfinite(a).all() for a in robot.sent_actions)
    if len(cams_spec) == 2:
        assert seen and all(order == ["images.cam_a", "images.cam_b"] for order in seen)


def test_sync_and_async_execution_modes(tmp_path: Path) -> None:
    pkg, cams = _ov_pkg(tmp_path / "sync", chunk_len=6), {"top": MockCamera("top", 8, 8)}
    p_r, p_ex = MockRobot(init=[1.0, 2.0], delta=1.0), SyncExecution(request_threshold=0.0)
    p_src = PolicySource(InferenceModel(pkg, device="cpu"), p_ex, ChunkedActionQueue(smoother=None))
    _run_ticks(RobotRuntime(p_r, p_src, 200.0, cams), 10)
    assert (p_ex.chunk_size, p_ex.inference_count) == (6, 1)
    np.testing.assert_allclose(p_r.sent_actions, [[2.0, 3.0]] * 6 + [[8.0, 9.0]] * 4, atol=1e-5)

    d_r, d_ex = MockRobot(init=[1.0, 2.0], delta=1.0), SyncExecution(request_threshold=0.5)
    d_src = PolicySource(InferenceModel(pkg, device="cpu"), d_ex, ChunkedActionQueue(LerpSmoother(5)))
    _run_ticks(RobotRuntime(d_r, d_src, 200.0, cams), 10)
    assert d_ex.inference_count == 2
    np.testing.assert_allclose(d_r.sent_actions[5], [4.0, 5.0], atol=1e-5)

    a_ex = AsyncExecution(request_threshold=0.5)
    a_src = PolicySource(InferenceModel(pkg, device="cpu"), a_ex, ChunkedActionQueue(LerpSmoother(5)))
    _run_ticks(RobotRuntime(MockRobot(), a_src, 60.0, cams), 10)
    assert (a_ex.chunk_size, a_src.action_queue.total_pops, a_src.action_queue.total_holds) == (6, 10, 0)
    assert not a_ex.alive

    h_ex = SyncExecution(request_threshold=0.5)
    h_pkg = _ov_pkg(tmp_path / "hist", policy="diffusion", chunk_len=4, with_history=True)
    h_src = PolicySource(InferenceModel(h_pkg, device="cpu"), h_ex, ChunkedActionQueue(ReplaceSmoother()))
    _run_ticks(RobotRuntime(MockRobot(), h_src, 150.0, cams), 5)
    assert (h_ex.chunk_size, h_ex.inference_count) == (1, 4)


def test_policy_source_reset_and_set_task_flush_queue(tmp_path: Path) -> None:
    carry_r = MockRobot(3, init=[1.0, 2.0, 3.0])
    carry_src = _parity(InferenceModel(_carry_pkg(tmp_path / "carry"), device="cpu"))
    _run_ticks(RobotRuntime(carry_r, carry_src, 150.0), 6, lambda s: carry_src.reset() if s == 2 else None)
    np.testing.assert_allclose(carry_r.sent_actions[2], [6.0, 12.0, 18.0], atol=1e-5)
    np.testing.assert_allclose(carry_r.sent_actions[3:6], carry_r.sent_actions[0:3], atol=1e-5)

    task_pkg = _ov_pkg(tmp_path / "task", chunk_len=4, with_task_tokens=True)
    (task_pkg / "act.lerobot-bundle" / "known_tasks.json").write_text('{"": [0], "pick": [0], "place": [1]}', "utf-8")
    for flush, exp1 in ((False, [0.25, 0.5]), (True, [10.25, 10.5])):
        m = InferenceModel(task_pkg, device="cpu")
        orig = m.predict_action_chunk
        m.predict_action_chunk = lambda obs, fn=orig: fn(obs) + (10.0 if obs.get("task") == ["place"] else 0.0)  # type: ignore[method-assign]
        robot, src = MockRobot(init=[0.25, 0.5]), _parity(m, task="pick")

        def _cb(s: int, *, p: PolicySource = src, fl: bool = flush) -> None:
            if s == 0:
                p.set_task("place", flush_queue=fl)

        _run_ticks(RobotRuntime(robot, src, 150.0, {"top": MockCamera("top", 8, 8)}), 3, _cb)
        np.testing.assert_allclose(robot.sent_actions[:2], [[0.25, 0.5], exp1], atol=1e-5)


@pytest.mark.parametrize(
    ("vkeys", "sdim", "cams_spec", "exc", "match"),
    [
        (("observation.image",), 5, ("top",), ValueError, r"has 5 values.*trained on 2"),
        (("observation.image",), 2, (), KeyError, "Expected visual observation 'observation.image'"),
        (("observation.images.cam_a", "observation.images.cam_b"), 2, ("cam_a",), KeyError, "cannot map unambiguously"),
        (
            ("observation.images.cam_a", "observation.images.cam_b"),
            2,
            ("cam_a", "x"),
            KeyError,
            r"Expected visual observation.*cam_b",
        ),
    ],
)
def test_warmup_fails_fast_on_state_width_or_camera_mismatch_before_commanding_robot(
    tmp_path: Path, vkeys: tuple[str, ...], sdim: int, cams_spec: tuple[str, ...], exc: type[Exception], match: str
) -> None:
    pkg = _ov_pkg(tmp_path / "val", visual_keys=vkeys, chunk_len=4)
    robot, cams = MockRobot(sdim), {n: MockCamera(n, 8, 8) for n in cams_spec}
    rt = RobotRuntime(robot, PolicySource(InferenceModel(pkg, device="cpu"), SyncExecution()), 100.0, cams)
    with pytest.raises(exc, match=match), rt:
        rt.run(duration_s=1.0)
    assert (len(robot.sent_actions), robot.disconnect_count, rt.last_run_reason) == (0, 1, "error")


def test_tier2_isolated_worker_teardown_leaves_zero_orphan_processes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, real_pkgs: dict[str, Path]
) -> None:
    if "et_1cam" in real_pkgs:
        et = InferenceModel(real_pkgs["et_1cam"], device="cpu")
        pids = _descendant_pids(os.getpid())
        assert pids
        _run_ticks(RobotRuntime(MockRobot(), _parity(et), 150.0, {"top": MockCamera()}), 3)
        _assert_exited(pids)

    fake = tmp_path / "fake_worker.py"
    fake.write_text(
        "import numpy as np\nclass BundlePolicy:\n"
        "    def load(self, bundle_dir, task=''):\n"
        "        return {'frame_shapes': {'observation.image': [8, 8, 3], 'observation.state': [2]},\n"
        "                'frame_dtypes': {'observation.image': 'uint8', 'observation.state': 'float32'},\n"
        "                'action_dim': 2, 'chunk_length': 3, 'has_history': False, 'torch_loaded': False}\n"
        "    def predict_chunk(self, frame, task=None):\n"
        "        return np.tile(frame['observation.state'] * 2.0, (3, 1)).astype(np.float32)\n"
        "    def reset(self): return None\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(envs_module, "BUNDLE_WORKER", fake)
    raw = tmp_path / "raw_et"
    _tests_mod("test_runtime_bundle")._write_visual_ov_bundle(raw, chunk_len=3)
    (raw / "model.pte").write_bytes(b"stub")
    cfg = json.loads((raw / "export.json").read_text("utf-8"))
    et_fields = {
        "backend": "executorch_openvino",
        "runtime": "executorch",
        "runtime_imports": ["executorch", "openvino"],
    }
    cfg.update(et_fields, programs={"model": {"file": "model.pte"}})
    (raw / "export.json").write_text(json.dumps(cfg), "utf-8")
    pkg = package_lerobot_bundle(raw, tmp_path / "pkg_et", policy_name="act", export_backend="executorch_openvino")
    model = InferenceModel(pkg, backend="lerobot_bundle", device="cpu", interpreter=sys.executable)
    pids = _descendant_pids(os.getpid())
    assert pids
    robot = MockRobot(init=[0.5, -1.0])
    _run_ticks(RobotRuntime(robot, _parity(model), 150.0, {"top": MockCamera("top", 8, 8)}), 4)
    np.testing.assert_allclose(robot.sent_actions[0], [1.0, -2.0], atol=1e-5)
    _assert_exited(pids)


@pytest.mark.parametrize(
    ("case_id", "backend", "device", "codec", "sig"),
    [
        ("ov_2cam", "lerobot_bundle", "CPU", "raw", signal.SIGINT),
        ("ov_2cam", "lerobot_bundle", "CPU", "jpeg", signal.SIGTERM),
        ("carry", "lerobot_bundle", "CPU", "raw", signal.SIGTERM),
        ("native_1cam", "lerobot", "cpu", "raw", signal.SIGINT),
        ("et_1cam", "lerobot_bundle", "CPU", "jpeg", signal.SIGTERM),
    ],
)
def test_live_zenoh_remote_serving_and_shutdown(
    tmp_path: Path, real_pkgs: dict[str, Path], case_id: str, backend: str, device: str, codec: str, sig: signal.Signals
) -> None:
    _require_transport_deps()
    from physicalai.inference.remote import RemoteInferenceModel  # ruff: ignore[import-outside-top-level]

    if case_id == "ov_2cam":
        vkeys = ("observation.images.cam_a", "observation.images.cam_b")
        pkg = _ov_pkg(tmp_path / f"p_{codec}", visual_keys=vkeys, chunk_len=4)
        cams: dict[str, Camera] = {"cam_b": MockCamera("b", 8, 8), "cam_a": MockCamera("a", 8, 8)}
        sdim = 2
    elif case_id == "carry":
        pkg, cams, sdim = _carry_pkg(tmp_path / "p_carry"), {}, 3
    elif case_id in real_pkgs:
        pkg, cams, sdim = real_pkgs[case_id], {"top": MockCamera("top")}, 2
    else:
        pytest.skip("EXPORT_ENV not cached")

    port, name = _free_port(), f"lerobot-{case_id}-{codec}"
    proc = _start_server(tmp_path, name, pkg, port, backend=backend, device=device)
    workers = _descendant_pids(proc.pid)
    if case_id == "et_1cam":
        assert workers
    try:
        remote = RemoteInferenceModel(name, port=port, image_codec=codec)  # type: ignore[arg-type]
        ex: Any = AsyncExecution(0.5) if codec == "jpeg" else SyncExecution(request_threshold=0.0)
        q = ChunkedActionQueue(LerpSmoother(5) if codec == "jpeg" else ReplaceSmoother())
        src, robot = PolicySource(remote, ex, q), MockRobot(sdim, init=[1.0, 2.0, 3.0][:sdim], delta=0.1)
        cb = (lambda s: src.reset() if s == 1 else None) if case_id == "carry" else None
        _run_ticks(RobotRuntime(robot, src, 60.0 if codec == "jpeg" else 150.0, cams), 5, cb)
        assert len(robot.sent_actions) == 5
        assert all(a.shape == (sdim,) and np.isfinite(a).all() for a in robot.sent_actions)
        if case_id == "carry":
            np.testing.assert_allclose(robot.sent_actions[2], [2.6, 4.6, 6.6], atol=1e-5)
        elif codec == "raw":
            local_r = MockRobot(sdim, init=[1.0, 2.0, 3.0][:sdim], delta=0.1)
            _run_ticks(RobotRuntime(local_r, _parity(InferenceModel(pkg, device="cpu")), 150.0, cams), 5)
            np.testing.assert_allclose(robot.sent_actions, local_r.sent_actions, atol=1e-5)
    finally:
        assert _stop_server(proc, sig, workers) == 0


def test_tier3_local_and_topology_c_remote_client_stay_torch_and_lerobot_free(tmp_path: Path) -> None:
    pkg = _ov_pkg(tmp_path / "tier3", chunk_len=4)

    def _run_sub(stmt: str, forbidden: tuple[str, ...]) -> None:
        code = (
            "import sys, numpy as np\nfrom types import SimpleNamespace\n"
            "from physicalai.capture.frame import Frame\n"
            "from physicalai.runtime import PolicySource, RobotRuntime, SyncExecution\n"
            f"{stmt}\n"
            "bus = SimpleNamespace(emit_lifecycle=lambda *_: None, "
            "emit_metrics=lambda *_: None, emit_inference=lambda *_: None)\n"
            "src = PolicySource(model, SyncExecution(request_threshold=0.0)); src.connect(bus=bus, session_id='s')\n"
            "obs = SimpleNamespace(state=np.array([0.25, 0.5], np.float32), images=None)\n"
            "act = src.update(obs, {'top': Frame(np.zeros((8, 8, 3), np.uint8), 0.0, 0)}, 0)\n"
            "src.disconnect(); assert RobotRuntime and act.shape == (2,)\n"
            f"bad = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in {forbidden!r})]\n"
            "assert not bad, bad\n"
        )
        env = {**os.environ, "no_proxy": "127.0.0.1,localhost", "NO_PROXY": "127.0.0.1,localhost"}
        res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)  # ruff: ignore[subprocess-without-shell-equals-true]  # nosec B603
        assert res.returncode == 0, res.stderr + res.stdout

    local_stmt = (
        f"from physicalai.inference.model import InferenceModel\nmodel = InferenceModel({str(pkg)!r}, device='cpu')"
    )
    _run_sub(local_stmt, ("torch", "lerobot", "executorch", "physicalai.isolate"))
    _require_transport_deps()
    port = _free_port()
    proc = _start_server(tmp_path, "lerobot-thin-client", pkg, port, device="CPU")
    try:
        pmods = tuple(
            f"physicalai_lerobot_policy_plugin.{m}"
            for m in ("engine", "runtime.bundle", "runtime.native", "runtime.openvino")
        )
        remote_stmt = (
            "from physicalai.inference.remote import RemoteInferenceModel\n"
            f"model = RemoteInferenceModel('lerobot-thin-client', port={port}, image_codec='raw')"
        )
        _run_sub(remote_stmt, ("torch", "lerobot", "openvino", "executorch", "physicalai.isolate", *pmods))
    finally:
        assert _stop_server(proc, signal.SIGINT) == 0


def _register_fake_so101(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeSO101(MockRobot):
        def __init__(self, port: str = "/dev/ttyACM0", calibration: str = "") -> None:
            super().__init__(2, port=port, calibration=calibration)

    pkg, sub = types.ModuleType("physicalai_so101_plugin"), types.ModuleType("physicalai_so101_plugin.so101")
    pkg.SO101, sub.SO101, sub.SO101Observation = _FakeSO101, _FakeSO101, MockObs  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "physicalai_so101_plugin", pkg)
    monkeypatch.setitem(sys.modules, "physicalai_so101_plugin.so101", sub)


@pytest.mark.parametrize(
    "cfg_name", ["runtime_openvino_local.yaml", "runtime_executorch_local.yaml", "runtime_remote_client.yaml"]
)
def test_runtime_yaml_templates_validate_and_parse_cleanly(monkeypatch: pytest.MonkeyPatch, cfg_name: str) -> None:
    from physicalai.cli.run import build_parser  # ruff: ignore[import-outside-top-level]

    path = _CONFIGS_DIR / cfg_name
    doc = yaml.safe_load(path.read_text("utf-8"))
    validate_config({"class_path": "physicalai.runtime.RobotRuntime", "init_args": doc["runtime"]})
    if cfg_name == "runtime_remote_client.yaml":
        pytest.importorskip("zenoh")
    _register_fake_so101(monkeypatch)
    ns = build_parser().parse_args(["--config", str(path)])
    assert ns.runtime.fps == pytest.approx(30.0) and ns.run.duration_s == pytest.approx(60.0)


def test_runtime_yaml_templates_instantiate_via_robot_runtime_from_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, real_pkgs: dict[str, Path]
) -> None:
    _register_fake_so101(monkeypatch)
    monkeypatch.syspath_prepend(str(_TESTS_DIR))
    importlib.import_module(__name__)

    def _run_yaml(template: str, stem: str, fps: float, updates: Mapping[str, object], px: int = 8) -> None:
        doc = yaml.safe_load((_CONFIGS_DIR / template).read_text("utf-8"))
        doc["runtime"]["action_source"]["init_args"]["model"]["init_args"].update(updates)
        doc["runtime"]["action_source"]["init_args"]["task"] = None
        doc["runtime"]["cameras"] = {
            "top": {"class_path": f"{__name__}.MockCamera", "init_args": {"height": px, "width": px}}
        }
        doc["runtime"]["fps"] = fps
        p = tmp_path / f"{stem}.yaml"
        p.write_text(yaml.safe_dump(doc, sort_keys=False), "utf-8")
        rt = RobotRuntime.from_config(p)
        _run_ticks(rt, 3)
        assert len(rt.robot.sent_actions) == 3  # type: ignore[attr-defined]

    ov_pkg = _ov_pkg(tmp_path / "cfg_ov", chunk_len=4)
    _run_yaml("runtime_openvino_local.yaml", "ov", 200.0, {"export_dir": str(ov_pkg)})
    _run_yaml(
        "runtime_executorch_local.yaml",
        "nat",
        200.0,
        {"export_dir": str(real_pkgs["native_1cam"]), "device": "cpu"},
        32,
    )
    if "et_1cam" in real_pkgs:
        _run_yaml("runtime_executorch_local.yaml", "et", 150.0, {"export_dir": str(real_pkgs["et_1cam"])}, 32)
    _require_transport_deps()
    port = _free_port()
    proc = _start_server(tmp_path, "lerobot-cfg-remote", ov_pkg, port, device="CPU")
    try:
        _run_yaml("runtime_remote_client.yaml", "rem", 80.0, {"name": "lerobot-cfg-remote", "port": port})
    finally:
        assert _stop_server(proc, signal.SIGINT) == 0
