# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Opt-in end-to-end validation suite for the LeRobot policy plugin pipeline.

Covers sim-pipeline parity on pinned Hugging Face datasets and checkpoints:
1. Multi-policy training parity (ACT + Diffusion on ``lerobot/pusht``).
2. 3-backend ACT open-loop parity, reset determinism, ``#547`` manifest/chunk_size, and torch-free load.
3. Closed-loop PushT parity (``lerobot/diffusion_pusht@046fc281`` + trained ACT) across all 3 backends,
   plus deterministic shared-noise Diffusion open-loop parity (``native`` vs ``openvino`` f32).
4. Closed-loop LIBERO parity for ``HuggingFaceVLA/smolvla_libero`` (``native``, ``openvino``, LoRA PEFT)
   and ``lerobot/pi05_libero_finetuned_v044`` (``native``, ``openvino``, ``executorch_openvino``, unseen prompts).
5. Full CLI smoke pipeline (``pai train`` -> ``pai export`` -> ``pai benchmark``).

Set ``PHYSICALAI_RUN_LEROBOT_E2E=1``, optionally ``PHYSICALAI_LEROBOT_DEVICE=cuda|xpu|cpu``,
and optionally ``PHYSICALAI_LEROBOT_OV_DEVICE=CPU|GPU|NPU|AUTO`` (default ``CPU``) for OpenVINO bundle execution.
"""

from __future__ import annotations

import contextlib
import csv
import gc
import importlib.util
import json
import math
import os
import shutil
import signal
import subprocess  # nosec B404  # Runs pinned CLI tools with shell=False.
import sys
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from tests.integration import _device

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from lerobot.configs.train import TrainPipelineConfig
    from physicalai.benchmark.gyms.benchmark import Benchmark
    from physicalai.benchmark.gyms.results import BenchmarkResults

pytestmark = [pytest.mark.integration, pytest.mark.requires_download]
os.environ.setdefault("MUJOCO_GL", "egl")

_E2E_ENV, _DEVICE_ENV = "PHYSICALAI_RUN_LEROBOT_E2E", "PHYSICALAI_LEROBOT_DEVICE"
_OV_DEVICE_ENV = "PHYSICALAI_LEROBOT_OV_DEVICE"
_PUSHT_DS = ("lerobot/pusht", "b1c3ecbae7f244acc039a3dbc255a00dad1372b9")
_LIBERO_DS = ("lerobot/libero", "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4")
_DIFFUSION_PUSHT = ("lerobot/diffusion_pusht", "046fc281b07dcb97b191aaf3d48b457347f3dabe")
_SMOLVLA_LIBERO = ("HuggingFaceVLA/smolvla_libero", "6721902bc4d61e50a3bfdb11dfb4cb626f05d102")
_PI05_LIBERO = ("lerobot/pi05_libero_finetuned_v044", "dbf8a3f794a9c4297b44f40b752712f50073d945")
_HUB_PATTERNS = ["*.safetensors", "*.json", "*.txt", "*.md"]
_NATIVE_TRAINER = Path(__file__).with_name("_native_lerobot_train.py")
_OV_F32 = {"INFERENCE_PRECISION_HINT": "f32"}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _e2e_engine() -> tuple[str, Any]:
    if os.environ.get(_E2E_ENV) != "1":
        pytest.skip(f"Set {_E2E_ENV}=1 to run the full LeRobot E2E pipeline suite.")
    from physicalai_lerobot_policy_plugin.engine import LeRobotEngine  # noqa: PLC0415

    return _device.select_lerobot_test_device(os.environ.get(_DEVICE_ENV, "auto")), LeRobotEngine


def _ov_device() -> str:
    dev = os.environ.get(_OV_DEVICE_ENV, "CPU").strip().upper() or "CPU"
    if dev in {"CPU", "AUTO"} or dev.startswith("AUTO:"):
        return dev
    import openvino as ov  # noqa: PLC0415

    available = ov.Core().available_devices
    if any(candidate == dev or candidate.startswith(f"{dev}.") for candidate in available):
        return dev
    msg = f"{_OV_DEVICE_ENV}={dev!r} requested, but OpenVINO available_devices={available!r}."
    raise RuntimeError(msg)


def _proc_pids(target: int, *, session: bool = False) -> set[int]:
    proc_root, pids = Path("/proc"), set()
    for entry in proc_root.iterdir() if proc_root.is_dir() else ():
        if entry.name.isdigit():
            with contextlib.suppress(OSError, ValueError):
                raw = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
                fields = raw[raw.rfind(")") + 2 :].split()
                ids = (int(fields[2]), int(fields[3])) if session else (int(fields[1]),)
                if len(fields) >= 4 and fields[0] != "Z" and target in ids:
                    pids.add(int(entry.name))
    return pids


def _assert_no_leaked_pids(
    probe: Callable[[], set[int]], *, timeout_s: float = 5.0, kill_session: int | None = None, label: str = "worker"
) -> None:
    """Wait briefly for OpenVINO telemetry's GA4 child to exit, then kill and fail on leaked processes."""
    deadline = time.monotonic() + timeout_s
    while (leaked := probe()) and time.monotonic() < deadline:
        time.sleep(0.05)
    if leaked and kill_session is not None:
        for pid in leaked:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)
        with contextlib.suppress(OSError):
            os.killpg(kill_session, signal.SIGKILL)
        pytest.fail(f"{label} leaked descendant process(es): {sorted(leaked)}")
    assert not leaked, f"Orphan {label} process(es) leaked: {sorted(leaked)}"


def _run_cli(cmd: list[str], *, orphan_timeout_s: float = 5.0) -> subprocess.CompletedProcess[str]:
    """Run *cmd* in its own session with temp-file stdio capture and verify zero descendants remain after exit."""
    with (
        tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as out_f,
        tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as err_f,
    ):
        with subprocess.Popen(cmd, stdout=out_f, stderr=err_f, shell=False, start_new_session=True) as proc:  # noqa: S603  # nosec B603
            rc, sid = proc.wait(), proc.pid
        _assert_no_leaked_pids(
            lambda: _proc_pids(sid, session=True),
            timeout_s=orphan_timeout_s,
            kill_session=sid,
            label=f"CLI command {cmd[0]!r}",
        )
        out_f.seek(0)
        err_f.seek(0)
        done = subprocess.CompletedProcess(cmd, rc, out_f.read(), err_f.read())
    assert done.returncode == 0, done.stderr[-4000:] + done.stdout[-2000:]
    return done


def _clear_cuda_cache() -> None:
    gc.collect()
    if "torch" in sys.modules:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _record(rp: Callable[[str, object], None], key: str, summary: object) -> None:
    payload = json.dumps(summary, sort_keys=True)
    rp(key, payload)
    print(f"\n{key}: {payload}")


@contextlib.contextmanager
def _deterministic_cudnn(*, enabled: bool) -> Iterator[None]:
    import torch  # noqa: PLC0415

    prev = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    if enabled:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    try:
        yield
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = prev


def _pusht_act_dict(device: str, *, chunk_size: int = 16, n_action_steps: int = 8) -> dict[str, Any]:
    dims = {"dim_model": 64, "n_heads": 4, "dim_feedforward": 128, "n_encoder_layers": 1, "n_decoder_layers": 1}
    base = {"push_to_hub": False, "device": device, "pretrained_backbone_weights": None, "use_vae": False}
    return {**base, **dims, "chunk_size": chunk_size, "n_action_steps": n_action_steps}


def _make_pusht_cfg(
    policy_type: str, output_dir: Path, *, steps: int, device: str, batch_size: int = 1, det: bool = False
) -> TrainPipelineConfig:
    from lerobot.configs.default import DatasetConfig, TrackioConfig  # noqa: PLC0415
    from lerobot.configs.train import TrainPipelineConfig  # noqa: PLC0415
    from lerobot.policies.act.configuration_act import ACTConfig  # noqa: PLC0415
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig  # noqa: PLC0415

    if policy_type == "act":
        policy: Any = ACTConfig(**_pusht_act_dict(device))
    elif policy_type == "diffusion":
        base: dict[str, Any] = {"push_to_hub": False, "device": device, "pretrained_backbone_weights": None}
        diff = {"horizon": 16, "n_action_steps": 8, "down_dims": (32, 64, 128), "diffusion_step_embed_dim": 32}
        policy = DiffusionConfig(**base, **diff, num_train_timesteps=10, num_inference_steps=2)
    else:
        raise ValueError(f"Unsupported test policy_type {policy_type!r}.")
    ds_cfg = DatasetConfig(repo_id=_PUSHT_DS[0], revision=_PUSHT_DS[1], episodes=[0], eval_split=0.0)
    kw: dict[str, Any] = {"seed": 42, "num_workers": 0, "persistent_workers": False, "env_eval_freq": 0}
    sv: dict[str, Any] = {"eval_steps": 0, "log_freq": steps, "save_checkpoint": True, "save_freq": steps}
    cfg_kw = {**kw, **sv, "steps": steps, "batch_size": batch_size, "cudnn_deterministic": det}
    return TrainPipelineConfig(
        dataset=ds_cfg, policy=policy, output_dir=output_dir, trackio=TrackioConfig(enable=False), **cfg_kw
    )


class _RecordingHooks:
    def __init__(self) -> None:
        self.steps: list[tuple[int, int | None, dict[str, float]]] = []

    def on_step(self, step: int, total: int | None, metrics: Mapping[str, float]) -> None:
        self.steps.append((step, total, dict(metrics)))

    @staticmethod
    def should_stop() -> bool:
        return False


def _download_snapshot(repo_rev: tuple[str, str], destination: Path | None = None) -> Path:
    from httpx import RequestError  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError  # noqa: PLC0415

    repo_id, rev = repo_rev
    try:
        snap = Path(snapshot_download(repo_id=repo_id, repo_type="model", revision=rev, allow_patterns=_HUB_PATTERNS))
    except (HfHubHTTPError, LocalEntryNotFoundError, RequestError) as err:
        pytest.skip(f"Pinned Hub model {repo_id}@{rev} unavailable: {type(err).__name__}: {err}")
    if destination is not None:
        shutil.copytree(snap, destination, symlinks=False)
        return destination
    return snap


@contextlib.contextmanager
def _loaded_model(
    package: Path,
    *,
    device: str,
    expected_chunk_size: int,
    loader: Callable[..., Any] | None = None,
    ov_config: Mapping[str, Any] | None = None,
) -> Iterator[Any]:
    """Load *package*, assert #547 manifest/chunk_size inside try/finally, close, and check 0 orphan PIDs."""
    from physicalai.engine import Engine  # noqa: PLC0415

    before, kw = _proc_pids(os.getpid()), {"ov_config": ov_config} if ov_config else {}
    model = (loader or Engine.load)(package, device=device, **kw)
    try:
        spec = _read_json(package / "manifest.json")["model"]
        assert "chunk_size" not in spec and spec["input_features"]
        action = [f for f in spec["output_features"] if f.get("init_args", {}).get("ftype") == "ACTION"]
        assert action and len(shape := action[0]["init_args"]["shape"]) == 2
        assert shape[0] == expected_chunk_size and shape[1] > 0 and model.chunk_size == expected_chunk_size
        yield model
    finally:
        model.close()
        _clear_cuda_cache()
    _assert_no_leaked_pids(lambda: _proc_pids(os.getpid()) - before)


def _row_to_obs(row: Mapping[str, Any], features: Mapping[str, Any]) -> dict[str, Any]:
    ren = {"observation.state": "state", "observation.image": "image"}
    obs: dict[str, Any] = {
        ren.get(k, k): row[k].detach().cpu().numpy().copy() for k in features if not k.startswith("observation.images.")
    }
    if imgs := {k[19:]: row[k].detach().cpu().numpy().copy() for k in features if k.startswith("observation.images.")}:
        obs["images"] = imgs
    return {**obs, "task": row["task"]} if isinstance(row.get("task"), str) else obs


def _rollout_episodes(model: Any, episodes: Sequence[Sequence[Mapping[str, Any]]]) -> np.ndarray:
    out: list[np.ndarray] = []
    for ep in episodes:
        model.reset()
        out.extend(np.asarray(model.select_action(obs)).reshape(-1) for obs in ep)
    return np.stack(out)


def _verify_bundle_torch_free(
    package: Path,
    sample_obs: Mapping[str, Any],
    *,
    expected_chunk_size: int,
    device: str = "CPU",
    unseen_task: str | None = None,
) -> dict[str, Any]:
    from safetensors.numpy import save_file  # noqa: PLC0415

    task_text = sample_obs.get("task") if isinstance(sample_obs.get("task"), str) else None
    arrays = {f"images.{c}": np.ascontiguousarray(a) for c, a in (sample_obs.get("images") or {}).items()} | {
        k: np.ascontiguousarray(v) for k, v in sample_obs.items() if k != "images" and not isinstance(v, str)
    }
    sample_path = package.parent / f"{package.name}.sample.safetensors"
    save_file(arrays, str(sample_path))
    script = (
        "import json, sys; from pathlib import Path; import numpy as np\n"
        "from safetensors.numpy import load_file; from physicalai.inference import InferenceModel\n"
        f"d = load_file({str(sample_path)!r})\n"
        "obs = {k: v for k, v in d.items() if not k.startswith('images.')}\n"
        "if im := {k[7:]: v for k, v in d.items() if k.startswith('images.')}: obs['images'] = im\n"
        f"if {task_text!r} is not None: obs['task'] = {task_text!r}\n"
        f"m = InferenceModel(Path({str(package)!r}), device={device!r})\n"
        f"try:\n    assert m.chunk_size == {expected_chunk_size}\n"
        "    m.reset(); act, chk = m.select_action(obs), m.predict_action_chunk(obs)\n"
        "    assert np.isfinite(act).all() and np.isfinite(chk).all()\n"
        f"    if {unseen_task!r} is not None:\n"
        f"        m.reset(); uc = m.predict_action_chunk({{**obs, 'task': {unseen_task!r}}})\n"
        "        assert uc.shape == chk.shape and np.isfinite(uc).all()\n"
        "    wt = getattr(getattr(m.adapter, '_executor', None), 'torch_loaded', None)\n"
        "finally:\n    m.close()\n"
        "assert not (bad := sorted({'torch', 'lerobot'} & set(sys.modules))), f'Forbidden: {bad}'\n"
        "tl = 'torch' in sys.modules\n"
        f"print(json.dumps({{'backend': m.backend, 'device': {device!r}, 'torch_loaded': tl, "
        "'worker_torch_loaded': wt, 'chunk_shape': list(chk.shape)}))\n"
    )
    return json.loads(_run_cli([sys.executable, "-c", script]).stdout.strip().splitlines()[-1])


def _eval_studio(package: Path, bench: Benchmark, *, device: str, expected_chunk_size: int) -> BenchmarkResults:
    try:
        with _loaded_model(package, device=device, expected_chunk_size=expected_chunk_size) as model:
            res = bench.evaluate(model, continue_on_error=False)
    finally:
        for gym in bench.gyms:
            gym.close()
    assert res.metadata["failed_tasks"] == []
    if bench.video_dir is not None and bench.record_mode == "failures" and float(res.overall_success_rate) < 100.0:
        videos = list(bench.video_dir.rglob("*_failure.mp4"))
        assert videos and all(v.stat().st_size > 0 for v in videos)
    return res


def _eval_pusht_studio(
    pkg: Path, *, device: str, num_episodes: int, seed: int, video_dir: Path, chunk_size: int
) -> tuple[float, float, list[float], list[float]]:
    from physicalai.benchmark.gyms.pusht import PushTBenchmark  # noqa: PLC0415

    kw = {"num_episodes": num_episodes, "num_envs": 1, "seed": seed, "video_dir": video_dir, "record_mode": "failures"}
    res = _eval_studio(pkg, PushTBenchmark(**kw), device=device, expected_chunk_size=chunk_size)
    task = res.task_results[0]
    eps = task.per_episode_data
    return (
        float(res.overall_success_rate),
        float(task.avg_reward),
        [float(e["sum_reward"]) for e in eps],
        [float(e["max_reward"]) for e in eps],
    )


def _eval_lerobot(
    env_cfg: Any, src: Path, device: str, *, n_episodes: int, start_seed: int, eval_all: bool = False
) -> dict[str, Any]:
    from lerobot.configs.policies import PreTrainedConfig  # noqa: PLC0415
    from lerobot.envs.factory import make_env, make_env_pre_post_processors  # noqa: PLC0415
    from lerobot.policies.factory import make_policy, make_pre_post_processors  # noqa: PLC0415
    from lerobot.scripts.lerobot_eval import eval_policy, eval_policy_all  # noqa: PLC0415
    from lerobot.utils.random_utils import set_seed  # noqa: PLC0415

    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    loaded: tuple[Any, ...] = ()
    try:
        pol_cfg = PreTrainedConfig.from_pretrained(src, cli_overrides=[f"--device={device}"])
        pol_cfg.pretrained_path = src
        env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=pol_cfg)
        le_policy = make_policy(cfg=pol_cfg, env_cfg=env_cfg).eval()
        ov = {"device_processor": {"device": device}}
        pre, post = make_pre_post_processors(policy_cfg=pol_cfg, pretrained_path=str(src), preprocessor_overrides=ov)
        loaded = (le_policy, env_pre, env_post, pre, post)
        set_seed(start_seed)
        fn = eval_policy_all if eval_all else eval_policy
        target = envs if eval_all else next(iter(next(iter(envs.values())).values()))
        return fn(target, le_policy, env_pre, env_post, pre, post, n_episodes=n_episodes, start_seed=start_seed)
    finally:
        for env in (e for g in envs.values() for e in g.values()):
            env.close()
        loaded = ()
        del loaded
        _clear_cuda_cache()


def _configure_libero_env(tmp_path: Path) -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    if (spec := importlib.util.find_spec("libero")) is None or spec.origin is None:
        pytest.skip("libero is not installed; install the libero extra to run LIBERO E2E parity.")
        return
    import yaml  # noqa: PLC0415

    root, cfg_dir, ds_dir = Path(spec.origin).parent / "libero", tmp_path / "libero_cfg", tmp_path / "libero_datasets"
    for d in (cfg_dir, ds_dir):
        d.mkdir(parents=True, exist_ok=True)
    cfg_file = cfg_dir / "config.yaml"
    paths = {
        "benchmark_root": str(root),
        "bddl_files": str(root / "bddl_files"),
        "init_states": str(root / "init_files"),
    }
    cfg_file.write_text(yaml.safe_dump({**paths, "datasets": str(ds_dir), "assets": str(root / "assets")}), "utf-8")
    os.environ["LIBERO_CONFIG_PATH"] = str(cfg_dir)
    pytest.importorskip("robosuite")
    import libero.libero as libero_pkg  # noqa: PLC0415

    libero_pkg.libero_config_path, libero_pkg.config_file = str(cfg_dir), str(cfg_file)


def _libero_bench(task_ids: list[int], num_episodes: int, seed: int, *, video_dir: Path | None = None) -> Benchmark:
    from physicalai.benchmark.gyms.libero import LiberoBenchmark  # noqa: PLC0415

    dims: dict[str, Any] = {
        "observation_height": 256,
        "observation_width": 256,
        "video_dir": video_dir,
        "record_mode": "failures",
    }
    return LiberoBenchmark(task_suite="libero_spatial", task_ids=task_ids, num_episodes=num_episodes, seed=seed, **dims)


def _libero_dummy_obs(task: str) -> dict[str, Any]:
    imgs = {"image": np.zeros((256, 256, 3), np.uint8), "image2": np.zeros((256, 256, 3), np.uint8)}
    return {"images": imgs, "state": np.zeros((8,), np.float32), "task": task}


def _eval_libero_native_pair(
    tmp_path: Path, engine_cls: Any, src: Path, pkg_name: str, device: str, task_ids: list[int], n_eps: int, chunk: int
) -> tuple[float, dict[int, float], BenchmarkResults, dict[str, Any], list[str]]:
    from lerobot.envs import configs as env_configs  # noqa: PLC0415
    from lerobot.utils.random_utils import set_seed  # noqa: PLC0415

    _configure_libero_env(tmp_path)
    seed = 100_000
    with _deterministic_cudnn(enabled=(device == "cuda")):
        env_cfg = env_configs.EnvConfig.get_choice_class("libero")(
            task="libero_spatial", task_ids=task_ids, observation_height=256, observation_width=256
        )
        le_res = _eval_lerobot(env_cfg, src, device, n_episodes=n_eps, start_seed=seed, eval_all=True)
        le_sr = float(le_res["overall"]["pc_success"])
        le_pt = {int(t["task_id"]): float(np.mean(t["metrics"]["successes"]) * 100.0) for t in le_res["per_task"]}
        pkg_native = engine_cls.export(src, tmp_path / pkg_name, backend="native")
        set_seed(seed)
        bench = _libero_bench(task_ids, n_eps, seed, video_dir=tmp_path / f"videos_{pkg_name}")
        prompts = [gym.task_description for gym in bench.gyms]
        native_res = _eval_studio(pkg_native, bench, device=device, expected_chunk_size=chunk)
    return le_sr, le_pt, native_res, _read_json(pkg_native / "manifest.json"), prompts


def _assert_diffusion_shared_noise_open_loop_parity(
    pkg_native: Path, pkg_ov: Path, *, ov_device: str = "CPU"
) -> dict[str, Any]:
    """Verify deterministic PushT Diffusion parity (history + reset + DDPM) using shared noise."""
    import torch  # noqa: PLC0415
    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: PLC0415
    from torch.overrides import TorchFunctionMode  # noqa: PLC0415

    class _FixedRandn(TorchFunctionMode):
        def __init__(self, draws: list[np.ndarray]) -> None:
            super().__init__()
            self.draws = iter(draws)

        def __torch_function__(
            self, func: Any, types: Any, args: tuple[Any, ...] = (), kwargs: dict[str, Any] | None = None
        ) -> Any:
            if func is torch.randn:
                kw = kwargs or {}
                return torch.from_numpy(next(self.draws)).to(kw.get("device", "cpu"), kw.get("dtype") or torch.float32)
            return func(*args, **(kwargs or {}))

    ds = LeRobotDataset(_PUSHT_DS[0], revision=_PUSHT_DS[1], episodes=[0])

    def _cam_obs(row: Mapping[str, Any]) -> dict[str, Any]:
        img = np.clip(np.rint(row["observation.image"].numpy().transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
        return {"images": {"top": img}, "state": row["observation.state"].numpy().astype(np.float32)}

    # 16 frames (chunks 0 & 1: initial padding + 2-frame history) + reset() + 8 frames (chunk 2).
    episodes = ([_cam_obs(ds[i]) for i in range(16)], [_cam_obs(ds[i]) for i in range(4, 12)])

    with _loaded_model(pkg_ov, device=ov_device, expected_chunk_size=1, ov_config=_OV_F32) as ov_model:
        ov_exec: Any = ov_model.adapter._executor
        assert ov_exec._host_noise_shape is not None
        rng = np.random.default_rng(2026)
        chunk_noises = [rng.standard_normal(ov_exec._host_noise_shape).astype(np.float32) for _ in range(3)]
        ov_iter, orig_run = iter(chunk_noises), ov_exec._run_chunk
        ov_exec._run_chunk = lambda f, tv, noise=None: orig_run(f, tv, next(ov_iter) if noise is None else noise)
        ov_actions = _rollout_episodes(ov_model, episodes)
        assert next(ov_iter, None) is None

    fixed_randn = _FixedRandn([c[i] for c in chunk_noises for i in range(c.shape[0])])
    with _loaded_model(pkg_native, device="cpu", expected_chunk_size=1) as nat_model, fixed_randn:
        nat_actions = _rollout_episodes(nat_model, episodes)
    assert next(fixed_randn.draws, None) is None

    np.testing.assert_allclose(ov_actions, nat_actions, rtol=1e-3, atol=5e-3)
    diff = np.abs(ov_actions - nat_actions)
    per_chunk = [float(diff[i : i + 8].max()) for i in range(0, len(diff), 8)]
    meta = {
        "frames": len(ov_actions),
        "chunks": len(chunk_noises),
        "ov_device": ov_device,
        "max_abs_diff": float(diff.max()),
    }
    return {**meta, "mean_abs_diff": float(diff.mean()), "per_chunk_max_abs_diff": per_chunk}


@pytest.mark.parametrize("policy_type", ["act", "diffusion"])
def test_e2e_multi_policy_training_parity(
    policy_type: str, tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    """Compare raw ``lerobot-train`` vs ``LeRobotEngine.train()`` for ACT and Diffusion."""
    device, engine_cls = _e2e_engine()

    import torch  # noqa: PLC0415
    from physicalai import isolate  # noqa: PLC0415
    from physicalai.engine import resolve_accelerator  # noqa: PLC0415
    from safetensors.torch import load_file  # noqa: PLC0415

    steps, det = 20, device == "cuda"
    native_out, engine_out = tmp_path / f"native-{policy_type}", tmp_path / f"engine-{policy_type}"
    native_cfg = _make_pusht_cfg(policy_type, native_out, steps=steps, device=device, det=det)
    prepared = engine_cls.environment_for_policy(policy_type).prepare(resolve_accelerator(device))
    cfg_dir, losses_path = tmp_path / f"native-cfg-{policy_type}", tmp_path / f"native-losses-{policy_type}.json"
    native_cfg.save_pretrained(cfg_dir)
    args = [str(cfg_dir / "train_config.json"), str(losses_path)]
    proc = isolate.run(prepared, _NATIVE_TRAINER, args, check=False, capture_output=True)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")[-4000:]
    native_losses = [float(x) for x in _read_json(losses_path)]

    hooks = _RecordingHooks()
    run = engine_cls().train(_make_pusht_cfg(policy_type, engine_out, steps=steps, device=device, det=det), hooks=hooks)
    assert run.checkpoint == engine_out / "checkpoints" / "last" / "pretrained_model"
    assert [s for s, _, _ in hooks.steps] == list(range(1, steps + 1))
    engine_losses = [m["loss"] for _, _, m in hooks.steps]
    assert all(math.isfinite(x) for x in (*native_losses, *engine_losses))

    native_ckpt = native_out / "checkpoints" / "last" / "pretrained_model"
    nc, ec = _read_json(native_ckpt / "train_config.json"), _read_json(run.checkpoint / "train_config.json")
    nc["output_dir"] = ec["output_dir"] = "<run-output>"
    assert ec == nc

    loss_tol, weight_tol = ((1e-6, 1e-7), (1e-6, 1e-7)) if device != "xpu" else ((1e-2, 1e-3), (1e-3, 5e-4))
    np.testing.assert_allclose(engine_losses, native_losses, rtol=loss_tol[0], atol=loss_tol[1])
    nw, ew = (load_file(str(p / "model.safetensors"), device="cpu") for p in (native_ckpt, run.checkpoint))
    assert ew.keys() == nw.keys()
    diffs = {k: float((ew[k] - v).abs().max()) for k, v in nw.items()}
    assert not [k for k, v in nw.items() if not torch.allclose(ew[k], v, rtol=weight_tol[0], atol=weight_tol[1])]
    loss_diff = float(np.max(np.abs(np.asarray(engine_losses) - np.asarray(native_losses))))
    meta = {"policy": policy_type, "steps": steps, "device": device, "loss_max_abs_diff": loss_diff}
    _record(record_property, f"e2e_training_parity_{policy_type}", {**meta, "weight_max_abs_diff": max(diffs.values())})


def test_e2e_train_export_three_backends_open_loop_parity(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    """Export trained PushT ACT to 3 backends and verify open-loop parity, reset, and torch-free load."""
    device, engine_cls = _e2e_engine()
    ov_device = _ov_device()

    import torch  # noqa: PLC0415
    from lerobot.configs.policies import PreTrainedConfig  # noqa: PLC0415
    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: PLC0415
    from lerobot.policies import make_pre_post_processors  # noqa: PLC0415
    from lerobot.policies.factory import get_policy_class  # noqa: PLC0415

    cfg = _make_pusht_cfg("act", tmp_path / "act_train", steps=20, device=device, batch_size=4, det=(device == "cuda"))
    run = engine_cls().train(cfg)
    assert run.checkpoint is not None
    ds = LeRobotDataset(_PUSHT_DS[0], revision=_PUSHT_DS[1], episodes=[0])
    raw_eps = ([ds[i] for i in range(10)], [ds[i] for i in range(4, 14)])

    pol_cfg = PreTrainedConfig.from_pretrained(run.checkpoint, cli_overrides=["--device=cpu"])
    eager = get_policy_class(pol_cfg.type).from_pretrained(run.checkpoint, config=pol_cfg).to("cpu").eval()
    pre_ov = {"device_processor": {"device": "cpu"}}
    pre, post = make_pre_post_processors(
        policy_cfg=pol_cfg, pretrained_path=str(run.checkpoint), preprocessor_overrides=pre_ov
    )
    eager_steps: list[np.ndarray] = []
    for ep in raw_eps:
        for comp in (eager, pre, post):
            if hasattr(comp, "reset"):
                comp.reset()
        with torch.inference_mode():
            for r in ep:
                act = post(eager.select_action(pre({k: r[k].clone() for k in pol_cfg.input_features})))
                eager_steps.append(act.cpu().numpy().reshape(-1))
    eager_seq = np.stack(eager_steps)
    obs_eps = [[_row_to_obs(r, pol_cfg.input_features) for r in ep] for ep in raw_eps]
    del eager, pre, post
    gc.collect()

    summary: dict[str, Any] = {}
    for backend, eval_device in (("native", "cpu"), ("openvino", ov_device), ("executorch_openvino", "CPU")):
        pkg = engine_cls.export(run, tmp_path / f"pkg_{backend}", backend=backend)
        ov_cfg = _OV_F32 if backend == "openvino" else None
        with _loaded_model(pkg, device=eval_device, expected_chunk_size=8, ov_config=ov_cfg) as model:
            passes = [_rollout_episodes(model, obs_eps) for _ in range(2)]
        np.testing.assert_allclose(passes[0], passes[1], rtol=1e-6, atol=1e-7)
        rtol, atol = (1e-5, 1e-6) if backend == "native" else (1e-3, 1e-4)
        np.testing.assert_allclose(passes[0], eager_seq, rtol=rtol, atol=atol)
        diff_e, diff_r = float(np.max(np.abs(passes[0] - eager_seq))), float(np.max(np.abs(passes[0] - passes[1])))
        entry: dict[str, Any] = {
            "device": eval_device,
            "max_abs_diff_vs_eager": diff_e,
            "reset_max_abs_diff": diff_r,
            "chunk_size": 8,
        }
        if backend != "native":
            tf = _verify_bundle_torch_free(pkg, obs_eps[0][0], expected_chunk_size=8, device=eval_device)
            assert tf["torch_loaded"] is False and tf["chunk_shape"] == [8, 2]
            if backend == "executorch_openvino":
                assert tf["worker_torch_loaded"] is False
            entry["torch_free_subprocess"] = tf
        summary[backend] = entry
    _record(record_property, "e2e_export_3x_open_loop_parity", summary)


def test_e2e_closed_loop_pusht_diffusion_parity(tmp_path: Path, record_property: Callable[[str, object], None]) -> None:
    """Match ``lerobot/diffusion_pusht@046fc281`` across native, openvino, and executorch_openvino (#1579)."""
    device, engine_cls = _e2e_engine()
    ov_device = _ov_device()

    from lerobot.envs import configs as env_configs  # noqa: PLC0415
    from lerobot.utils.random_utils import set_seed  # noqa: PLC0415

    src = _download_snapshot(_DIFFUSION_PUSHT, tmp_path / "diffusion_pusht_src")
    n_episodes, start_seed, pkgs = 10, 100_000, {}
    with _deterministic_cudnn(enabled=(device == "cuda")):
        pusht_env = env_configs.EnvConfig.get_choice_class("pusht")()
        le_res = _eval_lerobot(pusht_env, src, device, n_episodes=n_episodes, start_seed=start_seed)
        le_sr = float(le_res["aggregated"]["pc_success"])
        le_sums = [float(ep["sum_reward"]) for ep in le_res["per_episode"]]
        le_max = [float(ep["max_reward"]) for ep in le_res["per_episode"]]
        le_meta = {"sr": le_sr, "avg_sum_reward": float(np.mean(le_sums))}
        summary: dict[str, Any] = {"n_episodes": n_episodes, "start_seed": start_seed, "lerobot_eval": le_meta}
        for backend, eval_device in (("native", device), ("openvino", ov_device), ("executorch_openvino", "CPU")):
            pkgs[backend] = pkg = engine_cls.export(src, tmp_path / f"pkg_diff_{backend}", backend=backend)
            set_seed(start_seed)
            vdir = tmp_path / f"videos_{backend}"
            st_sr, _, st_sums, st_max = _eval_pusht_studio(
                pkg, device=eval_device, num_episodes=n_episodes, seed=start_seed, video_dir=vdir, chunk_size=1
            )
            if backend == "native":
                assert st_sr >= 50.0 and abs(st_sr - le_sr) <= 5.0
                np.testing.assert_allclose(st_sums, le_sums, rtol=1e-4, atol=1e-4)
                np.testing.assert_allclose(st_max, le_max, rtol=1e-4, atol=1e-4)
            else:
                # Bundle executors draw unseeded DDPM noise; deterministic parity is proven below with shared noise.
                assert st_sr >= 40.0
            entry: dict[str, Any] = {"device": eval_device, "sr": st_sr, "avg_sum_reward": float(np.mean(st_sums))}
            if backend == "openvino":
                sample = {"images": {"top": np.zeros((96, 96, 3), np.uint8)}, "state": np.zeros((2,), np.float32)}
                tf = _verify_bundle_torch_free(pkg, sample, expected_chunk_size=1, device=eval_device)
                assert tf["torch_loaded"] is False and tf["chunk_shape"] == [1, 2]
                entry["torch_free_subprocess"] = tf
            summary[backend] = entry
    summary["open_loop_shared_noise"] = _assert_diffusion_shared_noise_open_loop_parity(
        pkgs["native"], pkgs["openvino"], ov_device=ov_device
    )
    _record(record_property, "e2e_closed_loop_pusht_diffusion", summary)


def test_e2e_closed_loop_pusht_act_three_backends(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    """Compare ``lerobot-eval`` vs ``PushTBenchmark`` across native, openvino, and executorch_openvino."""
    device, engine_cls = _e2e_engine()
    ov_device = _ov_device()

    cfg = _make_pusht_cfg(
        "act", tmp_path / "act_pusht_train", steps=20, device=device, batch_size=4, det=(device == "cuda")
    )
    run = engine_cls().train(cfg)
    assert run.checkpoint is not None
    n_episodes, start_seed, eval_out = 3, 100_000, tmp_path / "lerobot_eval_act"
    eval_base = {"env.type": "pusht", "eval.batch_size": 1, "eval.use_async_envs": "false", "seed": start_seed}
    ef = {"policy.path": run.checkpoint, "policy.device": device, "eval.n_episodes": n_episodes, "output_dir": eval_out}
    le_cli = str(Path(sys.executable).with_name("lerobot-eval"))
    _run_cli([le_cli, *(f"--{k}={v}" for k, v in {**eval_base, **ef}.items())])
    eval_info = _read_json(eval_out / "eval_info.json")
    le_sr, le_avg = float(eval_info["overall"]["pc_success"]), float(eval_info["overall"]["avg_sum_reward"])
    le_ep_sums = [float(x) for x in eval_info["per_task"][0]["metrics"]["sum_rewards"]]

    summary: dict[str, Any] = {"lerobot_eval": {"sr": le_sr, "avg_sum_reward": le_avg}}
    for backend, eval_device in (("native", device), ("openvino", ov_device), ("executorch_openvino", "CPU")):
        pkg = engine_cls.export(run, tmp_path / f"pkg_act_{backend}", backend=backend)
        vdir = tmp_path / f"videos_act_{backend}"
        st_sr, st_avg, st_sums, _ = _eval_pusht_studio(
            pkg, device=eval_device, num_episodes=n_episodes, seed=start_seed, video_dir=vdir, chunk_size=8
        )
        assert abs(st_sr - le_sr) <= 5.0 and abs(st_avg - le_avg) <= 1.0
        np.testing.assert_allclose(st_sums, le_ep_sums, rtol=0.05, atol=0.5)
        summary[backend] = {"device": eval_device, "sr": st_sr, "avg_sum_reward": st_avg, "ep_sums": st_sums}
    _record(record_property, "e2e_closed_loop_pusht_act_3x", summary)


def test_e2e_closed_loop_smolvla_libero_parity(tmp_path: Path, record_property: Callable[[str, object], None]) -> None:
    """Verify multi-task LIBERO ``native`` parity and single-task ``openvino`` parity on SmolVLA."""
    device, engine_cls = _e2e_engine()
    ov_device = _ov_device()
    src = _download_snapshot(_SMOLVLA_LIBERO, tmp_path / "smolvla_libero_src")
    cfg_path = src / "config.json"
    cfg_path.write_text(json.dumps({**_read_json(cfg_path), "n_action_steps": 25}, indent=2), "utf-8")
    task_ids, n_episodes, start_seed = [0, 1], 5, 100_000

    le_sr, le_pt, native_res, _, prompts = _eval_libero_native_pair(
        tmp_path, engine_cls, src, "pkg_smolvla_native", device, task_ids, n_episodes, 25
    )
    task0_prompt, task1_prompt = prompts[0], prompts[1]
    assert task0_prompt != task1_prompt
    native_sr = float(native_res.overall_success_rate)
    native_pt = {tid: float(r.success_rate) for tid, r in zip(task_ids, native_res.task_results, strict=True)}
    assert len(native_res.task_results) == len(task_ids)
    assert abs(native_sr - le_sr) <= 5.0 and abs(native_pt[0] - le_pt[0]) <= 5.0

    pkg_ov = engine_cls.export(src, tmp_path / "pkg_smolvla_ov", backend="openvino", task=task0_prompt)
    # Upstream SmolVLAExportRecipe fixes a single task (task_tokens=None); dynamic prompt switching lives in Pi0.5.
    assert _read_json(pkg_ov / "smolvla.lerobot-bundle" / "export.json").get("task_tokens") is None
    ov_bench = _libero_bench([0], n_episodes, start_seed, video_dir=tmp_path / "videos_smolvla_ov")
    ov_res = _eval_studio(pkg_ov, ov_bench, device=ov_device, expected_chunk_size=25)
    ov_task0_sr = float(ov_res.overall_success_rate)
    # OpenVINOBundleExecutor draws unseeded flow-matching noise (stochastic SR ~40-100%); test-case parity runs at load.
    assert ov_task0_sr >= 40.0

    with (
        _loaded_model(pkg_ov, device=ov_device, expected_chunk_size=25) as ov_model,
        pytest.raises(ValueError, match="This exported policy runs only task"),
    ):
        ov_model.select_action(_libero_dummy_obs(task1_prompt))

    meta = {"n_episodes": n_episodes, "start_seed": start_seed, "task_prompts": [task0_prompt, task1_prompt]}
    mt = {"lerobot_eval_multitask_sr": le_sr, "studio_native_multitask_sr": native_sr}
    t0 = {"lerobot_eval_task0_sr": le_pt[0], "studio_native_task0_sr": native_pt[0]}
    pt = {
        "ov_device": ov_device,
        "studio_openvino_task0_sr": ov_task0_sr,
        "lerobot_eval_per_task_sr": le_pt,
        "studio_native_per_task_sr": native_pt,
    }
    _record(record_property, "e2e_closed_loop_libero", {**meta, **mt, **t0, **pt})


def test_e2e_vla_peft_lora_export(tmp_path: Path, record_property: Callable[[str, object], None]) -> None:
    """Train a 2-step LoRA adapter on SmolVLA LIBERO and verify native + merged OpenVINO export."""
    device, engine_cls = _e2e_engine()
    ov_device = _ov_device()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: PLC0415

    src = _download_snapshot(_SMOLVLA_LIBERO, tmp_path / "smolvla_src")
    ds_cfg = {"repo_id": _LIBERO_DS[0], "revision": _LIBERO_DS[1], "episodes": [0], "eval_split": 0.0}
    run_kw = {"steps": 2, "batch_size": 1, "num_workers": 0, "log_freq": 1, "save_freq": 2, "env_eval_freq": 0}
    pol_cfg = {"path": str(src), "push_to_hub": False, "n_action_steps": 25}
    run = engine_cls.run(
        {"policy": pol_cfg, "peft": {"method_type": "LORA", "r": 4}, "dataset": ds_cfg, **run_kw},
        output_dir=tmp_path / "smolvla_peft_run",
        device=device,
    )
    assert run.checkpoint is not None and (run.checkpoint / "adapter_model.safetensors").is_file()

    row = LeRobotDataset(_LIBERO_DS[0], revision=_LIBERO_DS[1], episodes=[0])[0]
    task = "pick up the black bowl between the plate and the ramekin and place it on the plate"
    imgs = {k: row[f"observation.images.{k}"].numpy() for k in ("image", "image2")}
    obs = {"images": imgs, "state": row["observation.state"].numpy(), "task": task}
    outputs: dict[str, Any] = {"ov_device": ov_device}
    for backend, eval_device, extra in (
        ("native", device, {}),
        ("openvino", ov_device, {"task": task, "tolerance": 0.2}),
    ):
        pkg = engine_cls.export(run, tmp_path / f"pkg_peft_{backend}", backend=backend, **extra)
        with _loaded_model(pkg, device=eval_device, expected_chunk_size=25) as model:
            action = np.asarray(model.select_action(obs))
            assert action.shape == (7,) and np.isfinite(action).all()
            outputs[backend] = action.tolist()
    _record(record_property, "e2e_vla_peft_lora_export", outputs)


def test_e2e_closed_loop_pi05_libero_parity(tmp_path: Path, record_property: Callable[[str, object], None]) -> None:
    """Verify Pi0.5 bf16 LIBERO closed-loop parity across native, openvino, and executorch_openvino.

    - ``backend="native"`` excludes synthetic ``empty_camera_0`` placeholders (#1608).
    - ``backend="openvino"`` (Tier-3, unlocked by #1619) and ``backend="executorch_openvino"`` (Tier-2)
      both verify multi-task parity and unseen prompt tokenization via ``tokenizers``.
    """
    device, engine_cls = _e2e_engine()
    ov_device = _ov_device()
    src = _download_snapshot(_PI05_LIBERO, tmp_path / "pi05_libero_src")
    task_ids, n_episodes, start_seed = [0, 1], 1, 100_000
    le_sr, le_pt, native_res, native_manifest, prompts = _eval_libero_native_pair(
        tmp_path, engine_cls, src, "pkg_pi05_native", device, task_ids, n_episodes, 50
    )
    assert "empty_camera_0" not in json.dumps(native_manifest["model"]["input_features"])
    native_sr = float(native_res.overall_success_rate)
    assert native_sr == 100.0 and abs(native_sr - le_sr) <= 5.0

    task0_prompt, task1_prompt = prompts[0], prompts[1]
    assert task0_prompt != task1_prompt
    nat_pt = {r.task_id: float(r.success_rate) for r in native_res.task_results}
    bundle_metrics: dict[str, Any] = {}
    for backend in ("openvino", "executorch_openvino"):
        eval_device = ov_device if backend == "openvino" else "CPU"
        # Export with only task0_prompt so task1_prompt exercises unseen tokenization via [vla] / tokenizers.
        exp_kw = {"backend": backend, "revision": _PI05_LIBERO[1], "task": task0_prompt}
        pkg = engine_cls.export(_PI05_LIBERO[0], tmp_path / f"pkg_pi05_{backend}", **exp_kw)
        bundle_dir = pkg / "pi05.lerobot-bundle"
        assert _read_json(bundle_dir / "export.json").get("task_tokens") is not None
        known_tasks = _read_json(bundle_dir / "known_tasks.json")
        assert task0_prompt in known_tasks and task1_prompt not in known_tasks

        bench = _libero_bench(task_ids, n_episodes, start_seed, video_dir=tmp_path / f"videos_pi05_{backend}")
        res = _eval_studio(pkg, bench, device=eval_device, expected_chunk_size=50)
        sr = float(res.overall_success_rate)
        assert sr == 100.0 and abs(sr - le_sr) <= 5.0 and abs(sr - native_sr) <= 5.0

        tf = _verify_bundle_torch_free(
            pkg,
            _libero_dummy_obs(task0_prompt),
            expected_chunk_size=50,
            device=eval_device,
            unseen_task="pick up the red mug",
        )
        assert tf["torch_loaded"] is False and tf["chunk_shape"] == [50, 7]
        if backend == "executorch_openvino":
            assert tf["worker_torch_loaded"] is False
        bundle_metrics[backend] = {
            "device": eval_device,
            "multitask_sr": sr,
            "per_task_sr": {r.task_id: float(r.success_rate) for r in res.task_results},
            "torch_free": tf,
        }

    summary = {
        "lerobot_eval": {"multitask_sr": le_sr, "per_task_sr": le_pt},
        "native": {"multitask_sr": native_sr, "per_task_sr": nat_pt},
        **bundle_metrics,
    }
    _record(record_property, "e2e_closed_loop_pi05_libero", summary)


def test_e2e_cli_pipeline_smoke(tmp_path: Path, record_property: Callable[[str, object], None]) -> None:
    """Execute ``pai train lerobot`` -> ``pai export --engine lerobot`` -> ``pai benchmark``."""
    device, _ = _e2e_engine()
    ov_device = _ov_device()

    from physicalai.inference import InferenceModel  # noqa: PLC0415
    from physicalai_lerobot_policy_plugin.engine import settings_to_flags  # noqa: PLC0415

    pai, train_dir = str(Path(sys.executable).with_name("pai")), tmp_path / "cli_train"
    pol = {"type": "act", **_pusht_act_dict(device, chunk_size=8, n_action_steps=4)}
    ds = {"repo_id": _PUSHT_DS[0], "revision": _PUSHT_DS[1], "episodes": [0], "eval_split": 0.0}
    run_kw = {"steps": 5, "batch_size": 4, "num_workers": 0, "save_freq": 5, "log_freq": 5, "env_eval_freq": 0}
    cfg = {"policy": pol, "dataset": ds, **run_kw, "eval_steps": 0, "output_dir": str(train_dir)}
    _run_cli([pai, "train", "lerobot", *settings_to_flags(cfg)])
    assert (train_dir / "checkpoints" / "last" / "pretrained_model" / "model.safetensors").is_file()

    cli_summary: dict[str, Any] = {}
    b_a = {"benchmark": "physicalai.benchmark.gyms.PushTBenchmark", "benchmark.num_episodes": 2}
    b_b = {"benchmark.num_envs": 1, "benchmark.seed": 100000, "benchmark.record_mode": "none"}
    b_pol = {"policy": "physicalai.inference.InferenceModel"}
    for backend in ("openvino", "executorch_openvino"):
        eval_device = ov_device if backend == "openvino" else "CPU"
        export_dir, bench_dir = tmp_path / f"cli_export_{backend}", tmp_path / f"cli_bench_{backend}"
        exp_cmd = [pai, "export", "--engine", "lerobot", "--ckpt_path", str(train_dir), "--backend", backend]
        _run_cli([*exp_cmd, "--output_dir", str(export_dir)])
        with _loaded_model(export_dir, device=eval_device, expected_chunk_size=4, loader=InferenceModel):
            assert _read_json(export_dir / "manifest.json")["lerobot_bundle"]["export_backend"] == backend

        bf = {**b_a, **b_b, **b_pol, "device": eval_device, "ckpt_path": export_dir, "output_dir": bench_dir}
        _run_cli([pai, "benchmark", *(x for k, v in bf.items() for x in (f"--{k}", str(v)))])
        rj = _read_json(bench_dir / "results.json")
        assert rj["metadata"]["benchmark_class"] == "PushTBenchmark"
        assert rj["metadata"]["num_episodes"] == 2 and rj["metadata"]["failed_tasks"] == []
        with (bench_dir / "results.csv").open(encoding="utf-8", newline="") as csv_file:
            rows = list(csv.DictReader(csv_file))
        assert len(rows) == 1 and int(rows[0]["n_episodes"]) == 2
        sr, avg_r = rj["aggregate"]["success_rate"], float(rows[0]["avg_reward"])
        cli_summary[backend] = {"device": eval_device, "success_rate": sr, "avg_reward": avg_r}
    _record(record_property, "e2e_cli_pipeline_smoke", cli_summary)
