# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for plain-Python worker modules run inside the GR00T environments."""

from __future__ import annotations

import importlib
import json
import os
import signal
import subprocess  # ruff: ignore[suspicious-subprocess-import]  # Fixed interpreter commands.
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from physicalai_gr00t_policy_plugin.engine import finetune_config

_WORKER_DIR = Path(__file__).resolve().parents[1] / "src" / "physicalai_gr00t_policy_plugin" / "worker"


@pytest.fixture
def workers(monkeypatch: pytest.MonkeyPatch) -> dict[str, ModuleType]:
    """Import worker modules the way ``isolate.Worker`` does from ``worker/``.

    Returns:
        The imported worker modules by name.
    """
    monkeypatch.syspath_prepend(str(_WORKER_DIR))
    names = ("gr00t_patches", "gr00t_infer_worker", "gr00t_export_worker", "gr00t_torchrun", "gr00t_train_worker")
    return {name: importlib.import_module(name) for name in names}


class _CancelledError(Exception):
    def __init__(self, step: int | None = None) -> None:
        super().__init__(f"Cancelled at step {step}.")
        self.step = step


class _FakeContext:
    def __init__(self, *, hosted: bool = True, project: Path | None = None) -> None:
        self.hosted = hosted
        self.project = project
        self.cancelled = threading.Event()
        self.events: list[tuple[int, int | None, dict[str, float]]] = []

    def progress(self, step: int, total: int | None = None, metrics: dict[str, float] | None = None) -> None:
        if self.hosted:
            self.events.append((step, total, dict(metrics or {})))

    def raise_if_cancelled(self, step: int | None = None) -> None:
        if self.cancelled.is_set():
            raise _CancelledError(step)


def test_worker_common_has_no_physicalai_or_ml_top_level_imports() -> None:
    script = f"""
import sys
sys.path.insert(0, {str(_WORKER_DIR)!r})
before = set(sys.modules)
import gr00t_patches
after = set(sys.modules) - before - {{"gr00t_patches"}}
forbidden = [m for m in after if m == "physicalai" or m.startswith(("physicalai.", "torch", "transformers", "numpy"))]
assert not forbidden, forbidden
"""
    res = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]  # Fixed interpreter command.
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr


def test_remote_code_is_refused_after_hardening(workers: dict[str, ModuleType]) -> None:
    pytest.importorskip("transformers")
    dynamic = importlib.import_module("transformers.dynamic_module_utils")
    configuration_auto = importlib.import_module("transformers.models.auto.configuration_auto")
    saved = {
        module: module.__dict__.get("get_class_from_dynamic_module")
        for module in list(sys.modules.values())
        if getattr(module, "__name__", "").startswith("transformers")
        and "get_class_from_dynamic_module" in getattr(module, "__dict__", {})
    }
    try:
        workers["gr00t_patches"].guard_remote_code()
        with pytest.raises(RuntimeError, match="disabled by Physical AI"):
            dynamic.get_class_from_dynamic_module("x.Y", "repo")
        with pytest.raises(RuntimeError, match="disabled"):
            configuration_auto.get_class_from_dynamic_module("x.Y", "repo")
    finally:
        for module, function in saved.items():
            module.__dict__["get_class_from_dynamic_module"] = function


def test_guard_remote_code_fails_closed_when_symbol_missing(
    workers: dict[str, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = "transformers.dynamic_module_utils"
    monkeypatch.setitem(sys.modules, name, ModuleType(name))
    with pytest.raises(AttributeError, match="get_class_from_dynamic_module"):
        workers["gr00t_patches"].guard_remote_code()


def test_seeded_noise_is_identical_across_call_styles_devices_and_dtypes(workers: dict[str, ModuleType]) -> None:
    torch = pytest.importorskip("torch")
    seeded_noise = workers["gr00t_patches"].seeded_noise
    with seeded_noise(7):
        native_style = torch.randn(size=(1, 4, 3), dtype=torch.bfloat16, device="cpu")
    with seeded_noise(7):
        openvino_style = torch.randn(1, 4, 3, dtype=torch.float32)
    with seeded_noise(8):
        other_seed = torch.randn(1, 4, 3)
    assert native_style.dtype == torch.bfloat16
    torch.testing.assert_close(native_style.float(), openvino_style.bfloat16().float())
    assert not torch.equal(openvino_style, other_seed)

    with seeded_noise(None):
        assert torch.randn(2).shape == (2,)


def test_inference_server_loads_predicts_and_resets_directly(
    workers: dict[str, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    infer = workers["gr00t_infer_worker"]
    monkeypatch.setattr(workers["gr00t_patches"], "guard_remote_code", lambda: None)
    monkeypatch.setattr(infer, "_torch_device", lambda requested: "cpu" if requested == "auto" else requested)

    resets: list[bool] = []
    seen_observations: list[dict[str, Any]] = []

    class _FakePolicy:
        def __init__(self, *, embodiment_tag: str, model_path: str, device: str, strict: bool) -> None:
            self.init = (embodiment_tag, model_path, device, strict)
            self.language_key = "annotation.human.task_description"
            self.modality_configs = {
                "video": SimpleNamespace(modality_keys=["image"], delta_indices=[0]),
                "state": SimpleNamespace(modality_keys=["x"], delta_indices=[0]),
                "action": SimpleNamespace(modality_keys=["x"], delta_indices=[0, 1]),
            }
            self.model = SimpleNamespace(
                action_head=SimpleNamespace(config=SimpleNamespace(action_horizon=16, max_action_dim=32)),
            )

        @staticmethod
        def get_action(observation: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
            seen_observations.append(observation)
            return {"x": np.ones((1, 2, 1), dtype=np.float32)}, {}

        @staticmethod
        def reset() -> None:
            resets.append(True)

    fake_gr00t_policy = ModuleType("gr00t.policy.gr00t_policy")
    fake_gr00t_policy.Gr00tPolicy = _FakePolicy  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gr00t", ModuleType("gr00t"))
    monkeypatch.setitem(sys.modules, "gr00t.policy", ModuleType("gr00t.policy"))
    monkeypatch.setitem(sys.modules, "gr00t.policy.gr00t_policy", fake_gr00t_policy)

    model_path = str(tmp_path / "model")
    ctx = _FakeContext(project=tmp_path)
    server = infer.InferenceServer()
    with pytest.raises(RuntimeError, match="Load a GR00T package"):
        server.predict(video={}, state={}, task="t")
    with pytest.raises(ValueError, match="Unknown GR00T package format"):
        server.load(ctx, "onnx", model_path, "LIBERO_PANDA")
    with pytest.raises(RuntimeError, match="PHYSICALAI_WORKER_PROJECT"):
        server.load(_FakeContext(project=None), "openvino", model_path, "LIBERO_PANDA")

    info = server.load(ctx, "native", model_path, "LIBERO_PANDA")
    assert info["device"] == "cpu"
    assert info["video_keys"] == ["image"]
    assert info["action_horizon"] == 2
    assert info["model_action_horizon"] == 16

    output = server.predict(
        video={"image": np.zeros((4, 4, 3), dtype=np.uint8)},
        state={"x": np.zeros((1, 1), dtype=np.float32)},
        task="pick",
    )
    assert seen_observations[0]["video"]["image"].shape == (1, 1, 4, 4, 3)
    assert seen_observations[0]["state"]["x"].shape == (1, 1, 1)
    assert seen_observations[0]["language"] == {"annotation.human.task_description": [["pick"]]}
    assert output["actions"]["x"].shape == (2, 1)

    server.reset()
    assert resets == [True]


def test_openvino_cache_view_keeps_the_package_unchanged(workers: dict[str, ModuleType], tmp_path: Path) -> None:
    package_a = tmp_path / "package_a" / "openvino"
    package_b = tmp_path / "package_b" / "openvino"
    package_a.mkdir(parents=True)
    package_b.mkdir(parents=True)
    (package_a / "model.xml").write_text("<net-a/>", encoding="utf-8")
    (package_b / "model.xml").write_text("<net-b/>", encoding="utf-8")
    cache_view = workers["gr00t_patches"].openvino_cache_view
    shared_view = tmp_path / "cache" / "view"

    link_a = cache_view(package_a, shared_view)
    link_b = cache_view(package_b, shared_view)
    assert link_a.parent == shared_view
    assert link_b.parent == shared_view
    assert link_a != link_b
    assert (link_a / "model.xml").read_text(encoding="utf-8") == "<net-a/>"
    assert (link_b / "model.xml").read_text(encoding="utf-8") == "<net-b/>"
    assert link_a.parent / ".ov_cache" != package_a.parent / ".ov_cache"
    assert cache_view(package_a, shared_view) == link_a
    assert sorted(path.name for path in (tmp_path / "package_a").iterdir()) == ["openvino"]

    # Non-symlink target at the hashed cache path must fail clearly.
    link_a.unlink()
    link_a.mkdir()
    with pytest.raises(ValueError, match="not a symbolic link"):
        cache_view(package_a, shared_view)


def test_export_worker_returns_verification_record_directly_without_sidecar(
    workers: dict[str, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    export_worker = workers["gr00t_export_worker"]
    lerobot_v3 = importlib.import_module("gr00t_lerobot_v3")
    monkeypatch.setattr(workers["gr00t_patches"], "guard_remote_code", lambda: None)
    monkeypatch.setattr(lerobot_v3, "install", lambda: None)

    deployment = tmp_path / "scripts" / "deployment"
    deployment.mkdir(parents=True)
    exporter_mod = ModuleType("export_ov_n1d7_single_ov")

    class _ExportConfig:
        output_dir: str

        def __init__(self, **kwargs: Any) -> None:  # ruff: ignore[any-type]
            for key, value in kwargs.items():
                setattr(self, key, value)
            self.output_name = "gr00t_n1d7_fp16"

    def verify_openvino_single_ov() -> dict[str, Any]:
        return {"cosine": 0.9999, "mae": 1e-4, "flag": True, "bad": float("nan")}

    def exporter_main(config: _ExportConfig) -> None:
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        exporter_mod.verify_openvino_single_ov()

    exporter_mod.ExportConfig = _ExportConfig  # type: ignore[attr-defined]
    exporter_mod.verify_openvino_single_ov = verify_openvino_single_ov  # type: ignore[attr-defined]
    exporter_mod.main = exporter_main  # type: ignore[attr-defined]

    embodiment_mod = ModuleType("gr00t.data.embodiment_tags")
    embodiment_mod.EmbodimentTag = SimpleNamespace(resolve=lambda tag: f"resolved:{tag}")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "export_ov_n1d7_single_ov", exporter_mod)
    monkeypatch.setitem(sys.modules, "gr00t", ModuleType("gr00t"))
    monkeypatch.setitem(sys.modules, "gr00t.data", ModuleType("gr00t.data"))
    monkeypatch.setitem(sys.modules, "gr00t.data.embodiment_tags", embodiment_mod)

    out_dir = tmp_path / "ov_out"
    with pytest.raises(RuntimeError, match="PHYSICALAI_WORKER_PROJECT"):
        export_worker.export(
            _FakeContext(project=None),
            model_path=str(tmp_path / "ckpt"),
            dataset_path=str(tmp_path / "ds"),
            embodiment_tag="LIBERO_PANDA",
            output_dir=str(out_dir),
        )

    record = export_worker.export(
        _FakeContext(project=tmp_path),
        model_path=str(tmp_path / "ckpt"),
        dataset_path=str(tmp_path / "ds"),
        embodiment_tag="LIBERO_PANDA",
        output_dir=str(out_dir),
        precision="fp16",
        llm_lang_tokens=64,
        device="cpu",
    )

    assert record == {
        "output_name": "gr00t_n1d7_fp16",
        "precision": "fp16",
        "llm_lang_tokens": 64,
        "verification": {"cosine": 0.9999, "mae": 1e-4},
    }
    assert not (out_dir / "physicalai_export.json").exists()
    assert exporter_mod.verify_openvino_single_ov is verify_openvino_single_ov


def _progress_callback(workers: dict[str, ModuleType], ctx: _FakeContext, run: Any) -> Any:  # ruff: ignore[any-type]
    class Trainer:
        def __init__(self) -> None:
            self.callbacks: list[Any] = []

        def add_callback(self, callback: Any) -> None:  # ruff: ignore[any-type]
            self.callbacks.append(callback)

    progress_trainer = workers["gr00t_patches"].progress_trainer(
        Trainer,
        ctx,
        run,
        callback_base=type("Callback", (), {}),
    )
    return progress_trainer().callbacks[0]


def test_training_progress_reports_steps_metrics_and_cancellation(workers: dict[str, ModuleType]) -> None:
    ctx = _FakeContext(hosted=True)
    run = workers["gr00t_patches"].TrainRun()
    callback = _progress_callback(workers, ctx, run)
    control = SimpleNamespace(should_training_stop=False, should_log=True)

    # On a logging step Transformers calls on_log after on_step_end; the step is reported with its metrics.
    callback.on_step_end(None, SimpleNamespace(global_step=1, max_steps=3), control)
    assert ctx.events == []
    callback.on_log(None, SimpleNamespace(global_step=1, max_steps=3), control, logs={"loss": 0.5, "epoch": 0.1})
    assert ctx.events == [(1, 3, {"loss": 0.5, "epoch": 0.1})]

    control.should_log = False
    callback.on_step_end(None, SimpleNamespace(global_step=2, max_steps=3), control)
    ctx.cancelled.set()
    callback.on_step_end(None, SimpleNamespace(global_step=3, max_steps=3), control)
    # The end-of-training summary logs at an already reported step.
    callback.on_log(None, SimpleNamespace(global_step=3, max_steps=3), control, logs={"train_runtime": 1.0})
    assert [step for step, _, _ in ctx.events] == [1, 2, 3]
    assert control.should_training_stop is True
    assert (run.global_step, run.cancelled_step) == (3, 3)


def test_training_stops_only_from_on_step_end(workers: dict[str, ModuleType]) -> None:
    """Upstream logs some metrics on rank 0 alone, so ranks can only agree to stop once per step."""
    ctx = _FakeContext(hosted=True)
    run = workers["gr00t_patches"].TrainRun()
    callback = _progress_callback(workers, ctx, run)
    control: Any = SimpleNamespace(should_training_stop=False, should_log=True)

    callback.on_step_end(None, SimpleNamespace(global_step=4, max_steps=10), control)
    ctx.cancelled.set()
    callback.on_log(None, SimpleNamespace(global_step=4, max_steps=10), control, logs={"loss": 0.25})
    assert ctx.events == [(4, 10, {"loss": 0.25})]
    assert control.should_training_stop is False

    callback.on_step_end(None, SimpleNamespace(global_step=5, max_steps=10), control)
    assert control.should_training_stop is True
    assert (run.global_step, run.cancelled_step) == (5, 5)


def _fake_tyro_cli(config_type: Any, *, prog: str, args: list[str]) -> Any:  # ruff: ignore[any-type]
    assert prog == "physicalai train gr00t"
    if "--help" in args:
        raise SystemExit(0)
    if "--bad-flag" in args:
        raise SystemExit(2)
    num_gpus = int(args[args.index("--num-gpus") + 1]) if "--num-gpus" in args else 1
    return config_type("base", "/data", "NEW_EMBODIMENT", num_gpus=num_gpus)


def test_train_worker_handles_hosted_and_direct_cli_modes(
    workers: dict[str, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    train_worker = workers["gr00t_train_worker"]
    lerobot_v3 = importlib.import_module("gr00t_lerobot_v3")
    monkeypatch.setattr(workers["gr00t_patches"], "guard_remote_code", lambda: None)
    monkeypatch.setattr(lerobot_v3, "install", lambda: None)
    monkeypatch.setattr("importlib.metadata.version", lambda _name: "0.1.0")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    script = tmp_path / "gr00t" / "experiment" / "launch_finetune.py"
    script.parent.mkdir(parents=True)
    script.write_text(
        """
import sys
from types import SimpleNamespace
from gr00t.experiment import experiment

cfg = SimpleNamespace(
    training=SimpleNamespace(
        num_gpus=1,
        transformers_trust_remote_code=True,
        output_dir=sys.argv[sys.argv.index("--output-dir") + 1],
        experiment_name=None,
        start_from_checkpoint="base",
        max_steps=1,
    ),
    model=SimpleNamespace(model_name="nvidia/Cosmos-Reason2-2B"),
    data=SimpleNamespace(datasets=[]),
)
experiment.run(cfg)
""",
        encoding="utf-8",
    )

    experiment_mod = ModuleType("gr00t.experiment.experiment")
    recorded_before_training: list[bool] = []

    def native_run(cfg: Any) -> None:  # ruff: ignore[any-type]
        # A run killed during its final save must still have its run info.
        recorded_before_training.append((Path(cfg.training.output_dir) / "physicalai_run.json").is_file())

    experiment_mod.run = native_run  # type: ignore[attr-defined]
    experiment_mod.Gr00tTrainer = type("Gr00tTrainer", (), {"add_callback": lambda _self, _cb: None})  # type: ignore[attr-defined]
    gr00t_exp_pkg = ModuleType("gr00t.experiment")
    gr00t_exp_pkg.experiment = experiment_mod  # type: ignore[attr-defined]
    gr00t_exp_pkg.trainer = SimpleNamespace(get_last_checkpoint=None)  # type: ignore[attr-defined]
    transformers_mod = ModuleType("transformers")
    transformers_mod.AutoModel = SimpleNamespace(from_pretrained=lambda *_a, **_kw: None)  # type: ignore[attr-defined]
    transformers_mod.TrainerCallback = type("TrainerCallback", (), {})  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "gr00t", ModuleType("gr00t"))
    monkeypatch.setitem(sys.modules, "gr00t.experiment", gr00t_exp_pkg)
    monkeypatch.setitem(sys.modules, "gr00t.experiment.experiment", experiment_mod)
    monkeypatch.setitem(sys.modules, "transformers", transformers_mod)
    monkeypatch.setitem(sys.modules, "gr00t.configs", ModuleType("gr00t.configs"))
    monkeypatch.setitem(sys.modules, "gr00t.configs.finetune_config", finetune_config)
    monkeypatch.setitem(sys.modules, "tyro", SimpleNamespace(cli=_fake_tyro_cli))

    # Pre-cancelled hosted context stops before running launch_finetune.py.
    cancelled_ctx = _FakeContext(hosted=True, project=tmp_path)
    cancelled_ctx.cancelled.set()
    with pytest.raises(_CancelledError):
        train_worker.train(cancelled_ctx, ["--output-dir", str(tmp_path / "never")])
    assert not (tmp_path / "never").exists()

    # Missing project fails clearly.
    with pytest.raises(RuntimeError, match="PHYSICALAI_WORKER_PROJECT"):
        train_worker.train(_FakeContext(hosted=True, project=None), ["--output-dir", str(tmp_path / "none")])

    # Hosted RPC run succeeds and writes physicalai_run.json.
    out = tmp_path / "run_out"
    result = train_worker.train(_FakeContext(hosted=True, project=tmp_path), ["--output-dir", str(out)])
    assert result == {"output_dir": str(out.resolve()), "checkpoint": str(out.resolve())}
    assert (out / workers["gr00t_patches"].RUN_INFO_NAME).is_file()
    assert recorded_before_training == [True]

    # Several GPUs train under torchrun, and keep every visible GPU.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    monkeypatch.setattr(train_worker.torchrun, "launch", lambda _ctx, argv, config: (argv, config.num_gpus))
    argv = ["--output-dir", str(out), "--num-gpus", "2"]
    assert train_worker.train(_FakeContext(hosted=True, project=tmp_path), argv) == (argv, 2)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2,3"

    # Direct CLI mode propagates SystemExit codes cleanly (--help -> 0, bad flag -> 2).
    for flag, code in (("--help", 0), ("--bad-flag", 2)):
        with pytest.raises(SystemExit) as cli_exit:
            train_worker.train(_FakeContext(hosted=False, project=tmp_path), [flag])
        assert cli_exit.value.code == code


def test_run_info_records_the_dataset_embodiment_and_backbone(
    workers: dict[str, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr("importlib.metadata.version", lambda _name: "0.1.0")
    config = SimpleNamespace(
        training=SimpleNamespace(
            output_dir=str(tmp_path),
            experiment_name="exp",
            start_from_checkpoint="base",
            max_steps=3,
        ),
        model=SimpleNamespace(model_name="Qwen/Qwen3-VL-2B-Instruct"),
        data=SimpleNamespace(
            datasets=[
                {"dataset_paths": [str(tmp_path / "data")], "embodiment_tag": SimpleNamespace(value="libero_sim")},
            ],
        ),
    )
    patches = workers["gr00t_patches"]
    run = patches.TrainRun(backbone="Qwen/Qwen3-VL-2B-Instruct", config=config, global_step=3)
    assert run.output_dir == (tmp_path / "exp").resolve()
    run.record()
    info = (run.output_dir / patches.RUN_INFO_NAME).read_text(encoding="utf-8")
    assert '"embodiment_tag": "libero_sim"' in info
    assert '"backbone_override": true' in info
    assert '"global_step": 3' in info


@pytest.mark.parametrize(
    ("visible", "world_size", "kept", "after"),
    [
        (None, None, "0", "0"),
        ("2,3", None, "2", "2"),
        (" GPU-a , GPU-b", None, "GPU-a", "GPU-a"),
        ("1", None, None, "1"),
        ("", None, None, ""),
        ("0,1", "2", None, "0,1"),
    ],
    ids=["unset", "several", "uuids", "one", "none", "distributed"],
)
def test_training_keeps_only_the_first_visible_gpu(
    workers: dict[str, ModuleType],
    visible: str | None,
    world_size: str | None,
    kept: str | None,
    after: str,
) -> None:
    """Several visible GPUs make Transformers' Trainer wrap GR00T in DataParallel, which GR00T can't run in."""
    environ = {"CUDA_VISIBLE_DEVICES": visible, "WORLD_SIZE": world_size}
    environ = {name: value for name, value in environ.items() if value is not None}
    assert workers["gr00t_patches"].use_one_gpu(environ) == kept
    assert environ["CUDA_VISIBLE_DEVICES"] == after


def test_resuming_skips_a_checkpoint_cut_off_while_saving(workers: dict[str, ModuleType], tmp_path: Path) -> None:
    last_checkpoint = workers["gr00t_patches"].last_complete_checkpoint
    assert last_checkpoint(str(tmp_path)) is None
    for step, state in ((500, "{}"), (1000, '{"global_step": 1000}'), (1500, '{"global_st'), (2000, ""), (2500, None)):
        checkpoint = tmp_path / f"checkpoint-{step}"
        checkpoint.mkdir()
        (checkpoint / "model.safetensors").touch()
        if state is not None:
            (checkpoint / "trainer_state.json").write_text(state, encoding="utf-8")
    assert last_checkpoint(str(tmp_path)) == str(tmp_path / "checkpoint-1000")


# Multi-GPU training: real torchrun and ranks on the CPU, around a fake upstream -------------------

_FAKE_UPSTREAM = {
    "transformers/__init__.py": """
class TrainerCallback: ...
class AutoModel:
    from_pretrained = None
""",
    "transformers/dynamic_module_utils.py": "def get_class_from_dynamic_module(): ...",
    "gr00t/data/stats.py": "def generate_stats(): ...",
    "gr00t/data/dataset/factory.py": "from gr00t.data.stats import generate_stats",
    "gr00t/data/dataset/lerobot_episode_loader.py": """
LANG_KEYS = []
class LeRobotEpisodeLoader:
    _load_metadata = _load_parquet_data = _load_video_data = None
""",
    "gr00t/utils/video_utils.py": "def get_frames_by_indices(): ...",
    "gr00t/experiment/trainer.py": "def get_last_checkpoint(): ...",
    "gr00t/experiment/experiment.py": """
import json, multiprocessing, os, time
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.distributed as dist

class Gr00tTrainer:
    def add_callback(self, callback):
        self.callback = callback

def run(config):
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    out = Path(config.training.output_dir)
    loader = multiprocessing.get_context("fork").Process(target=time.sleep, args=(3600,), daemon=True)
    loader.start()
    (out / f"pids{rank}").write_text(f"{os.getpid()} {loader.pid}")
    if os.environ.get("FAKE") == f"rank{rank}-fails":
        raise RuntimeError(f"fake failure on rank {rank}")
    callback = Gr00tTrainer().callback
    state = SimpleNamespace(global_step=0, max_steps=config.training.max_steps)
    control = SimpleNamespace(should_training_stop=False, should_log=False)
    torch.manual_seed(42)  # As upstream: alike on every rank.
    callback.on_train_begin(SimpleNamespace(seed=42, process_index=rank), state, control)
    noise = torch.randn(4).tolist()
    while state.global_step < state.max_steps and not control.should_training_stop:
        time.sleep(3600 if os.environ.get("FAKE") == "hangs" else 0.2)
        state.global_step += 1
        control.should_log = state.global_step % 2 == 0
        callback.on_step_end(None, state, control)
        if control.should_log:
            callback.on_log(None, state, control, logs={"loss": 1.0 / state.global_step})
    record = {"steps": state.global_step, "noise": noise, "use_ddp": config.training.use_ddp}
    (out / f"rank{rank}.json").write_text(json.dumps(record))
""",
    "gr00t-0.0.0.dist-info/METADATA": "Metadata-Version: 2.1\nName: gr00t\nVersion: 0.0.0",
    "project/gr00t/experiment/launch_finetune.py": """
import sys
from types import SimpleNamespace
from gr00t.experiment import experiment

training = SimpleNamespace(output_dir=sys.argv[1], experiment_name=None, start_from_checkpoint="base", max_steps=6)
model = SimpleNamespace(model_name="backbone")
experiment.run(SimpleNamespace(training=training, model=model, data=SimpleNamespace(datasets=[])))
""",
}


@pytest.fixture
def two_ranks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """Prepare a two-rank run of the fake upstream.

    Returns:
        The ``argv`` and ``config`` for ``gr00t_torchrun.launch``, and the output directory ``out``.
    """
    torch = pytest.importorskip("torch")
    for name, text in _FAKE_UPSTREAM.items():
        path = tmp_path / "fake" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "fake"))
    monkeypatch.setenv("PHYSICALAI_WORKER_PROJECT", str(tmp_path / "fake" / "project"))
    out = tmp_path / "out"
    config = SimpleNamespace(num_gpus=2, global_batch_size=8, output_dir=str(out), experiment_name=None)
    return SimpleNamespace(argv=[str(out)], config=config, out=out)


def _ranks(out: Path) -> list[dict[str, Any]]:
    return [json.loads((out / f"rank{rank}.json").read_text(encoding="utf-8")) for rank in (0, 1)]


def test_several_gpus_train_with_ddp_and_their_own_noise(
    workers: dict[str, ModuleType],
    two_ranks: SimpleNamespace,
) -> None:
    ctx, out = _FakeContext(), two_ranks.out
    result = workers["gr00t_torchrun"].launch(ctx, two_ranks.argv, two_ranks.config)
    assert result == {"output_dir": str(out), "checkpoint": str(out)}
    assert [(step, total) for step, total, _ in ctx.events] == [(step, 6) for step in range(1, 7)]
    assert ctx.events[3][2] == {"loss": 0.25}
    first, second = _ranks(out)
    assert first["use_ddp"] is second["use_ddp"] is True
    assert first["noise"] != second["noise"]
    assert json.loads((out / "physicalai_run.json").read_text(encoding="utf-8"))["global_step"] == 6


def test_cancellation_stops_every_rank_after_the_same_step(
    workers: dict[str, ModuleType],
    two_ranks: SimpleNamespace,
) -> None:
    ctx = _FakeContext()
    ctx.progress = lambda **_event: ctx.cancelled.set()  # type: ignore[method-assign]
    with pytest.raises(_CancelledError) as cancelled:
        workers["gr00t_torchrun"].launch(ctx, two_ranks.argv, two_ranks.config)
    first, second = _ranks(two_ranks.out)
    assert first["steps"] == second["steps"] == cancelled.value.step < 6


def test_a_failure_shows_the_log_of_the_rank_that_failed(
    workers: dict[str, ModuleType],
    two_ranks: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE", "rank1-fails")
    with pytest.raises(RuntimeError, match="exited with status 1") as failure:
        workers["gr00t_torchrun"].launch(_FakeContext(), two_ranks.argv, two_ranks.config)
    assert "fake failure on rank 1" in str(failure.value)


def test_a_failure_shows_the_rank_that_failed_first(workers: dict[str, ModuleType], tmp_path: Path) -> None:
    for rank, failed_at in ((0, 20), (1, 10)):
        log = tmp_path / "id" / "attempt_0" / str(rank)
        log.mkdir(parents=True)
        (log / "stderr.log").write_text(f"rank {rank} died", encoding="utf-8")
        (log / "error.json").touch()
        os.utime(log / "error.json", (failed_at, failed_at))
    assert workers["gr00t_torchrun"]._failure(tmp_path, 1).endswith("rank 1 died")


@pytest.mark.parametrize(
    "signals",
    [[signal.SIGKILL], [signal.SIGTERM], [signal.SIGINT, signal.SIGINT]],
    ids=["killed", "terminated", "ctrl-c-twice"],
)
def test_no_rank_outlives_the_worker(two_ranks: SimpleNamespace, signals: list[signal.Signals]) -> None:
    """Neither ranks stuck in a step nor their data loaders, which also hold the GPU, may stay behind."""
    script = f"""
import sys, threading
from types import SimpleNamespace
import torch
sys.path.insert(0, {str(_WORKER_DIR)!r})
import gr00t_torchrun
torch.cuda.device_count = lambda: 2
ctx = SimpleNamespace(cancelled=threading.Event(), raise_if_cancelled=lambda step: sys.exit(130))
gr00t_torchrun.launch(ctx, {two_ranks.argv!r}, SimpleNamespace(**{vars(two_ranks.config)!r}))
"""
    worker = subprocess.Popen([sys.executable, "-c", script], env={**os.environ, "FAKE": "hangs"})  # ruff: ignore[subprocess-without-shell-equals-true]
    files = [two_ranks.out / f"pids{rank}" for rank in (0, 1)]
    _wait_until(lambda: all(path.is_file() and path.read_text(encoding="utf-8") for path in files))
    processes = [Path("/proc", pid) for path in files for pid in path.read_text(encoding="utf-8").split()]
    assert all(map(_is_running, processes))
    for sig in signals:
        assert worker.poll() is None
        worker.send_signal(sig)
        time.sleep(1)
    worker.wait(timeout=10)
    _wait_until(lambda: not any(map(_is_running, processes)), timeout=10)


def _wait_until(condition: Any, timeout: float = 60) -> None:  # ruff: ignore[any-type]
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.1)


def _is_running(process: Path) -> bool:
    try:
        return (process / "stat").read_text(encoding="utf-8").rpartition(")")[2].split()[0] != "Z"
    except OSError:
        return False


@pytest.mark.parametrize(
    ("num_gpus", "message"),
    [(4, r"num_gpus=4, but only 3 GPU\(s\) are visible"), (3, "global_batch_size=8 does not split evenly")],
)
def test_impossible_multi_gpu_runs_are_refused_before_starting(
    workers: dict[str, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    num_gpus: int,
    message: str,
) -> None:
    monkeypatch.setattr(pytest.importorskip("torch").cuda, "device_count", lambda: 3)
    with pytest.raises(ValueError, match=message):
        workers["gr00t_torchrun"].launch(None, [], SimpleNamespace(num_gpus=num_gpus, global_batch_size=8))
