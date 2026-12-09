# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for plain-Python worker modules run inside the GR00T environments."""

from __future__ import annotations

import importlib
import subprocess  # ruff: ignore[suspicious-subprocess-import]  # Fixed interpreter import-isolation check.
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

_WORKER_DIR = Path(__file__).resolve().parents[1] / "src" / "physicalai_gr00t_policy_plugin" / "worker"


@pytest.fixture
def workers(monkeypatch: pytest.MonkeyPatch) -> dict[str, ModuleType]:
    """Import worker modules the way ``isolate.Worker`` does from ``worker/``.

    Returns:
        The imported worker modules by name.
    """
    monkeypatch.syspath_prepend(str(_WORKER_DIR))
    names = ("gr00t_worker_common", "gr00t_infer_worker", "gr00t_export_worker", "gr00t_train_worker")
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
import gr00t_worker_common
after = set(sys.modules) - before - {{"gr00t_worker_common"}}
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
        workers["gr00t_worker_common"].guard_remote_code()
        with pytest.raises(RuntimeError, match="disabled by Physical AI"):
            dynamic.get_class_from_dynamic_module("x.Y", "repo")
        with pytest.raises(RuntimeError, match="disabled"):
            configuration_auto.get_class_from_dynamic_module("x.Y", "repo")
    finally:
        for module, function in saved.items():
            module.__dict__["get_class_from_dynamic_module"] = function


def test_guard_remote_code_fails_closed_when_symbol_missing_or_not_callable(
    workers: dict[str, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    common = workers["gr00t_worker_common"]

    missing_mod = ModuleType("transformers.dynamic_module_utils")
    monkeypatch.setitem(sys.modules, "transformers.dynamic_module_utils", missing_mod)
    with pytest.raises(RuntimeError, match="is missing"):
        common.guard_remote_code()

    non_callable_mod = ModuleType("transformers.dynamic_module_utils")
    non_callable_mod.get_class_from_dynamic_module = "not-callable"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers.dynamic_module_utils", non_callable_mod)
    with pytest.raises(RuntimeError, match="is not callable"):
        common.guard_remote_code()

    # With a valid callable and allow resolver, trusted entries resolve and others fail closed.
    valid_mod = ModuleType("transformers.dynamic_module_utils")
    valid_mod.get_class_from_dynamic_module = lambda *_a, **_kw: "original"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers.dynamic_module_utils", valid_mod)
    sentinel = object()
    common.guard_remote_code(allow=lambda ref, _path: sentinel if ref == "trusted.Cls" else None)
    assert valid_mod.get_class_from_dynamic_module("trusted.Cls", "repo") is sentinel
    with pytest.raises(RuntimeError, match="disabled by Physical AI"):
        valid_mod.get_class_from_dynamic_module("untrusted.Cls", "repo")


def test_seeded_noise_is_identical_across_call_styles_devices_and_dtypes(workers: dict[str, ModuleType]) -> None:
    torch = pytest.importorskip("torch")
    seed_torch_rng = workers["gr00t_worker_common"].seed_torch_rng
    with seed_torch_rng(7, cpu_randn_only=True):
        native_style = torch.randn(size=(1, 4, 3), dtype=torch.bfloat16, device="cpu")
    with seed_torch_rng(7, cpu_randn_only=True):
        openvino_style = torch.randn(1, 4, 3, dtype=torch.float32)
    with seed_torch_rng(8, cpu_randn_only=True):
        other_seed = torch.randn(1, 4, 3)
    assert native_style.dtype == torch.bfloat16
    torch.testing.assert_close(native_style.float(), openvino_style.bfloat16().float())
    assert not torch.equal(openvino_style, other_seed)

    with seed_torch_rng(42, cpu_randn_only=False):
        first_manual = torch.rand(4)
    with seed_torch_rng(42, cpu_randn_only=False):
        second_manual = torch.rand(4)
    torch.testing.assert_close(first_manual, second_manual)

    with seed_torch_rng(None, cpu_randn_only=True):
        assert torch.randn(2).shape == (2,)


def test_inference_server_loads_predicts_and_resets_directly(
    workers: dict[str, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    infer = workers["gr00t_infer_worker"]
    monkeypatch.setattr(infer, "guard_remote_code", lambda: None)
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
    cache_view = workers["gr00t_infer_worker"]._cache_view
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
    monkeypatch.setattr(export_worker, "guard_remote_code", lambda: None)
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


def test_training_progress_reports_steps_metrics_and_cancellation(workers: dict[str, ModuleType]) -> None:
    class Callback:
        pass

    class Trainer:
        def __init__(self) -> None:
            self.callbacks: list[Any] = []

        def add_callback(self, callback: Any) -> None:  # ruff: ignore[any-type]
            self.callbacks.append(callback)

    ctx = _FakeContext(hosted=True)
    state: dict[str, Any] = {}
    trainer = workers["gr00t_train_worker"].install_hf_progress(Trainer, ctx, callback_base=Callback, state=state)()
    callback = trainer.callbacks[0]
    control = SimpleNamespace(should_training_stop=False)

    # Transformers calls on_log after on_step_end for the same step.
    callback.on_step_end(None, SimpleNamespace(global_step=1, max_steps=3), control)
    assert ctx.events == []
    logs = {"loss": 0.5, "epoch": 0.1, "flag": True, "bad": float("nan")}
    callback.on_log(None, SimpleNamespace(global_step=1, max_steps=3), control, logs=logs)
    assert ctx.events == [(1, 3, {"loss": 0.5, "epoch": 0.1})]

    callback.on_step_end(None, SimpleNamespace(global_step=2, max_steps=3), control)
    ctx.cancelled.set()
    callback.on_step_end(None, SimpleNamespace(global_step=3, max_steps=3), control)
    callback.on_train_end(None, SimpleNamespace(global_step=3, max_steps=3), control)
    assert [step for step, _, _ in ctx.events] == [1, 2, 3]
    assert control.should_training_stop is True
    assert state == {"global_step": 3, "cancelled_step": 3}


def test_hf_progress_records_cancelled_step_when_cancel_arrives_before_on_log(
    workers: dict[str, ModuleType],
) -> None:
    """Cancellation arriving between ``on_step_end`` and ``on_log`` must still set ``cancelled_step``."""

    class Callback:
        pass

    class Trainer:
        def __init__(self) -> None:
            self.callbacks: list[Any] = []

        def add_callback(self, callback: Any) -> None:  # ruff: ignore[any-type]
            self.callbacks.append(callback)

    ctx = _FakeContext(hosted=True)
    state: dict[str, Any] = {}
    trainer = workers["gr00t_worker_common"].install_hf_progress(Trainer, ctx, callback_base=Callback, state=state)()
    callback = trainer.callbacks[0]
    control: Any = SimpleNamespace(should_training_stop=False)

    callback.on_step_end(None, SimpleNamespace(global_step=4, max_steps=10), control)
    assert control.should_training_stop is False
    assert "cancelled_step" not in state

    ctx.cancelled.set()
    callback.on_log(None, SimpleNamespace(global_step=4, max_steps=10), control, logs={"loss": 0.25})
    assert control.should_training_stop is True
    assert state == {"global_step": 4, "cancelled_step": 4}
    assert ctx.events == [(4, 10, {"loss": 0.25})]


def test_train_worker_handles_hosted_and_direct_cli_modes(
    workers: dict[str, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    train_worker = workers["gr00t_train_worker"]
    lerobot_v3 = importlib.import_module("gr00t_lerobot_v3")
    monkeypatch.setattr(train_worker, "guard_remote_code", lambda: None)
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

if "--help" in sys.argv:
    raise SystemExit(0)
if "--bad-flag" in sys.argv:
    raise SystemExit(2)

cfg = SimpleNamespace(
    training=SimpleNamespace(
        num_gpus=2 if "--two-gpus" in sys.argv else 1,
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
    experiment_mod.run = lambda _cfg: None  # type: ignore[attr-defined]
    experiment_mod.Gr00tTrainer = type("Gr00tTrainer", (), {"add_callback": lambda _self, _cb: None})  # type: ignore[attr-defined]
    gr00t_exp_pkg = ModuleType("gr00t.experiment")
    gr00t_exp_pkg.experiment = experiment_mod  # type: ignore[attr-defined]
    transformers_mod = ModuleType("transformers")
    transformers_mod.AutoModel = SimpleNamespace(from_pretrained=lambda *_a, **_kw: None)  # type: ignore[attr-defined]
    transformers_mod.TrainerCallback = type("TrainerCallback", (), {})  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "gr00t", ModuleType("gr00t"))
    monkeypatch.setitem(sys.modules, "gr00t.experiment", gr00t_exp_pkg)
    monkeypatch.setitem(sys.modules, "gr00t.experiment.experiment", experiment_mod)
    monkeypatch.setitem(sys.modules, "transformers", transformers_mod)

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
    assert (out / train_worker.RUN_INFO_NAME).is_file()

    # Multi-GPU guard refuses num_gpus > 1 without a distributed launcher.
    with pytest.raises(ValueError, match="num_gpus=2"):
        train_worker.train(_FakeContext(hosted=True, project=tmp_path), ["--output-dir", str(out), "--two-gpus"])

    # Direct CLI mode propagates SystemExit codes cleanly (--help -> 0, bad flag -> 2).
    with pytest.raises(SystemExit) as help_exit:
        train_worker.train(_FakeContext(hosted=False, project=tmp_path), ["--help"])
    assert help_exit.value.code == 0

    with pytest.raises(SystemExit) as bad_exit:
        train_worker.train(_FakeContext(hosted=False, project=tmp_path), ["--bad-flag"])
    assert bad_exit.value.code == 2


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
    train_worker = workers["gr00t_train_worker"]
    output_dir = train_worker._output_dir(config)
    assert output_dir == (tmp_path / "exp").resolve()
    train_worker._write_run_info(output_dir, {"config": config, "global_step": 3}, "Qwen/Qwen3-VL-2B-Instruct")
    info = (output_dir / train_worker.RUN_INFO_NAME).read_text(encoding="utf-8")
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
    assert workers["gr00t_train_worker"].single_gpu(environ) == kept
    assert environ["CUDA_VISIBLE_DEVICES"] == after
