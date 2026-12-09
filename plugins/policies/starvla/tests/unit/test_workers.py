# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Worker callbacks, cancellation, and model normalization without framework imports."""

import importlib
import json
import subprocess  # ruff: ignore[suspicious-subprocess-import]  # Fixed interpreter and worker path.
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader

from physicalai_starvla_policy_plugin import envs as environments


class _FakeCancelledError(Exception):
    """Stand-in for ``isolate``'s ``WorkerCancelledError`` in unit tests."""


class _FakeContext:
    """Minimal stand-in for ``isolate``'s ``WorkerContext``."""

    CancelledError = _FakeCancelledError

    def __init__(self, events: list[dict], cancelled: threading.Event) -> None:
        self.hosted = True
        self.cancelled = cancelled
        self._events = events

    def progress(self, step: int, total: int | None = None, metrics: dict | None = None) -> None:
        self._events.append({"type": "progress", "step": step, "total": total, "metrics": metrics or {}})

    def raise_if_cancelled(self, step: int | None = None) -> None:
        del step
        if self.cancelled.is_set():
            raise _FakeCancelledError


@pytest.fixture
def train_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    monkeypatch.syspath_prepend(str(Path(str(environments.WORKER_DIR))))
    worker = importlib.import_module("starvla_train_worker")
    events: list[dict] = []
    cancelled = threading.Event()
    ctx = _FakeContext(events, cancelled)
    monkeypatch.setattr(worker, "restrict_remote_code", lambda: None)
    monkeypatch.setattr(worker, "restore_qwen3_vl_hidden_states", lambda: None)
    monkeypatch.setenv("PHYSICALAI_STARVLA_PROVENANCE", json.dumps(environments.QWENGR00T.provenance()))
    monkeypatch.setenv("PHYSICALAI_STARVLA_FRAMEWORK", "QwenGR00T")
    backbone = tmp_path / "Qwen3-VL"
    backbone.mkdir()
    (backbone / "config.json").write_text('{"model_type": "qwen3_vl"}')
    cfg = SimpleNamespace(
        framework=SimpleNamespace(name="QwenGR00T", qwenvl=SimpleNamespace(base_vlm=str(backbone))),
        trainer=SimpleNamespace(max_train_steps=2),
        datasets=SimpleNamespace(vla_data=SimpleNamespace(data_root_dir="data", data_mix="libero_goal")),
        run_root_dir=str(tmp_path),
        run_id="run",
    )

    class Trainer:
        completed_steps = 1
        config = cfg
        _train_step = Mock(return_value={"loss": 0.1})
        _log_metrics = Mock()

    def native_main(config: SimpleNamespace) -> None:
        output = Path(config.run_root_dir) / config.run_id
        (output / "final_model").mkdir(parents=True)
        (output / "final_model" / "model.safetensors").write_bytes(b"fake")
        (output / "config.full.yaml").write_text("full config")
        (output / "dataset_statistics.json").write_text('{"franka": {}}')
        trainer = Trainer()
        trainer._train_step([])
        trainer._log_metrics({"loss": 0.1, "nan": float("nan")})

    native = SimpleNamespace(VLATrainer=Trainer, main=native_main, _get_state_dict=lambda *_: {})
    for module, value in {
        "omegaconf": SimpleNamespace(
            OmegaConf=SimpleNamespace(load=lambda _: cfg, from_dotlist=Mock(return_value={}), merge=lambda *_: cfg),
        ),
        "starVLA": SimpleNamespace(),
        "starVLA.model": SimpleNamespace(),
        "starVLA.model.framework": SimpleNamespace(),
        "starVLA.model.framework.share_tools": SimpleNamespace(apply_config_compat=lambda c: c),
        "starVLA.training": SimpleNamespace(train_starvla=native),
        "starVLA.training.trainer_utils": SimpleNamespace(),
    }.items():
        monkeypatch.setitem(sys.modules, module, value)
    return SimpleNamespace(worker=worker, ctx=ctx, events=events, cancelled=cancelled, cfg=cfg, trainer=Trainer)


def test_training_events_and_record(train_worker: SimpleNamespace) -> None:
    original_step = train_worker.trainer._train_step
    result = train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml"])
    output, checkpoint = Path(result["output_dir"]), Path(result["checkpoint"])
    assert checkpoint.is_file()
    assert train_worker.events == [{"type": "progress", "step": 1, "total": 2, "metrics": {"loss": 0.1}}]
    assert train_worker.trainer._train_step is original_step
    assert train_worker.cfg.trainer.save_format == "safetensors"
    record = json.loads((output / "physicalai_run.json").read_text())
    assert record["environment"] == environments.QWENGR00T.provenance()
    assert record["unnorm_key"] == "franka"
    assert (output / "config.yaml").read_text() == "full config"


@pytest.mark.parametrize(("configured", "used"), [("torchvision_av", "pyav"), ("pyav", "pyav"), ("decord", "decord")])
def test_torchvision_av_videos_decode_with_pyav(train_worker: SimpleNamespace, configured: str, used: str) -> None:
    # torchvision 0.29 has no VideoReader, which StarVLA's torchvision_av backend needs.
    train_worker.cfg.datasets.vla_data.video_backend = configured
    train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml"])
    assert train_worker.cfg.datasets.vla_data.video_backend == used


def test_dotlist_overrides_are_not_silently_discarded(train_worker: SimpleNamespace) -> None:
    train_worker.worker.train(
        train_worker.ctx,
        [
            "--config_yaml",
            "unused.yaml",
            "run_id=studio",
            "--trainer.max_train_steps=20",
            'run_root_dir="/path with spaces"',
        ],
    )
    sys.modules["omegaconf"].OmegaConf.from_dotlist.assert_called_once_with([
        "run_id=studio",
        "trainer.max_train_steps=20",
        'run_root_dir="/path with spaces"',
    ])


def test_invalid_override_fails_instead_of_being_ignored(train_worker: SimpleNamespace) -> None:
    with pytest.raises(SystemExit) as exc:
        train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml", "--run_id", "studio"])
    assert exc.value.code == 2


def test_cancel_restores_native_hooks(train_worker: SimpleNamespace) -> None:
    original_step = train_worker.trainer._train_step
    train_worker.cancelled.set()
    with pytest.raises(train_worker.ctx.CancelledError):
        train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml"])
    assert train_worker.trainer._train_step is original_step


def test_config_for_another_framework_is_rejected(
    train_worker: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The host chose the environment for one framework; the worker refuses to train another."""
    train_worker.cfg.framework.name = "QwenPI"
    with pytest.raises(ValueError, match="differs from 'QwenGR00T'"):
        train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml"])
    monkeypatch.delenv("PHYSICALAI_STARVLA_FRAMEWORK")
    with pytest.raises(ValueError, match="through the StarVLA engine"):
        train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml"])


def test_qwenpi_trains_when_the_host_chose_it(train_worker: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    train_worker.cfg.framework.name = "QwenPI"
    monkeypatch.setenv("PHYSICALAI_STARVLA_FRAMEWORK", "QwenPI")

    result = train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml"])

    assert Path(result["checkpoint"]).is_file()
    assert [event["type"] for event in train_worker.events] == ["progress"]


def test_inference_refuses_a_checkpoint_of_another_framework(
    train_worker: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    del train_worker
    worker = importlib.import_module("starvla_infer_worker")
    monkeypatch.setattr(worker, "restrict_remote_code", lambda: None)
    monkeypatch.setattr(worker, "restore_qwen3_vl_hidden_states", lambda: None)
    config = SimpleNamespace(framework=SimpleNamespace(name="QwenPI"))
    for module, value in {
        "omegaconf": SimpleNamespace(OmegaConf=SimpleNamespace(load=lambda _: config)),
        "deployment": SimpleNamespace(),
        "deployment.model_server": SimpleNamespace(),
        "deployment.model_server.policy_wrapper": SimpleNamespace(PolicyServerWrapper=Mock()),
    }.items():
        monkeypatch.setitem(sys.modules, module, value)
    (tmp_path / "model" / "checkpoints").mkdir(parents=True)
    (tmp_path / "model" / "checkpoints" / "model.safetensors").write_bytes(b"fake")

    with pytest.raises(ValueError, match="different StarVLA frameworks"):
        worker.Policy(tmp_path, {"checkpoint": "model/checkpoints/model.safetensors", "policy": "QwenGR00T"}, "cuda")


@pytest.mark.parametrize("bad_checkpoint", ["model.safetensors", "x/model.safetensors"])
def test_workers_reject_shallow_checkpoint_paths(
    train_worker: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bad_checkpoint: str,
) -> None:
    del train_worker
    infer_worker = importlib.import_module("starvla_infer_worker")
    ov_worker = importlib.import_module("starvla_openvino_export")
    monkeypatch.setattr(infer_worker, "restrict_remote_code", lambda: None)
    monkeypatch.setattr(infer_worker, "restore_qwen3_vl_hidden_states", lambda: None)
    monkeypatch.setattr(ov_worker, "restrict_remote_code", lambda: None)
    monkeypatch.setattr(ov_worker, "restore_qwen3_vl_hidden_states", lambda: None)
    for module, value in {
        "omegaconf": SimpleNamespace(OmegaConf=SimpleNamespace(load=Mock())),
        "deployment": SimpleNamespace(),
        "deployment.model_server": SimpleNamespace(),
        "deployment.model_server.policy_wrapper": SimpleNamespace(PolicyServerWrapper=Mock()),
        "deployment.model_server.policy_norm_processor": SimpleNamespace(_resolve_robot_type=Mock()),
        "starVLA.dataloader": SimpleNamespace(),
        "starVLA.dataloader.gr00t_lerobot": SimpleNamespace(),
        "starVLA.dataloader.gr00t_lerobot.registry": SimpleNamespace(ROBOT_TYPE_CONFIG_MAP={}),
    }.items():
        monkeypatch.setitem(sys.modules, module, value)
    target = tmp_path / bad_checkpoint
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"fake")
    descriptor = {"checkpoint": bad_checkpoint, "policy": "QwenGR00T"}
    (tmp_path / "package.json").write_text(json.dumps(descriptor))

    with pytest.raises(ValueError, match=r"model/checkpoints/model\.safetensors"):
        infer_worker.Policy(tmp_path, descriptor, "cuda")
    with pytest.raises(ValueError, match=r"model/checkpoints/model\.safetensors"):
        ov_worker.load(ov_worker.Export(tmp_path, tmp_path / "out", "fp16", image_size=(4, 4)))


@pytest.fixture
def cotraining(train_worker: SimpleNamespace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    # A co-training config, and fakes for upstream's co-training trainer, VLM data table and accelerator.
    annotations = tmp_path / "vqa.json"
    annotations.write_text("[]")
    (tmp_path / "images").mkdir()
    cfg = train_worker.cfg
    cfg.datasets.vlm_data = SimpleNamespace(
        dataset_use="libero_vqa%50",
        sources={"libero_vqa": {"annotation_path": str(annotations), "data_path": str(tmp_path / "images")}},
        model_type=None,
        video_fps=1,
        num_workers=0,
    )
    cfg.trainer.loss_scale = SimpleNamespace(vlm=0.1)
    cfg.trainer.freeze_modules = "qwen_vl_interface.model.model.visual"
    registry: dict[str, dict] = {"upstream": {}}
    saved: list[dict] = []
    tensor = torch.arange(4)

    class Accelerator:
        def get_state_dict(self, model: object) -> dict:  # ruff: ignore[no-self-use]
            del model
            return {"embedding": tensor, "head": tensor}

    accelerator = Accelerator()

    class Trainer:
        completed_steps = 1
        config = cfg
        _train_step = Mock(return_value={"action_dit_loss": 0.1, "vlm_loss": 0.2})
        _log_metrics = Mock()

    def native_main(config: SimpleNamespace) -> None:
        output = Path(config.run_root_dir) / config.run_id
        (output / "final_model").mkdir(parents=True)
        (output / "final_model" / "model.safetensors").write_bytes(b"fake")
        (output / "config.full.yaml").write_text("full config")
        (output / "dataset_statistics.json").write_text('{"franka": {}}')
        trainer = Trainer()
        trainer._train_step([], [{"vlm": "batch"}])
        trainer._log_metrics({"action_dit_loss": 0.1, "vlm_loss": 0.2})
        saved.append(accelerator.get_state_dict(object()))
        loaders.append(sys.modules["starVLA.dataloader"].make_vlm_dataloader(config)["train_dataloader"])

    cotrain = SimpleNamespace(VLAMTrainer=Trainer, main=native_main, accelerator=accelerator)
    data_config = SimpleNamespace(data_dict=registry)
    llavajson = SimpleNamespace(qwen_data_config=data_config)
    plugins: list[object] = []
    loaders: list[DataLoader] = []

    def make_vlm_dataloader(config: object) -> dict[str, DataLoader]:
        del config
        return {"train_dataloader": DataLoader([1, 2], batch_size=1, num_workers=4)}

    class DeepSpeedPlugin:
        def __init__(self) -> None:
            msg = "DeepSpeed is not installed"
            raise ImportError(msg)

    accelerate = SimpleNamespace(DeepSpeedPlugin=DeepSpeedPlugin)

    class Training:
        # Stands in for starVLA.training: importing the co-trainer builds its DeepSpeed plugin, as upstream's does.
        train_starvla = sys.modules["starVLA.training"].train_starvla

        def __getattr__(self, name: str) -> object:
            if name != "train_starvla_cotrain":
                raise AttributeError(name)
            plugins.append(accelerate.DeepSpeedPlugin())
            return cotrain

    video = SimpleNamespace(size={"shortest_edge": 4096, "longest_edge": 25165824}, min_frames=4, max_frames=768, fps=2)
    processor = SimpleNamespace(video_processor=video)
    transformers = SimpleNamespace(AutoProcessor=SimpleNamespace(from_pretrained=lambda _path: processor))
    for module, value in {
        "accelerate": accelerate,
        "transformers": transformers,
        "starVLA.training": Training(),
        "starVLA.dataloader": SimpleNamespace(qwenvl_llavajson=llavajson, make_vlm_dataloader=make_vlm_dataloader),
        "starVLA.dataloader.qwenvl_llavajson": llavajson,
        "starVLA.dataloader.qwenvl_llavajson.qwen_data_config": data_config,
    }.items():
        monkeypatch.setitem(sys.modules, module, value)
    return SimpleNamespace(
        **vars(train_worker),
        registry=registry,
        saved=saved,
        accelerator=accelerator,
        images=tmp_path / "images",
        plugins=plugins,
        loaders=loaders,
        make_vlm_dataloader=make_vlm_dataloader,
        deepspeed=accelerate,
        deepspeed_plugin=DeepSpeedPlugin,
    )


def test_cotraining_runs_upstreams_cotrainer_with_registered_vlm_data(cotraining: SimpleNamespace) -> None:
    sft_step = cotraining.trainer._train_step

    result = cotraining.worker.train(cotraining.ctx, ["--config_yaml", "unused.yaml"])

    assert Path(result["checkpoint"]).is_file()
    sft_step.assert_not_called()  # The SFT trainer was not used.
    assert cotraining.events[0]["metrics"] == {"action_dit_loss": 0.1, "vlm_loss": 0.2}
    assert cotraining.registry["libero_vqa"]["data_path"] == f"{cotraining.images}/"
    assert "upstream" in cotraining.registry
    vlm_data = cotraining.cfg.datasets.vlm_data
    assert vlm_data.model_type == "qwen3vl"
    # Unset video settings keep the backbone's own; set ones are kept.
    assert (vlm_data.video_min_pixels, vlm_data.video_max_pixels) == (4096, 25165824)
    assert (vlm_data.video_min_frames, vlm_data.video_max_frames, vlm_data.video_fps) == (4, 768, 1)
    # Tied tensors are saved as separate storage, and the accelerator is restored afterwards.
    (state,) = cotraining.saved
    assert state["embedding"].untyped_storage().data_ptr() != state["head"].untyped_storage().data_ptr()
    assert "get_state_dict" not in vars(cotraining.accelerator)
    # Upstream's co-trainer builds a DeepSpeed plugin at import; single-GPU mode gets none, as for SFT.
    assert cotraining.plugins == [None]
    # Upstream's VLM loader is rebuilt with the configured workers, and the factory restored.
    ((loader,),) = [cotraining.loaders]
    assert loader.num_workers == 0
    assert list(loader) == [1, 2] or [int(batch) for batch in loader] == [1, 2]
    assert sys.modules["starVLA.dataloader"].make_vlm_dataloader is cotraining.make_vlm_dataloader
    assert cotraining.deepspeed.DeepSpeedPlugin is cotraining.deepspeed_plugin


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda cfg: setattr(cfg.datasets.vlm_data, "dataset_use", "unknown_vqa"), "dataset_use name"),
        (lambda cfg: cfg.datasets.vlm_data.sources["libero_vqa"].update(data_path="images"), "absolute"),
        (lambda cfg: setattr(cfg.datasets.vlm_data, "model_type", "qwen2.5vl"), "model_type=qwen3vl"),
        (lambda cfg: setattr(cfg.trainer, "freeze_modules", "qwen_vl_interface"), "leave part of qwen_vl_interface"),
        (lambda cfg: delattr(cfg.trainer, "loss_scale"), "loss_scale.vlm"),
        (lambda cfg: setattr(cfg.datasets.vlm_data, "num_workers", -1), "num_workers"),
    ],
)
def test_cotraining_config_is_checked_before_training(
    cotraining: SimpleNamespace,
    change: Callable[[SimpleNamespace], object],
    message: str,
) -> None:
    change(cotraining.cfg)

    with pytest.raises(ValueError, match=message):
        cotraining.worker.train(cotraining.ctx, ["--config_yaml", "unused.yaml"])
    assert cotraining.saved == []


def test_qwenfast_trains_with_the_configured_fast_tokenizer(
    train_worker: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    folders: list[Path] = []
    monkeypatch.setattr(train_worker.worker, "use_fast_tokenizer", folders.append)
    monkeypatch.setenv("PHYSICALAI_STARVLA_FRAMEWORK", "QwenFast")
    train_worker.cfg.framework.name = "QwenFast"
    train_worker.cfg.framework.action_model = SimpleNamespace(fast_tokenizer_path=str(tmp_path / "fast"))
    with pytest.raises(ValueError, match="-Action"):
        train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml"])
    action = tmp_path / "Qwen3-VL-4B-Instruct-Action"
    action.mkdir()
    (action / "config.json").write_text('{"model_type": "qwen3_vl"}')
    train_worker.cfg.framework.qwenvl.base_vlm = str(action)

    train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml"])

    assert folders == [tmp_path / "fast"]
    assert train_worker.cfg.framework.action_model.fast_tokenizer_path == str(tmp_path / "fast")


def _qwen35(root: Path) -> Path:
    folder = root / "Qwen3.5-0.8B"
    folder.mkdir()
    (folder / "config.json").write_text('{"model_type": "qwen3_5"}')
    return folder


def test_a_qwen35_backbone_trains_in_the_environment_chosen_for_it(
    train_worker: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qwen35 = _qwen35(tmp_path)
    qwen3_vl = train_worker.cfg.framework.qwenvl.base_vlm
    train_worker.cfg.framework.qwenvl.base_vlm = str(qwen35)
    # Unless the host chose the Qwen3.5 backbone type, the worker refuses it.
    with pytest.raises(ValueError, match="Use a local Qwen3-VL backbone"):
        train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml"])

    monkeypatch.setenv("PHYSICALAI_STARVLA_BACKBONE", "qwen3_5")
    result = train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml"])
    assert Path(result["checkpoint"]).is_file()

    train_worker.cfg.framework.qwenvl.base_vlm = qwen3_vl
    with pytest.raises(ValueError, match=r"Use a local Qwen3\.5 backbone with Qwen3\.5 in its directory name"):
        train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml"])


def test_a_qwen3_vl_moe_backbone_is_refused_before_training(train_worker: SimpleNamespace, tmp_path: Path) -> None:
    # Its path dispatches to StarVLA's Qwen3-VL wrapper, which would load it as a dense model without its experts.
    moe = tmp_path / "Qwen3-VL-30B-A3B-Instruct"
    moe.mkdir()
    (moe / "config.json").write_text('{"model_type": "qwen3_vl_moe"}')
    train_worker.cfg.framework.qwenvl.base_vlm = str(moe)

    with pytest.raises(ValueError, match="Qwen3-VL MoE backbones are not supported"):
        train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml"])
    train_worker.trainer._train_step.assert_not_called()


def test_cotraining_needs_a_qwen3_vl_backbone(
    cotraining: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cotraining.cfg.framework.qwenvl.base_vlm = str(_qwen35(tmp_path))
    monkeypatch.setenv("PHYSICALAI_STARVLA_BACKBONE", "qwen3_5")

    with pytest.raises(ValueError, match="supports Qwen3-VL backbones"):
        cotraining.worker.train(cotraining.ctx, ["--config_yaml", "unused.yaml"])
    assert cotraining.saved == []


def test_all_devices_needs_two_visible_gpus(train_worker: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    supervise = Mock()
    monkeypatch.setattr(train_worker.worker, "supervise", supervise)
    monkeypatch.setattr(train_worker.worker, "visible_gpus", lambda: 1)

    with pytest.raises(ValueError, match="needs at least two; this worker sees 1"):
        train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml", "--all_devices"])
    supervise.assert_not_called()


def _fake_ranks(train_worker: SimpleNamespace, commands: list, *, cancelled: bool = False) -> object:
    """Stand in for the torchrun ranks: record the command, report one step and write the run's outputs.

    Returns:
        A replacement for the worker's ``supervise``.
    """

    def supervise(command: list[str], *, send: object, cancelled: object, **_kwargs: object) -> bool:
        del cancelled
        commands.append(command)
        send({"type": "progress", "step": 2, "total": 2, "metrics": {"loss": 0.1}})
        output = Path(train_worker.cfg.run_root_dir) / train_worker.cfg.run_id
        (output / "final_model").mkdir(parents=True)
        (output / "final_model" / "model.safetensors").write_bytes(b"fake")
        (output / "config.full.yaml").write_text("full config")
        (output / "dataset_statistics.json").write_text('{"franka": {}}')
        return was_cancelled

    was_cancelled = cancelled
    return supervise


def test_all_devices_supervises_one_rank_per_gpu_and_records_the_run(
    train_worker: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[list[str]] = []
    monkeypatch.setattr(train_worker.worker, "supervise", _fake_ranks(train_worker, commands))
    monkeypatch.setattr(train_worker.worker, "visible_gpus", lambda: 2)
    train_worker.trainer._train_step.reset_mock()

    result = train_worker.worker.train(
        train_worker.ctx,
        ["--config_yaml", "unused.yaml", "--all_devices", "trainer.max_train_steps=2"],
    )
    output, checkpoint = Path(result["output_dir"]), Path(result["checkpoint"])

    (command,) = commands
    assert "--nproc_per_node=2" in command
    assert command[-3:] == ["--config_yaml", "unused.yaml", "trainer.max_train_steps=2"]
    assert "--all_devices" not in command
    assert Path(command[command.index("--nproc_per_node=2") + 1]).name == "starvla_train_worker.py"
    # The supervisor relays rank 0's events and records the run; it trains nothing itself.
    assert {"type": "progress", "step": 2, "total": 2, "metrics": {"loss": 0.1}} in train_worker.events
    train_worker.trainer._train_step.assert_not_called()
    assert checkpoint.is_file()
    assert json.loads((output / "physicalai_run.json").read_text())["unnorm_key"] == "franka"


def test_a_cancelled_multi_gpu_run_is_reported_as_cancelled(
    train_worker: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(train_worker.worker, "supervise", _fake_ranks(train_worker, [], cancelled=True))
    monkeypatch.setattr(train_worker.worker, "visible_gpus", lambda: 2)

    with pytest.raises(train_worker.ctx.CancelledError):
        train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml", "--all_devices"])


def test_cotraining_is_refused_on_several_gpus(cotraining: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    supervise = Mock()
    monkeypatch.setattr(cotraining.worker, "supervise", supervise)
    monkeypatch.setattr(cotraining.worker, "visible_gpus", lambda: 2)

    with pytest.raises(ValueError, match="Co-training runs on one GPU"):
        cotraining.worker.train(cotraining.ctx, ["--config_yaml", "unused.yaml", "--all_devices"])
    supervise.assert_not_called()
    assert cotraining.saved == []


def test_a_rank_trains_with_ddp_looking_for_unused_parameters(
    train_worker: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("accelerate")
    directory = tmp_path / "ranks"
    directory.mkdir()
    monkeypatch.setenv(train_worker.worker.DISTRIBUTED_DIR_VARIABLE, str(directory))
    monkeypatch.setenv("RANK", "0")
    native = sys.modules["starVLA.training"].train_starvla
    native.accelerator = SimpleNamespace(ddp_handler=None)
    handlers = []
    main = native.main

    def rank_main(config: SimpleNamespace) -> None:
        handlers.append(native.accelerator.ddp_handler)
        main(config)

    monkeypatch.setattr(native, "main", rank_main)

    result = train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml"])
    output, checkpoint = Path(result["output_dir"]), Path(result["checkpoint"])

    assert handlers[0].find_unused_parameters is True
    assert native.accelerator.ddp_handler is None  # Restored.
    # A rank never speaks the engine protocol: rank 0's progress goes to the supervisor's file.
    assert train_worker.events == []
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    assert [event["type"] for event in events] == ["progress"]
    assert checkpoint.is_file()
    assert not (output / "physicalai_run.json").exists()


def test_a_rank_stopped_by_a_cancellation_exits_cleanly(
    train_worker: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Torchrun treats a nonzero rank as failed and kills the others; a cancelled rank exits with zero."""
    pytest.importorskip("accelerate")
    directory = tmp_path / "ranks"
    directory.mkdir()
    (directory / "cancel").touch()
    monkeypatch.setenv(train_worker.worker.DISTRIBUTED_DIR_VARIABLE, str(directory))
    monkeypatch.setenv("RANK", "1")
    sys.modules["starVLA.training"].train_starvla.accelerator = SimpleNamespace(ddp_handler=None)
    monkeypatch.setattr(sys, "argv", ["starvla_train_worker.py", "--config_yaml", "unused.yaml"])

    assert train_worker.worker.main() == 0
    assert train_worker.events == []


def _cosmos(
    root: Path,
    name: str = "Cosmos-Predict2-2B-Video2World",
    pipeline: str = "Cosmos2VideoToWorldPipeline",
) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "model_index.json").write_text(json.dumps({"_class_name": pipeline}))
    return folder


def test_a_world_model_framework_trains_on_its_cosmos_predict2_folder(
    train_worker: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PHYSICALAI_STARVLA_FRAMEWORK", "CosmoPredict2GR00T")
    monkeypatch.setenv("PHYSICALAI_STARVLA_BACKBONE", "cosmos_predict2")
    framework = train_worker.cfg.framework
    framework.name = "CosmoPredict2GR00T"
    framework.world_model = SimpleNamespace()
    with pytest.raises(ValueError, match=r"reads its backbone from framework\.world_model\.base_wm"):
        train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml"])
    # StarVLA would load another model, or the folder is not a Cosmos-Predict2 pipeline.
    framework.world_model.base_wm = str(_cosmos(tmp_path / "a", name="world-model"))
    with pytest.raises(ValueError, match="StarVLA picks the world model by its path"):
        train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml"])
    framework.world_model.base_wm = str(_cosmos(tmp_path / "b", pipeline="WanPipeline"))
    with pytest.raises(ValueError, match="materialized Cosmos-Predict2 diffusers folder"):
        train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml"])
    cosmos = _cosmos(tmp_path)
    framework.world_model.base_wm = str(cosmos)

    result = train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml"])
    output = Path(result["output_dir"])

    assert framework.world_model.base_wm == str(cosmos.resolve())
    assert json.loads((output / "physicalai_run.json").read_text())["backbone_path"] == str(cosmos.resolve())


def _wan(root: Path, name: str, z_dim: int) -> Path:
    folder = root / name
    (folder / "vae").mkdir(parents=True)
    (folder / "model_index.json").write_text('{"_class_name": "WanPipeline"}')
    (folder / "vae" / "config.json").write_text(json.dumps({"z_dim": z_dim}))
    return folder


def test_wan_frameworks_train_on_wan22_ti2v_and_refuse_wan21(
    train_worker: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PHYSICALAI_STARVLA_FRAMEWORK", "WanGR00T")
    monkeypatch.setenv("PHYSICALAI_STARVLA_BACKBONE", "wan2_2")
    framework = train_worker.cfg.framework
    framework.name = "WanGR00T"
    framework.world_model = SimpleNamespace(base_wm=str(_wan(tmp_path / "a", "Wan2.1-T2V-1.3B-Diffusers", 16)))
    with pytest.raises(ValueError, match=r"Wan2\.1's 8x VAE gives 1,560 DiT tokens"):
        train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml"])
    wan = _wan(tmp_path, "Wan2.2-TI2V-5B-Diffusers", 48)
    framework.world_model.base_wm = str(wan)

    result = train_worker.worker.train(train_worker.ctx, ["--config_yaml", "unused.yaml"])
    output = Path(result["output_dir"])

    assert json.loads((output / "physicalai_run.json").read_text())["backbone_path"] == str(wan.resolve())


def test_world_model_frameworks_do_not_cotrain(
    cotraining: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PHYSICALAI_STARVLA_FRAMEWORK", "CosmoPredict2GR00T")
    monkeypatch.setenv("PHYSICALAI_STARVLA_BACKBONE", "cosmos_predict2")
    cotraining.cfg.framework.name = "CosmoPredict2GR00T"
    cotraining.cfg.framework.world_model = SimpleNamespace(base_wm=str(_cosmos(tmp_path)))

    with pytest.raises(ValueError, match="supports Qwen3-VL backbones"):
        cotraining.worker.train(cotraining.ctx, ["--config_yaml", "unused.yaml"])


def test_world_model_packages_load_their_backbone_as_the_world_model(
    train_worker: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del train_worker
    worker = importlib.import_module("starvla_infer_worker")
    monkeypatch.setattr(worker, "restrict_remote_code", lambda: None)
    monkeypatch.setattr(worker, "restore_qwen3_vl_hidden_states", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    config = SimpleNamespace(framework=SimpleNamespace(name="CosmoPredict2GR00T"))
    wrapper = Mock(side_effect=RuntimeError("wrapper built"))
    for module, value in {
        "omegaconf": SimpleNamespace(OmegaConf=SimpleNamespace(load=lambda _: config)),
        "deployment": SimpleNamespace(),
        "deployment.model_server": SimpleNamespace(),
        "deployment.model_server.policy_wrapper": SimpleNamespace(PolicyServerWrapper=wrapper),
    }.items():
        monkeypatch.setitem(sys.modules, module, value)
    (tmp_path / "model" / "checkpoints").mkdir(parents=True)
    (tmp_path / "model" / "checkpoints" / "model.safetensors").write_bytes(b"fake")
    (tmp_path / "Cosmos-Predict2").mkdir()
    descriptor = {
        "checkpoint": "model/checkpoints/model.safetensors",
        "policy": "CosmoPredict2GR00T",
        "backbone": "Cosmos-Predict2",
        "unnorm_key": "franka",
    }

    with pytest.raises(RuntimeError, match="wrapper built"):
        worker.Policy(tmp_path, descriptor, "cuda")

    folder = (tmp_path / "Cosmos-Predict2").resolve()
    assert wrapper.call_args.kwargs["config_overrides"] == [f"framework.world_model.base_wm={folder}"]


def test_inference_handler_delegates_to_policy(
    train_worker: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    del train_worker
    worker = importlib.import_module("starvla_infer_worker")
    seen: list[dict] = []

    class FakePolicy:
        def __init__(self, artifact: Path, descriptor: dict, device: str) -> None:
            self.seen = seen
            self.seen.append({"artifact": artifact, "descriptor": descriptor, "device": device})

        def predict(self, message: dict) -> dict[str, np.ndarray]:
            self.seen.append(message)
            return {"action.arm": np.ones((2, 2), dtype=np.float32)}

    monkeypatch.setattr(worker, "Policy", FakePolicy)
    handler = worker.InferenceHandler()
    with pytest.raises(RuntimeError, match="before predicting"):
        handler.predict({}, {}, "pick")
    with pytest.raises(RuntimeError, match="before resetting"):
        handler.reset()

    assert handler.load(str(tmp_path), {"policy": "QwenGR00T"}, "cuda") == {}
    out = handler.predict({"video.main": np.zeros((2, 2, 3), np.uint8)}, {}, "pick", seed=7)
    assert out["actions"]["action.arm"].shape == (2, 2)
    assert seen[0]["artifact"] == tmp_path
    assert seen[1]["seed"] == 7
    assert handler.reset() == {}


def test_tied_weights_keep_both_keys_in_safetensors(tmp_path: Path, train_worker: SimpleNamespace) -> None:
    tensor = torch.arange(6).reshape(2, 3)
    state = {"embedding": tensor, "head": tensor, "transposed": tensor.T}
    result = train_worker.worker._saveable_state_dict(state)
    path = tmp_path / "model.safetensors"
    save_file(result, path)
    restored = load_file(path)
    assert set(restored) == set(state)
    for key, value in state.items():
        torch.testing.assert_close(restored[key], value)
    assert state["embedding"] is state["head"]


def test_inference_applies_state_transforms_once(
    train_worker: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del train_worker
    worker = importlib.import_module("starvla_infer_worker")

    class ToTensor:
        apply_to = ("state.a", "state.b")

        def __call__(self, state: dict) -> dict:
            assert all(isinstance(value, np.ndarray) for value in state.values())
            return {key: torch.as_tensor(value) for key, value in state.items()}

    class Normalize:
        apply_to = ("state.a", "state.b")

        def __call__(self, state: dict) -> dict:
            return {key: value * 2 for key, value in state.items()}

    monkeypatch.setitem(
        sys.modules,
        "starVLA.dataloader.gr00t_lerobot.transform.state_action",
        SimpleNamespace(
            StateActionToTensor=ToTensor,
            StateActionTransform=Normalize,
        ),
    )
    policy = worker.Policy.__new__(worker.Policy)
    policy.uses_state = True
    policy.io = {"cameras": {"video.main": "front"}, "state": {"state.a": [0, 1], "state.b": [1, 2]}}
    policy.processor = SimpleNamespace(
        transform=SimpleNamespace(transforms=[ToTensor(), Normalize()]),
        state_keys=["state.b", "state.a"],
        action_keys=["action.arm"],
        action_key_dims={"action.arm": 2},
    )
    predict = Mock(return_value={"actions": np.ones((1, 3, 2), np.float32)})
    policy.wrapper = SimpleNamespace(predict_action=predict)
    result = policy.predict({
        "video": {"video.main": np.zeros((8, 9, 3), np.uint8)},
        "state": {"state.a": np.array([[1]], np.float32), "state.b": np.array([[2]], np.float32)},
        "task": "pick",
    })
    np.testing.assert_array_equal(predict.call_args.kwargs["examples"][0]["state"], [[4, 2]])
    assert result["action.arm"].shape == (3, 2)


def test_inference_leaves_out_state_a_checkpoint_was_not_trained_on(
    train_worker: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Older packages still map state; a checkpoint trained without include_state never receives it."""
    del train_worker
    worker = importlib.import_module("starvla_infer_worker")
    monkeypatch.setitem(
        sys.modules,
        "starVLA.dataloader.gr00t_lerobot.transform.state_action",
        SimpleNamespace(StateActionToTensor=object, StateActionTransform=object),
    )
    policy = worker.Policy.__new__(worker.Policy)
    policy.uses_state = False
    policy.io = {"cameras": {"video.main": "front"}, "state": {"state.a": [0, 1]}}
    policy.processor = SimpleNamespace(action_keys=["action.arm"], action_key_dims={"action.arm": 2})
    predict = Mock(return_value={"actions": np.ones((1, 3, 2), np.float32)})
    policy.wrapper = SimpleNamespace(predict_action=predict)

    policy.predict({
        "video": {"video.main": np.zeros((8, 9, 3), np.uint8)},
        "state": {"state.a": np.array([[1]], np.float32)},
        "task": "pick",
    })

    assert "state" not in predict.call_args.kwargs["examples"][0]


def test_inference_accepts_only_the_current_step(train_worker: SimpleNamespace) -> None:
    del train_worker
    worker = importlib.import_module("starvla_infer_worker")

    worker.check_single_step(SimpleNamespace(observation_indices=[0], state_indices=[0]))
    # Some upstream DataConfigs (oxe_bridge) set the indices to None, meaning the current step.
    worker.check_single_step(SimpleNamespace(observation_indices=None, state_indices=None))
    with pytest.raises(ValueError, match="Observation-history"):
        worker.check_single_step(SimpleNamespace(observation_indices=[-1, 0], state_indices=[0]))


def test_mapping_check_follows_the_state_the_checkpoint_was_trained_on(train_worker: SimpleNamespace) -> None:
    del train_worker
    worker = importlib.import_module("starvla_infer_worker")
    processor = SimpleNamespace(action_key_dims={"action.arm": 2}, state_key_dims={"state.a": 1})
    io = {"action": {"action.arm": [0, 2]}, "state": {"state.a": [0, 1]}}

    worker.check_mapping(io, processor, uses_state=True)
    # Without state in training, a stale or empty state mapping is ignored.
    worker.check_mapping({**io, "state": {"state.other": [0, 5]}}, processor, uses_state=False)
    worker.check_mapping({**io, "state": {}}, processor, uses_state=False)
    with pytest.raises(ValueError, match="trained with proprioceptive state"):
        worker.check_mapping({**io, "state": {}}, processor, uses_state=True)
    with pytest.raises(ValueError, match="state keys or widths"):
        worker.check_mapping({**io, "state": {"state.a": [0, 2]}}, processor, uses_state=True)
    with pytest.raises(ValueError, match="action keys or widths"):
        worker.check_mapping({**io, "action": {"action.arm": [0, 3]}}, processor, uses_state=False)


@pytest.mark.parametrize(
    "module_name",
    [
        "starvla_train_worker",
        "starvla_infer_worker",
        "starvla_openvino_export",
    ],
)
def test_workers_import_with_only_worker_dir_on_sys_path(
    module_name: str,
    tmp_path: Path,
) -> None:
    """Isolated launches place only ``WORKER_DIR`` on ``sys.path``; every worker must import cleanly."""
    worker_dir = str(Path(str(environments.WORKER_DIR)).resolve())
    code = (
        "import importlib, sys; "
        "sys.path.insert(0, sys.argv[1]); "
        "importlib.import_module(sys.argv[2]); "
        "assert 'physicalai_starvla_policy_plugin' not in sys.modules"
    )
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]  # No untrusted arguments.
        [sys.executable, "-I", "-c", code, worker_dir, module_name],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
