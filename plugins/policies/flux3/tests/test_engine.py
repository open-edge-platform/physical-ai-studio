# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Engine routing and worker hooks, without provisioning CUDA or installing flux-action."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tomllib
import types
from pathlib import Path

import pytest
from physicalai import isolate
from physicalai.engine import Engine, Run, locked_version

from physicalai_flux3_policy_plugin import engine, envs
from physicalai_flux3_policy_plugin.engine import packaging
from physicalai_flux3_policy_plugin.runtime.descriptor import DEFAULT_SAMPLER

_WORKER = Path(str(envs.WORKER_FILE))


def test_entry_point_and_pins() -> None:
    assert Engine.get("flux3") is engine.Flux3Engine
    assert engine.Flux3Engine.policies() == ["flux3_action"]
    assert engine.Flux3Engine.capabilities("flux3_action").training_accelerators == ("cuda",)
    assert engine.ENV is envs.ENV
    assert engine.WORKER_FILE == envs.WORKER_FILE
    assert _WORKER.name == "worker.py"
    assert locked_version(envs.ENV).public == "0.1.0.dev0"
    assert envs.ENV.for_accelerator("cuda").profile.extras == ()
    env_dir = Path(str(envs.ENV.source.path))
    assert env_dir.parts[-2:] == ("envs", "default")
    lock = tomllib.loads((env_dir / "uv.lock").read_text())
    (flux,) = [package for package in lock["package"] if package["name"] == "flux-action"]
    assert flux["source"]["git"].endswith("#aea7863fbbbda1e282fa7bde2054e290bf09b3f8")


def test_run_sends_studio_paths_to_the_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "train.json"
    config.write_text("{}")
    calls: dict[str, object] = {}
    monkeypatch.setattr(engine, "run_worker", lambda *args, **kwargs: calls.update(args=args, kwargs=kwargs))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    engine.Flux3Engine.run(
        {"config": str(config), "cameras": {"wrist": "observation.images.wrist"}, "overrides": ["steps=5"]},
        dataset=tmp_path,
        output_dir=tmp_path / "run",
        device="cuda:1",
    )
    env, entrypoint = calls["args"]
    kwargs = calls["kwargs"]
    request = kwargs["kwargs"]["request"]
    assert env is envs.ENV
    assert entrypoint == envs.WORKER_FILE
    assert kwargs["accelerator"] == "cuda"
    assert request["index_dir"] == str(tmp_path / "run" / "index")
    assert request["overrides"] == ["steps=5"]
    assert kwargs["extra_env"] == {"CUDA_VISIBLE_DEVICES": "1"}


@pytest.mark.parametrize(
    "settings",
    [{"cameras": {"a": "b"}}, {"config": "x", "cameras": {}}, {"config": "x", "cameras": {"a": "b"}, "extra": 1}],
)
def test_run_rejects_bad_settings(settings: dict, tmp_path: Path) -> None:
    with pytest.raises((TypeError, ValueError)):
        engine._request(settings, dataset=tmp_path, output_dir=tmp_path / "run")


def test_request_accepts_mapping_for_cameras(tmp_path: Path) -> None:
    config = tmp_path / "train.json"
    config.write_text("{}", encoding="utf-8")
    request = engine._request(
        {
            "config": str(config),
            "cameras": types.MappingProxyType({"wrist": "observation.images.wrist"}),
            "index": types.MappingProxyType({"val_episodes": 1}),
        },
        dataset=tmp_path,
        output_dir=tmp_path / "run",
    )
    assert request["cameras"] == {"wrist": "observation.images.wrist"}
    assert request["index"] == {"val_episodes": 1}


def test_recipe_command_line_matches_the_gr00t_one(tmp_path: Path) -> None:
    request = engine.recipe_request([
        "--dataset-path", str(tmp_path),
        "--output-dir", str(tmp_path / "run"),
        "--camera", "scene=observation.images.overview",
        "--camera", "wrist=observation.images.wrist",
        "--max-steps", "2000", "--global-batch-size", "32", "--save-steps", "500", "--save-total-limit", "1",
        "--override", "steps=7",
    ])  # fmt: skip
    assert request["config"] == str(engine.RECIPE)
    assert request["cameras"] == {"scene": "observation.images.overview", "wrist": "observation.images.wrist"}
    assert request["global_batch_size"] == 32
    overrides = request["overrides"]
    assert f"policy.text_encoder_id={engine.BASE_MODEL}:text_encoder" in overrides
    assert {"frozen_steps=133", "trunk_warmup_steps=400", "heads_warmup_steps=133"} <= set(overrides)
    assert {"checkpoint_every=500", "keep_checkpoints=1", "keep_every=null"} <= set(overrides)
    assert overrides[-1] == "steps=7"  # the user's own overrides win


def test_recipe_clamps_warmup_steps_positive_for_small_runs(tmp_path: Path) -> None:
    request = engine.recipe_request([
        "--dataset-path", str(tmp_path), "--output-dir", str(tmp_path / "run"),
        "--camera", "wrist=observation.images.wrist", "--max-steps", "2",
    ])  # fmt: skip
    assert {"steps=2", "frozen_steps=0", "trunk_warmup_steps=1", "heads_warmup_steps=1"} <= set(request["overrides"])


def test_recipe_reads_a_local_base_model_folder(tmp_path: Path) -> None:
    request = engine.recipe_request([
        "--dataset-path", str(tmp_path), "--output-dir", str(tmp_path / "run"),
        "--camera", "wrist=observation.images.wrist", "--base-model-path", str(tmp_path),
    ])  # fmt: skip
    assert f"policy.trunk_weights={tmp_path.resolve()}/flux-3-action-base.safetensors" in request["overrides"]


def test_cli_runs_native_commands_and_the_recipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(engine, "run_cli", lambda env, command, **kwargs: calls.append((env, command, kwargs)) or 0)
    assert engine.Flux3Engine.cli(["export-checkpoint", "--help"]) == 0
    assert calls[-1][1] == ["flux-action", "export-checkpoint", "--help"]
    assert calls[-1][2]["accelerator"] == "cuda"
    args = ["--dataset-path", str(tmp_path), "--output-dir", str(tmp_path / "run"), "--camera", "w=x"]
    assert engine.Flux3Engine.cli(args) == 0
    env, command, kwargs = calls[-1]
    assert env is envs.ENV
    assert command == ()
    assert kwargs["entrypoint"] == envs.WORKER_FILE  # the same worker script Studio's run() uses
    assert kwargs["accelerator"] == "cuda"
    assert kwargs["kwargs"]["request"]["cameras"] == {"w": "x"}


def test_export_runs_export_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_dir = tmp_path / "run"
    checkpoint = run_dir / "step-3"
    checkpoint.mkdir(parents=True)
    (checkpoint / "COMPLETE").write_text("", encoding="utf-8")
    index_dir = run_dir / "index"
    index_dir.mkdir(parents=True)
    (index_dir / "manifest.json").write_text(
        json.dumps({
            "cameras": {
                "images.scene": "observation.images.overview",
                "images.wrist": "observation.images.wrist",
            },
        }),
        encoding="utf-8",
    )
    (run_dir / "flux3_train.json").write_text(
        json.dumps({
            "frame_hw": [240, 320],
            "index_dir": str(index_dir),
        }),
        encoding="utf-8",
    )

    calls: list[tuple[object, object, str, dict]] = []

    def fake_run_job(env: object, entrypoint: object, method: str, **kwargs: object) -> dict[str, str]:
        calls.append((env, entrypoint, method, dict(kwargs)))
        out_dir = Path(kwargs["kwargs"]["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(
            json.dumps({"camera_keys": ["images.scene", "images.wrist"], "action_dim": 6}),
            encoding="utf-8",
        )
        (out_dir / "manifest.json").write_text("{}", encoding="utf-8")
        (out_dir / "model.safetensors").write_bytes(b"weights")
        return {"output_dir": str(out_dir)}

    monkeypatch.setattr(packaging, "run_job", fake_run_job)
    out = engine.Flux3Engine.export(Run("flux3", run_dir, checkpoint), tmp_path / "out")
    assert out == (tmp_path / "out").resolve()
    assert len(calls) == 1
    env, entrypoint, method, kwargs = calls[0]
    assert env is envs.ENV
    assert entrypoint == envs.WORKER_FILE
    assert method == "export_checkpoint"
    assert kwargs["accelerator"] == "cuda"
    assert kwargs["kwargs"]["checkpoint"] == str(checkpoint.resolve())
    assert kwargs["kwargs"]["dtype"] == "bfloat16"

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model"]["artifacts"] == {"flux3": "flux3_action.flux3"}
    assert "callbacks" not in manifest["model"]

    pkg = json.loads((out / "flux3_action.flux3" / "package.json").read_text(encoding="utf-8"))
    assert pkg["format_version"] == 1
    assert pkg["cameras"] == {"images.scene": "overview", "images.wrist": "wrist"}
    assert pkg["frame_hw"] == [240, 320]
    assert pkg["sampler"] == DEFAULT_SAMPLER

    def fail_run_job(*args: object, **kwargs: object) -> None:
        msg = "flux3 worker raised RuntimeError: export failed"
        raise RuntimeError(msg)

    monkeypatch.setattr(packaging, "run_job", fail_run_job)
    with pytest.raises(RuntimeError, match="export failed"):
        engine.Flux3Engine.export(checkpoint, tmp_path / "out-fail")
    assert not (tmp_path / "out-fail").exists()


def _load_worker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> types.ModuleType:
    """Load the worker with stub flux_action modules standing in for upstream."""
    overrides_seen: list[str] = []
    index_calls: list[dict] = []

    class TrainConfig:
        @classmethod
        def from_file(cls, path: str, overrides: list[str]) -> TrainConfig:
            config = cls()
            overrides_seen.extend(overrides)
            output = [item.partition("=")[2].strip('"') for item in overrides if item.startswith("output_dir=")]
            config.steps, config.output_dir, config.policy = 3, output[-1], {"chunk_size": 42}
            config.windows_per_rank, config.grad_accumulation, config.num_workers, config.visits_per_epoch = 16, 2, 8, 1
            return config

        def to_dict(self) -> dict:
            return dict(vars(self))

    stubs = {
        "flux_action": types.ModuleType("flux_action"),
        "flux_action.data.lerobot.index": types.SimpleNamespace(
            index_dataset=lambda *args, **kwargs: index_calls.append(kwargs) or {"counts": {"train_episodes": 9}},
        ),
        "flux_action.training.checkpoint": types.SimpleNamespace(latest_checkpoint=lambda root: f"{root}/step-3"),
        "flux_action.training.trainer": types.SimpleNamespace(TrainConfig=TrainConfig),
        "torch": types.SimpleNamespace(cuda=types.SimpleNamespace(device_count=lambda: 1)),
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("flux3_worker_under_test", _WORKER)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.overrides_seen, worker.index_calls = overrides_seen, index_calls
    worker.request = {
        "config": "c.json",
        "overrides": ["output_dir=/elsewhere"],
        "cameras": {"wrist": "observation.images.wrist"},
        "index": {},
        "source_root": "/data",
        "index_dir": str(tmp_path / "index"),
        "output_dir": str(tmp_path),
    }
    return worker


def test_worker_loads_without_physicalai(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "path", [entry for entry in sys.path if "physicalai" not in entry])
    for name in list(sys.modules):
        if name == "physicalai" or name.startswith(("physicalai.", "physicalai_worker")):
            monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, "physicalai", None)
    monkeypatch.setitem(sys.modules, "physicalai_worker", None)
    spec = importlib.util.spec_from_file_location("flux3_worker_isolated", _WORKER)
    assert spec is not None
    assert spec.loader is not None
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    assert callable(worker.train)


def test_worker_runs_the_trainer_through_ctx(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    worker = _load_worker(monkeypatch, tmp_path)
    calls: list[tuple[list[str], dict]] = []
    ctx = types.SimpleNamespace(run_subprocess=lambda command, **kwargs: calls.append((command, kwargs)))
    assert worker.train(ctx, worker.request) == {"output_dir": str(tmp_path), "checkpoint": f"{tmp_path}/step-3"}
    ((command, kwargs),) = calls
    assert command[-1] == str(tmp_path / "flux3_train.json")
    assert kwargs["total"] == 3
    assert kwargs["is_progress"]({"step": 1, "loss": 0.5})
    assert not kwargs["is_progress"]({"event": "checkpoint", "step": 1})
    assert worker.overrides_seen[-1] == f'output_dir="{tmp_path}"'  # applied after the user's output_dir


@pytest.mark.parametrize(("world", "windows", "accumulation", "visits"), [(4, 8, 1, 29), (1, 16, 2, 29)])
def test_worker_splits_the_global_batch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, world: int, windows: int, accumulation: int, visits: int
) -> None:
    worker = _load_worker(monkeypatch, tmp_path)
    config, command = worker._command({**worker.request, "global_batch_size": 32}, world)
    assert (config.windows_per_rank, config.grad_accumulation) == (windows, accumulation)
    assert config.visits_per_epoch == visits  # 9 episodes must fill one update of 256 windows
    assert worker.index_calls[-1] == {"chunk_size": 42}  # the policy's action chunk
    assert json.loads((tmp_path / "flux3_train.json").read_text())["windows_per_rank"] == windows
    launcher = ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world}"] if world > 1 else []
    assert command == ["python", *launcher, "-m", "flux_action.cli", "train", "--config", str(tmp_path / "flux3_train.json")]


def test_worker_rejects_an_uneven_global_batch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    worker = _load_worker(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="multiple"):
        worker._command({**worker.request, "global_batch_size": 30}, 4)


def test_worker_streams_pai1_progress_in_real_subprocess(tmp_path: Path) -> None:
    stubs = tmp_path / "stubs"
    for package in ("flux_action", "flux_action/data", "flux_action/data/lerobot", "flux_action/training"):
        (stubs / package).mkdir(parents=True)
        (stubs / package / "__init__.py").write_text("", encoding="utf-8")
    (stubs / "torch.py").write_text(
        "class cuda:\n    @staticmethod\n    def device_count():\n        return 1\n",
        encoding="utf-8",
    )
    (stubs / "flux_action/data/lerobot/index.py").write_text(
        "def index_dataset(*args, **kwargs):\n    return {'counts': {'train_episodes': 4}}\n",
        encoding="utf-8",
    )
    (stubs / "flux_action/training/trainer.py").write_text(
        "import json\n"
        "class TrainConfig:\n"
        "    @classmethod\n"
        "    def from_file(cls, path, overrides):\n"
        "        cfg = cls()\n"
        "        out = [json.loads(o.partition('=')[2]) for o in overrides if o.startswith('output_dir=')][-1]\n"
        "        cfg.steps, cfg.output_dir, cfg.policy = 2, out, {'chunk_size': 16}\n"
        "        cfg.windows_per_rank, cfg.grad_accumulation, cfg.num_workers, cfg.visits_per_epoch = 4, 1, 2, 1\n"
        "        return cfg\n"
        "    def to_dict(self):\n"
        "        return dict(vars(self))\n",
        encoding="utf-8",
    )
    (stubs / "flux_action/training/checkpoint.py").write_text(
        "from pathlib import Path\n"
        "def latest_checkpoint(root):\n"
        "    ckpt = Path(root) / 'step-2'\n"
        "    return str(ckpt) if ckpt.is_dir() else None\n",
        encoding="utf-8",
    )
    (stubs / "flux_action/cli.py").write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "cfg = json.loads(Path(sys.argv[sys.argv.index('--config') + 1]).read_text(encoding='utf-8'))\n"
        "print(json.dumps({'event': 'start', 'step': 0}), flush=True)\n"
        "print(json.dumps({'step': 1, 'loss': 0.75}), flush=True)\n"
        "print('plain log line', flush=True)\n"
        "print(json.dumps({'event': 'checkpoint', 'step': 1}), flush=True)\n"
        "print(json.dumps({'step': 2, 'loss': 0.25}), flush=True)\n"
        "(Path(cfg['output_dir']) / 'step-2').mkdir(parents=True, exist_ok=True)\n",
        encoding="utf-8",
    )

    output_dir = tmp_path / "run"
    request = {
        "config": str(tmp_path / "train.json"),
        "overrides": [],
        "cameras": {"wrist": "observation.images.wrist"},
        "index": {},
        "source_root": str(tmp_path / "dataset"),
        "index_dir": str(output_dir / "index"),
        "output_dir": str(output_dir),
    }
    extra_env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [str(stubs), os.environ.get("PYTHONPATH")])),
    }
    events: list[tuple[str, dict[str, object]]] = []
    with isolate.Worker(
        isolate.ExternalInterpreter(sys.executable),
        envs.WORKER_FILE,
        env=extra_env,
        capture_stderr=True,
    ) as worker:
        result = worker.call("train", request=request, on_event=lambda name, data: events.append((name, data)))

    assert result == {"output_dir": str(output_dir), "checkpoint": str(output_dir / "step-2")}
    assert (output_dir / "flux3_train.json").is_file()
    assert events == [
        ("progress", {"step": 1, "total": 2, "metrics": {"loss": 0.75}}),
        ("progress", {"step": 2, "total": 2, "metrics": {"loss": 0.25}}),
    ]
