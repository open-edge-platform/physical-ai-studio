# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""FLUX 3 Runtime packaging, isolated PAI1 adapter round-trip, and import-boundary tests."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from physicalai.inference import InferenceModel
from physicalai.isolate import Environment, environment_record

from physicalai_flux3_policy_plugin import engine, envs
from physicalai_flux3_policy_plugin.engine import packaging
from physicalai_flux3_policy_plugin.runtime.adapter import Flux3RuntimeAdapter, _cuda_visible_devices
from physicalai_flux3_policy_plugin.runtime.descriptor import DEFAULT_SAMPLER

_SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "physicalai_flux3_policy_plugin"


def _make_standalone(
    directory: Path,
    *,
    camera_keys: list[str] | None = None,
    extra_cfg: dict[str, Any] | None = None,
    include_manifest: bool = True,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {
        "action_dim": 6,
        "n_action_steps": 3,
        "camera_keys": camera_keys or ["images.scene", "images.wrist"],
        "sampler": None,
        "num_inference_steps": None,
        "sampler_shift": None,
        "guidance_scale": None,
    }
    if extra_cfg:
        cfg.update(extra_cfg)
    (directory / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (directory / "model.safetensors").write_bytes(b"fake-safetensors")
    if include_manifest:
        (directory / "manifest.json").write_text(json.dumps({"format": "flux3"}), encoding="utf-8")
    return directory


def _make_step_dir(parent: Path, step: int, *, complete: bool = True) -> Path:
    step_dir = parent / f"step-{step}"
    step_dir.mkdir(parents=True, exist_ok=True)
    if complete:
        (step_dir / "COMPLETE").write_text("", encoding="utf-8")
    return step_dir


def _write_worker_stubs(stubs_root: Path, *, state_log: Path | None = None) -> Path:
    """Write minimal pure-NumPy ``torch`` and ``flux_action`` stubs for real-process PAI1 tests."""
    for pkg in ("torch", "torch/nn", "flux_action", "flux_action/models"):
        (stubs_root / pkg).mkdir(parents=True, exist_ok=True)
        (stubs_root / pkg / "__init__.py").write_text("", encoding="utf-8")

    (stubs_root / "torch" / "__init__.py").write_text(
        "import contextlib\n"
        "import numpy as np\n"
        "from . import nn\n"
        "uint8 = np.uint8\n"
        "float32 = np.float32\n"
        "\n"
        "class Tensor:\n"
        "    def __init__(self, arr):\n"
        "        self._arr = np.asarray(arr)\n"
        "    @property\n"
        "    def shape(self):\n"
        "        return self._arr.shape\n"
        "    def permute(self, *dims):\n"
        "        return Tensor(np.transpose(self._arr, dims))\n"
        "    def __getitem__(self, item):\n"
        "        return Tensor(self._arr[item])\n"
        "    def float(self):\n"
        "        return Tensor(self._arr.astype(np.float32))\n"
        "    def round(self):\n"
        "        return Tensor(np.rint(self._arr))\n"
        "    def clamp(self, lo, hi):\n"
        "        return Tensor(np.clip(self._arr, lo, hi))\n"
        "    def to(self, target):\n"
        "        if isinstance(target, str):\n"
        "            return self\n"
        "        return Tensor(self._arr.astype(target))\n"
        "    def cpu(self):\n"
        "        return self\n"
        "    def numpy(self):\n"
        "        return self._arr\n"
        "\n"
        "def from_numpy(arr):\n"
        "    return Tensor(arr)\n"
        "\n"
        "def manual_seed(seed):\n"
        "    return int(seed)\n"
        "\n"
        "@contextlib.contextmanager\n"
        "def no_grad():\n"
        "    yield\n",
        encoding="utf-8",
    )

    (stubs_root / "torch" / "nn" / "functional.py").write_text(
        "import numpy as np\n"
        "from torch import Tensor\n"
        "\n"
        "def interpolate(tensor, size, mode='bilinear', align_corners=False):\n"
        "    arr = tensor.numpy()\n"
        "    h, w = int(size[0]), int(size[1])\n"
        "    if arr.shape[-2:] == (h, w):\n"
        "        return Tensor(arr.copy())\n"
        "    out = np.zeros((*arr.shape[:-2], h, w), dtype=np.float32)\n"
        "    out[...] = float(arr.mean())\n"
        "    return Tensor(out)\n",
        encoding="utf-8",
    )

    (stubs_root / "flux_action" / "models" / "video_vae.py").write_text(
        "def load_video_vae(weights, compile_model=False):\n"
        "    return {'kind': 'vae', 'weights': weights, 'compile_model': compile_model}\n",
        encoding="utf-8",
    )
    (stubs_root / "flux_action" / "models" / "text_encoder.py").write_text(
        "def load_text_encoder(spec, compile_model=False):\n"
        "    return {'kind': 'text', 'spec': spec, 'compile_model': compile_model}\n",
        encoding="utf-8",
    )

    log_literal = repr(str(state_log)) if state_log is not None else "None"
    (stubs_root / "flux_action" / "policy.py").write_text(
        "import json\n"
        "from pathlib import Path\n"
        "from types import SimpleNamespace\n"
        "import numpy as np\n"
        "import torch\n"
        "\n"
        f"_LOG_PATH = {log_literal}\n"
        "\n"
        "def _record(event, payload=None):\n"
        "    if _LOG_PATH is None:\n"
        "        return\n"
        "    with Path(_LOG_PATH).open('a', encoding='utf-8') as f:\n"
        "        f.write(json.dumps({'event': event, 'payload': payload}) + '\\n')\n"
        "\n"
        "class FluxActionPolicy:\n"
        "    def __init__(self, config, device='cuda', video_vae=None, text_encoder=None):\n"
        "        self.config = config\n"
        "        self.device = device\n"
        "        self.video_vae = video_vae\n"
        "        self.text_encoder = text_encoder\n"
        "        self._queue = []\n"
        "        self._tick = 0\n"
        "\n"
        "    @classmethod\n"
        "    def from_pretrained(cls, model_dir, *, device='cuda', video_vae=None, text_encoder=None):\n"
        "        import os\n"
        "        raw = json.loads((Path(model_dir) / 'config.json').read_text(encoding='utf-8'))\n"
        "        if raw.get('fail_load'):\n"
        "            raise RuntimeError('simulated checkpoint load failure')\n"
        "        cfg = SimpleNamespace(\n"
        "            camera_order=list(raw['camera_keys']),\n"
        "            action_dim=int(raw.get('action_dim', 6)),\n"
        "            n_action_steps=int(raw.get('n_action_steps', 3)),\n"
        "            sampler=raw.get('sampler'),\n"
        "            num_inference_steps=raw.get('num_inference_steps'),\n"
        "            sampler_shift=raw.get('sampler_shift'),\n"
        "            guidance_scale=raw.get('guidance_scale'),\n"
        "            inference_seed=int(raw.get('inference_seed', 0)),\n"
        "            video_vae_id=raw.get('video_vae_id'),\n"
        "            text_encoder_id=raw.get('text_encoder_id'),\n"
        "        )\n"
        "        _record('from_pretrained', {\n"
        "            'device': device,\n"
        "            'video_vae': video_vae,\n"
        "            'text_encoder': text_encoder,\n"
        "            'hf_hub_offline': os.environ.get('HF_HUB_OFFLINE'),\n"
        "        })\n"
        "        return cls(cfg, device=device, video_vae=video_vae, text_encoder=text_encoder)\n"
        "\n"
        "    def prepare_inference(self, *, compile=False):\n"
        "        _record('prepare_inference', {\n"
        "            'compile': compile,\n"
        "            'sampler': self.config.sampler,\n"
        "            'num_inference_steps': self.config.num_inference_steps,\n"
        "            'sampler_shift': self.config.sampler_shift,\n"
        "            'guidance_scale': self.config.guidance_scale,\n"
        "            'inference_seed': self.config.inference_seed,\n"
        "        })\n"
        "        return True\n"
        "\n"
        "    def reset(self):\n"
        "        self._queue.clear()\n"
        "        self._tick = 0\n"
        "        _record('reset', {'seed': self.config.inference_seed})\n"
        "\n"
        "    def select_action(self, batch):\n"
        "        state = batch['state'].numpy()[0]\n"
        "        if not self._queue:\n"
        "            rng = np.random.default_rng(int(self.config.inference_seed) + self._tick)\n"
        "            cam_means = [float(batch[k].numpy().mean()) / 255.0 for k in self.config.camera_order]\n"
        "            base = state.astype(np.float32) + float(sum(cam_means)) + float(len(batch['task'][0])) * 1e-3\n"
        "            for step_idx in range(self.config.n_action_steps):\n"
        "                noise = rng.standard_normal(self.config.action_dim).astype(np.float32) * 0.01\n"
        "                self._queue.append(base + step_idx * 0.1 + noise)\n"
        "        self._tick += 1\n"
        "        action = self._queue.pop(0)\n"
        "        return torch.Tensor(action[None, :])\n",
        encoding="utf-8",
    )
    return stubs_root


def _test_env() -> Environment:
    """Return an Environment matching ENV's source without requiring flux-action dist-info."""
    return Environment(
        source=envs.ENV.source,
        profiles=envs.ENV.profiles,
        name="default",
        owner="flux3",
        package=None,
    )


def test_export_from_training_run_resolves_highest_step_and_index_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run"
    _make_step_dir(run_dir, 10)
    _make_step_dir(run_dir, 50)
    _make_step_dir(run_dir, 5)
    index_dir = run_dir / "index"
    index_dir.mkdir(parents=True)
    (index_dir / "manifest.json").write_text(
        json.dumps({
            "cameras": {
                "scene": "observation.images.overview",
                "images.wrist": "observation.images.wrist",
            },
        }),
        encoding="utf-8",
    )
    (run_dir / "flux3_train.json").write_text(
        json.dumps({
            "frame_hw": [192, 256],
            "index_dir": str(index_dir),
        }),
        encoding="utf-8",
    )

    seen_checkpoints: list[str] = []

    def fake_run_job(env: object, entrypoint: object, method: str, **kwargs: object) -> dict[str, str]:
        assert method == "export_checkpoint"
        seen_checkpoints.append(kwargs["kwargs"]["checkpoint"])
        _make_standalone(Path(kwargs["kwargs"]["output_dir"]))
        return {"output_dir": kwargs["kwargs"]["output_dir"]}

    monkeypatch.setattr(packaging, "run_job", fake_run_job)
    pkg_dir = engine.Flux3Engine.export(run_dir, tmp_path / "pkg")

    assert seen_checkpoints == [str((run_dir / "step-50").resolve())]
    manifest = json.loads((pkg_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["policy"]["name"] == "flux3_action"
    assert manifest["model"]["artifacts"] == {"flux3": "flux3_action.flux3"}
    assert "callbacks" not in manifest["model"]

    desc = json.loads((pkg_dir / "flux3_action.flux3" / "package.json").read_text(encoding="utf-8"))
    assert desc["format_version"] == 1
    assert desc["policy"] == "flux3_action"
    assert desc["model_dir"] == "model"
    assert desc["cameras"] == {"images.scene": "overview", "images.wrist": "wrist"}
    assert desc["frame_hw"] == [192, 256]
    assert desc["sampler"] == DEFAULT_SAMPLER
    assert desc["environment"] == environment_record(envs.ENV, accelerator="cuda")


def test_export_skips_incomplete_and_symlinked_step_checkpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "run"
    _make_step_dir(run_dir, 10, complete=True)
    _make_step_dir(run_dir, 50, complete=False)
    external_step = _make_step_dir(tmp_path / "external", 90, complete=True)
    (run_dir / "step-90").symlink_to(external_step, target_is_directory=True)
    (run_dir / "flux3_train.json").write_text(json.dumps({"frame_hw": [256, 256]}), encoding="utf-8")

    seen_checkpoints: list[str] = []

    def fake_run_job(env: object, entrypoint: object, method: str, **kwargs: object) -> dict[str, str]:
        seen_checkpoints.append(kwargs["kwargs"]["checkpoint"])
        _make_standalone(Path(kwargs["kwargs"]["output_dir"]))
        return {"output_dir": kwargs["kwargs"]["output_dir"]}

    monkeypatch.setattr(packaging, "run_job", fake_run_job)
    engine.Flux3Engine.export(run_dir, tmp_path / "pkg")
    assert seen_checkpoints == [str((run_dir / "step-10").resolve())]

    # Direct incomplete step-N and direct symlinked step-N are both rejected.
    with pytest.raises(ValueError, match="COMPLETE"):
        engine.Flux3Engine.export(run_dir / "step-50", tmp_path / "pkg-incomplete")
    with pytest.raises(ValueError, match="symbolic link"):
        engine.Flux3Engine.export(run_dir / "step-90", tmp_path / "pkg-symlink")


def test_export_standalone_requires_manifest_and_allowlists_copied_files(tmp_path: Path) -> None:
    incomplete_standalone = _make_standalone(tmp_path / "no-manifest", include_manifest=False)
    with pytest.raises(ValueError, match=r"manifest\.json"):
        engine.Flux3Engine.export(incomplete_standalone, tmp_path / "out-no-manifest", frame_hw=(256, 256))

    standalone = _make_standalone(tmp_path / "standalone")
    (standalone / "config.native.json").write_text("{}", encoding="utf-8")
    (standalone / "policy_preprocessor.json").write_text("{}", encoding="utf-8")
    (standalone / "secret.txt").write_text("do-not-copy", encoding="utf-8")
    (standalone / "notes.md").write_text("extra", encoding="utf-8")

    pkg = engine.Flux3Engine.export(standalone, tmp_path / "pkg", frame_hw=(256, 256))
    model_dir = pkg / "flux3_action.flux3" / "model"
    assert (model_dir / "config.json").is_file()
    assert (model_dir / "config.native.json").is_file()
    assert (model_dir / "manifest.json").is_file()
    assert (model_dir / "model.safetensors").is_file()
    assert (model_dir / "policy_preprocessor.json").is_file()
    assert not (model_dir / "secret.txt").exists()
    assert not (model_dir / "notes.md").exists()


def test_export_requires_frame_hw_without_train_config(tmp_path: Path) -> None:
    standalone = _make_standalone(tmp_path / "standalone")
    with pytest.raises(ValueError, match="frame_hw"):
        engine.Flux3Engine.export(standalone, tmp_path / "pkg-no-hw")


def test_export_from_standalone_defaults_short_camera_names_and_stores_option_a_overrides(tmp_path: Path) -> None:
    standalone = _make_standalone(tmp_path / "standalone")
    pkg_default = engine.Flux3Engine.export(standalone, tmp_path / "pkg-default", frame_hw=(256, 256))
    desc_default = json.loads((pkg_default / "flux3_action.flux3" / "package.json").read_text(encoding="utf-8"))
    assert desc_default["cameras"] == {"images.scene": "scene", "images.wrist": "wrist"}
    assert desc_default["frame_hw"] == [256, 256]
    assert "video_vae_id" not in desc_default
    assert "text_encoder_id" not in desc_default
    assert (pkg_default / "flux3_action.flux3" / "model" / "model.safetensors").read_bytes() == b"fake-safetensors"

    pkg_custom = engine.Flux3Engine.export(
        standalone,
        tmp_path / "pkg-custom",
        cameras={"scene": "observation.images.overview", "images.wrist": "wrist"},
        frame_hw=(128, 128),
        sampler={"num_inference_steps": 8, "guidance_scale_action": 2.5},
        video_vae_id="/local/video_vae.safetensors",
        text_encoder_id="/local/text_encoder",
    )
    desc_custom = json.loads((pkg_custom / "flux3_action.flux3" / "package.json").read_text(encoding="utf-8"))
    assert desc_custom["cameras"] == {"images.scene": "overview", "images.wrist": "wrist"}
    assert desc_custom["frame_hw"] == [128, 128]
    assert desc_custom["sampler"]["num_inference_steps"] == 8
    assert desc_custom["sampler"]["guidance_scale_action"] == 2.5
    assert desc_custom["sampler"]["sampler"] == "euler"
    assert desc_custom["video_vae_id"] == "/local/video_vae.safetensors"
    assert desc_custom["text_encoder_id"] == "/local/text_encoder"


def test_export_rejects_invalid_backend_dtype_options_and_component_ids(tmp_path: Path) -> None:
    standalone = _make_standalone(tmp_path / "standalone")
    with pytest.raises(ValueError, match="native"):
        engine.Flux3Engine.export(standalone, tmp_path / "out1", backend="onnx", frame_hw=(256, 256))
    with pytest.raises(ValueError, match="dtype"):
        engine.Flux3Engine.export(standalone, tmp_path / "out2", dtype="fp8", frame_hw=(256, 256))
    with pytest.raises(ValueError, match="extra options"):
        engine.Flux3Engine.export(standalone, tmp_path / "out3", frame_hw=(256, 256), bogus=True)
    with pytest.raises(ValueError, match="video_vae_id"):
        engine.Flux3Engine.export(standalone, tmp_path / "out4", frame_hw=(256, 256), video_vae_id="   ")
    with pytest.raises(ValueError, match="text_encoder_id"):
        engine.Flux3Engine.export(standalone, tmp_path / "out5", frame_hw=(256, 256), text_encoder_id="")


@pytest.mark.parametrize(
    "bad_sampler",
    [
        {"__dict__": {}},
        {"n_action_steps": 1},
        {"steps": 8},
        {"num_inference_steps": True},
        {"num_inference_steps": 0},
        {"guidance_scale": float("nan")},
        {"sampler": ""},
    ],
)
def test_sampler_allowlist_rejected_in_export_and_adapter(
    tmp_path: Path,
    bad_sampler: dict[str, Any],
) -> None:
    standalone = _make_standalone(tmp_path / "standalone")
    with pytest.raises(ValueError, match="sampler"):
        engine.Flux3Engine.export(standalone, tmp_path / "out", frame_hw=(256, 256), sampler=bad_sampler)

    with pytest.raises(ValueError, match="sampler"):
        Flux3RuntimeAdapter(device="cuda", sampler=bad_sampler)

    pkg = engine.Flux3Engine.export(standalone, tmp_path / "valid-pkg", frame_hw=(256, 256))
    artifact = pkg / "flux3_action.flux3"
    pkg_json = artifact / "package.json"
    original = json.loads(pkg_json.read_text(encoding="utf-8"))
    val = next(iter(bad_sampler.values()))
    if isinstance(val, float) and np.isnan(val):
        return
    pkg_json.write_text(json.dumps({**original, "sampler": bad_sampler}), encoding="utf-8")
    with pytest.raises(ValueError, match="sampler"):
        Flux3RuntimeAdapter(device="cuda").load(artifact)


def test_adapter_device_validation_and_offline_defaults() -> None:
    adapter = Flux3RuntimeAdapter()
    assert adapter.device == "cuda"
    assert adapter._offline is False
    assert adapter._hub_offline is True

    for bad_device in ("cpu", "xpu", "mps", "cuda_fake"):
        with pytest.raises(ValueError, match="CUDA"):
            Flux3RuntimeAdapter(device=bad_device)


def test_adapter_rejects_path_escape_bad_format_policy_and_env_mismatch(tmp_path: Path) -> None:
    standalone = _make_standalone(tmp_path / "standalone")
    pkg = engine.Flux3Engine.export(standalone, tmp_path / "pkg", frame_hw=(256, 256))
    artifact = pkg / "flux3_action.flux3"
    pkg_json = artifact / "package.json"
    original = json.loads(pkg_json.read_text(encoding="utf-8"))

    # Path escape via model_dir
    pkg_json.write_text(json.dumps({**original, "model_dir": "../outside"}), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes"):
        Flux3RuntimeAdapter().load(artifact)

    # Bad format_version
    pkg_json.write_text(json.dumps({**original, "format_version": 99}), encoding="utf-8")
    with pytest.raises(ValueError, match="format_version"):
        Flux3RuntimeAdapter().load(artifact)

    # Bad policy name
    pkg_json.write_text(json.dumps({**original, "policy": "other_policy"}), encoding="utf-8")
    with pytest.raises(ValueError, match="policy"):
        Flux3RuntimeAdapter().load(artifact)

    # Environment key mismatch
    bad_env = {**original["environment"], "key": "0" * 64}
    pkg_json.write_text(json.dumps({**original, "environment": bad_env}), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        Flux3RuntimeAdapter().load(artifact)


def test_cuda_visible_devices_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert _cuda_visible_devices("cuda") == {}
    assert _cuda_visible_devices("cpu") == {}
    assert _cuda_visible_devices("cuda:2") == {"CUDA_VISIBLE_DEVICES": "2"}

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6")
    assert _cuda_visible_devices("cuda:1") == {"CUDA_VISIBLE_DEVICES": "5"}
    with pytest.raises(ValueError, match="outside CUDA_VISIBLE_DEVICES"):
        _cuda_visible_devices("cuda:3")
    with pytest.raises(ValueError, match="Invalid CUDA device"):
        _cuda_visible_devices("cuda:abc")


def test_real_process_pai1_roundtrip_reset_and_reload_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stubs = _write_worker_stubs(tmp_path / "stubs", state_log=tmp_path / "worker.jsonl")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [str(stubs), os.environ.get("PYTHONPATH")])))
    # Ensure host HF_HUB_OFFLINE=0 cannot bypass hub_offline=True inside the worker.
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")

    standalone = _make_standalone(tmp_path / "standalone")
    pkg = engine.Flux3Engine.export(
        standalone,
        tmp_path / "pkg",
        cameras={"images.scene": "overview", "images.wrist": "wrist"},
        frame_hw=(32, 32),
        video_vae_id="/cached/vae.safetensors",
        text_encoder_id="/cached/text_encoder",
    )

    obs = {
        "images": {
            "overview": np.full((24, 24, 3), 120, dtype=np.uint8),
            "wrist": np.full((24, 24, 3), 60, dtype=np.uint8),
        },
        "state": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32),
        "task": "pick up the red block",
    }

    with InferenceModel(
        pkg,
        device="cuda",
        seed=42,
        interpreter=sys.executable,
        env_override=_test_env(),
    ) as model:
        assert model.backend == "flux3"
        assert model.callbacks == []

        # Run 5 ticks across the 3-step stub action chunk boundary.
        actions = [model.select_action(obs) for _ in range(5)]
        for action in actions:
            assert action.shape == (6,)
            assert action.dtype == np.float32
            assert np.isfinite(action).all()

        # InferenceModel.reset() must forward directly to adapter.reset() -> worker reset().
        log_before_reset = (tmp_path / "worker.jsonl").read_text(encoding="utf-8").splitlines()
        resets_before = sum(1 for line in log_before_reset if json.loads(line)["event"] == "reset")
        model.reset()
        log_after_reset = (tmp_path / "worker.jsonl").read_text(encoding="utf-8").splitlines()
        resets_after = sum(1 for line in log_after_reset if json.loads(line)["event"] == "reset")
        assert resets_after == resets_before + 1

        # Verify reset + seed propagation reproduces the deterministic stub's first action.
        replayed_first = model.select_action(obs)
        np.testing.assert_allclose(replayed_first, actions[0], rtol=0.0, atol=0.0)

        # Verify reload failure rollback preserves the currently loaded worker.
        bad_standalone = _make_standalone(tmp_path / "bad_standalone", extra_cfg={"fail_load": True})
        bad_pkg = engine.Flux3Engine.export(
            bad_standalone,
            tmp_path / "bad_pkg",
            cameras={"images.scene": "overview", "images.wrist": "wrist"},
            frame_hw=(32, 32),
        )
        with pytest.raises(Exception, match="simulated checkpoint load failure"):
            model.adapter.load(bad_pkg / "flux3_action.flux3")

        # Existing worker is still intact and serves predictions.
        still_alive = model.select_action(obs)
        assert still_alive.shape == (6,)
        assert np.isfinite(still_alive).all()

    events = [json.loads(line) for line in (tmp_path / "worker.jsonl").read_text(encoding="utf-8").splitlines()]
    from_pretrained_event = next(e for e in events if e["event"] == "from_pretrained")
    assert from_pretrained_event["payload"]["video_vae"]["weights"] == "/cached/vae.safetensors"
    assert from_pretrained_event["payload"]["text_encoder"]["spec"] == "/cached/text_encoder"
    assert from_pretrained_event["payload"]["hf_hub_offline"] == "1"
    prepare_event = next(e for e in events if e["event"] == "prepare_inference")
    assert prepare_event["payload"]["inference_seed"] == 42
    assert prepare_event["payload"]["sampler"] == "euler"


def test_worker_export_checkpoint_and_adapter_edge_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util
    import types

    spec = importlib.util.spec_from_file_location("flux3_worker_export_test", Path(str(envs.WORKER_FILE)))
    assert spec is not None
    assert spec.loader is not None
    worker_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker_mod)

    seen: list[list[str]] = []
    ctx = types.SimpleNamespace(run_subprocess=lambda cmd, **kwargs: seen.append(list(cmd)))
    res = worker_mod.export_checkpoint(ctx, checkpoint="/run/step-10", output_dir="/out/model", dtype="float32")
    assert res == {"output_dir": "/out/model"}
    assert seen == [
        [
            "python",
            "-m",
            "flux_action.cli",
            "export-checkpoint",
            "--checkpoint",
            "/run/step-10",
            "--output",
            "/out/model",
            "--dtype",
            "float32",
        ],
    ]

    with pytest.raises(ValueError, match="sampler"):
        worker_mod._apply_sampler_settings(types.SimpleNamespace(), {"__dict__": {}})

    stubs = _write_worker_stubs(tmp_path / "stubs")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [str(stubs), os.environ.get("PYTHONPATH")])))
    single_standalone = _make_standalone(tmp_path / "single", camera_keys=["images.wrist"])
    single_pkg = engine.Flux3Engine.export(single_standalone, tmp_path / "single-pkg", frame_hw=(32, 32))
    artifact = single_pkg / "flux3_action.flux3"

    with Flux3RuntimeAdapter(device="cuda", interpreter=sys.executable, env_override=_test_env()) as adapter:
        adapter.load(artifact)
        # Single-camera fallback + observation.state fallback
        out = adapter.predict({
            "images": {"any_single_cam": np.zeros((16, 16, 3), dtype=np.uint8)},
            "observation.state": np.zeros((1, 6), dtype=np.float32),
            "task": "reach",
        })
        assert out["action"].shape == (1, 1, 6)
        assert np.isfinite(out["action"]).all()

        with pytest.raises(ValueError, match="finite 1D state"):
            adapter.predict({
                "images": {"wrist": np.zeros((16, 16, 3), dtype=np.uint8)},
                "state": np.array([1.0, np.nan, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
                "task": "reach",
            })

    # Mismatched camera_order between package.json and model config.json
    pkg_json = artifact / "package.json"
    desc = json.loads(pkg_json.read_text(encoding="utf-8"))
    desc["cameras"] = {"images.scene": "scene"}
    pkg_json.write_text(json.dumps(desc), encoding="utf-8")
    with pytest.raises(ValueError, match="camera_order"):
        Flux3RuntimeAdapter(device="cuda", interpreter=sys.executable, env_override=_test_env()).load(artifact)


def test_runtime_register_imports_nothing_heavy_in_fresh_subprocess() -> None:
    code = (
        "import json, sys\n"
        "from physicalai_flux3_policy_plugin.runtime import register\n"
        "registered = []\n"
        "class DummyRegistry:\n"
        "    def register_lazy_module(self, name, module_path, *, extensions):\n"
        "        registered.append((name, module_path, tuple(extensions)))\n"
        "register(DummyRegistry())\n"
        "loaded = set(sys.modules)\n"
        "forbidden = [\n"
        "    m for m in (\n"
        "        'physicalai.engine',\n"
        "        'physicalai.inference',\n"
        "        'torch',\n"
        "        'physicalai_flux3_policy_plugin.runtime.adapter',\n"
        "        'physicalai_flux3_policy_plugin.worker',\n"
        "    )\n"
        "    if m in loaded\n"
        "]\n"
        "print(json.dumps({'registered': registered, 'forbidden': forbidden}))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    result = json.loads(proc.stdout)
    assert result["forbidden"] == []
    assert result["registered"] == [
        ["flux3", "physicalai_flux3_policy_plugin.runtime.adapter", [".flux3"]],
    ]


def test_importing_runtime_adapter_before_physicalai_inference_has_no_circular_import() -> None:
    code = (
        "import json, sys\n"
        "from physicalai_flux3_policy_plugin.runtime.adapter import Flux3RuntimeAdapter\n"
        "from physicalai.inference.adapters.registry import adapter_registry\n"
        "cls = adapter_registry.get_class('flux3')\n"
        "print(json.dumps({\n"
        "    'same': cls is Flux3RuntimeAdapter,\n"
        "    'has_engine': 'physicalai.engine' in sys.modules,\n"
        "    'has_torch': 'torch' in sys.modules,\n"
        "}))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    result = json.loads(proc.stdout)
    assert result == {"same": True, "has_engine": False, "has_torch": False}


def test_ast_enforces_worker_and_runtime_import_boundaries() -> None:
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imports: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imports.add(node.module)
                imports.update(alias.name for alias in node.names)

        rel = path.relative_to(_SRC_ROOT).as_posix()
        if rel == "worker.py":
            assert not any(name == "physicalai" or name.startswith("physicalai.") for name in imports), (
                f"worker.py must never import physicalai: {sorted(imports)}"
            )
        else:
            assert not any(
                name == "worker" or name.endswith(".worker") or ".worker." in name for name in imports
            ), f"Host module {rel} must never import worker.py: {sorted(imports)}"

        if rel.startswith("runtime/"):
            assert not any(
                name in {"torch", "physicalai.engine"} or name.startswith(("torch.", "physicalai.engine."))
                for name in imports
            ), f"Runtime module {rel} must not import torch or physicalai.engine: {sorted(imports)}"
        if rel == "runtime/descriptor.py":
            assert not any(
                name == "physicalai" or name.startswith(("physicalai.", "numpy", "torch"))
                for name in imports
            ), f"runtime/descriptor.py must remain pure stdlib: {sorted(imports)}"
