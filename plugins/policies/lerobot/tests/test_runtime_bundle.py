# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for LeRobot export enablements, bundle packaging, and Tier 2/3 execution."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import openvino as ov
import pytest
from openvino import opset13 as opset
from physicalai import isolate
from physicalai.engine import Engine
from safetensors.numpy import save_file as save_safetensors

from physicalai_lerobot_policy_plugin import engine as engine_module
from physicalai_lerobot_policy_plugin import envs as envs_module
from physicalai_lerobot_policy_plugin.engine import LeRobotEngine, LeRobotExportOptions
from physicalai_lerobot_policy_plugin.engine.packaging import package_lerobot_bundle
from physicalai_lerobot_policy_plugin.envs import EXPORT_ENV
from physicalai_lerobot_policy_plugin.runtime.bundle import (
    ActionTokensSpec,
    BundleManifest,
    IsolatedBundleExecutor,
    LeRobotBundleAdapter,
    _read_package_metadata,
    _resolve_export_environment,
    _to_bundle_frame,
)
from physicalai_lerobot_policy_plugin.runtime.openvino import OpenVINOBundleExecutor, _ActionDecoder
from physicalai_lerobot_policy_plugin.validation import require_supported_policy


def _write_ov_bundle(
    bundle_dir: Path,
    *,
    with_history: bool = False,
    with_carry: bool = False,
    with_noise: bool = False,
) -> Path:
    """Build a real OpenVINO IR `.lerobot-bundle` with zero PyTorch."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    state_shape = [2, 3] if with_history else [3]
    state = opset.parameter(state_shape, np.float32, name="state")
    params = [state]
    inputs = ["observation.state"]
    expr = opset.multiply(state, opset.constant(np.array(2.0, dtype=np.float32)))
    if with_carry:
        carry_in = opset.parameter([3], np.float32, name="carry")
        params.append(carry_in)
        inputs.append("carry")
        expr = opset.add(expr, carry_in)
    if with_noise:
        noise_in = opset.parameter([3], np.float32, name="noise")
        params.append(noise_in)
        inputs.append("noise")
        expr = opset.add(expr, opset.multiply(noise_in, opset.constant(np.array(0.0, dtype=np.float32))))

    action_out = expr if with_history else opset.reshape(expr, opset.constant(np.array([1, 3], dtype=np.int64)), False)
    outputs_nodes = [action_out, expr] if with_carry else [action_out]
    outputs_names = ["action", "carry"] if with_carry else ["action"]
    ov.save_model(ov.Model(outputs_nodes, params, "tiny"), str(bundle_dir / "model.xml"), compress_to_fp16=False)

    if with_history:
        frames = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        expected = frames * 2.0
    elif with_carry:
        frames = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], dtype=np.float32)
        expected = np.array([[4.0, 8.0, 12.0]], dtype=np.float32)
    else:
        frames = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        expected = np.array([[2.0, 4.0, 6.0]], dtype=np.float32)

    test_tensors: dict[str, np.ndarray] = {"observation.state": frames, "action": expected}
    if with_noise:
        test_tensors["noise"] = np.zeros((2, 3) if with_carry else (3,), dtype=np.float32)
    save_safetensors(test_tensors, str(bundle_dir / "test.safetensors"))

    manifest: dict[str, Any] = {
        "format_version": 1,
        "backend": "openvino",
        "runtime": "openvino",
        "runtime_imports": ["openvino", "physicalai_lerobot_policy_plugin.enablements.openvino.runtime"],
        "programs": {"model": {"file": "model.xml", "data": "model.bin"}},
        "runs": [{"name": "model", "program": "model", "inputs": inputs, "outputs": outputs_names}],
        "action_scale": [1.0, 1.0, 1.0],
        "tolerance": 1e-4,
        "test_case": "test.safetensors",
    }
    if with_history:
        manifest["history"] = {"observation.state": 2}
    if with_carry:
        manifest["carry"] = {"carry": [3]}
    if with_noise:
        manifest["noise_shape"] = [3]
    (bundle_dir / "export.json").write_text(json.dumps(manifest), encoding="utf-8")
    return bundle_dir


def _make_ckpt(root: Path, policy: str = "act", *, preprocessor: dict[str, Any] | None = None) -> Path:
    ckpt = root / "pretrained_model"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "config.json").write_text(json.dumps({"type": policy}), encoding="utf-8")
    if preprocessor is not None:
        (ckpt / "policy_preprocessor.json").write_text(json.dumps(preprocessor), encoding="utf-8")
    return ckpt


def _stub_export_job(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_run_job(
        env: Any,
        entrypoint: Any,
        method: str = "train",
        /,
        *,
        kwargs: dict[str, Any] | None = None,
        device: str | None = None,
        accelerator: str = "auto",
        interpreter: Any = None,
        **extra: Any,
    ) -> dict[str, str]:
        del entrypoint, interpreter, extra
        call_kwargs = dict(kwargs or {})
        argv = list(call_kwargs.get("argv", []))
        calls.append({
            "env": env.name,
            "method": method,
            "args": argv,
            "openvino_enablement_dir": call_kwargs.get("openvino_enablement_dir"),
            "device": device,
            "accelerator": accelerator,
        })
        out_dir = Path(next(a for a in argv if a.startswith("--output_dir=")).split("=", 1)[1])
        _write_ov_bundle(out_dir)
        return {"output_dir": str(out_dir), "checkpoint": str(out_dir)}

    monkeypatch.setattr(engine_module, "run_job", fake_run_job)
    return calls


def test_enablements_and_policy_name_validation(caplog: pytest.LogCaptureFixture) -> None:
    assert {e.name for e in LeRobotEngine.enablements} == {"openvino", "executorch-openvino"}
    assert LeRobotEngine.environment("openvino").name == "export"
    assert LeRobotEngine.environment("executorch-openvino").name == "export"
    policies = LeRobotEngine.policies()
    assert {"act", "diffusion", "pi05", "smolvla", "groot", "xvla"} <= set(policies)
    for policy in ("act", "diffusion", "pi05", "smolvla", "groot", "xvla"):
        caps = LeRobotEngine.capabilities(policy)
        assert set(caps.export_formats) == {"native", "openvino", "executorch_openvino"}
        assert set(caps.enablements) == {"openvino", "executorch-openvino"}

    assert require_supported_policy("xvla") == "xvla"
    with caplog.at_level("WARNING"):
        assert require_supported_policy("groot") == "groot"
    assert "unpinned remote code" in caplog.text
    for bad, match in [("", "Cannot determine"), ("../escape", "must match")]:
        with pytest.raises(ValueError, match=match):
            require_supported_policy(bad)


def test_export_routing_options_kwargs_and_errors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _stub_export_job(monkeypatch)
    ckpt = _make_ckpt(tmp_path / "act", "act")

    # Typed LeRobotExportOptions + ActionChunkTrimmer + typed openvino_enablement_dir kwarg (no env-var smuggling)
    pkg = LeRobotEngine.export(
        ckpt,
        tmp_path / "out_ov",
        backend="openvino",
        options=LeRobotExportOptions(
            task="pick", quantize="int8", tolerance=0.2, n_action_steps=2, seed=42, device="GPU"
        ),
    )
    assert calls[-1]["env"] == "export"
    assert calls[-1]["method"] == "export"
    assert calls[-1]["accelerator"] == "cpu"
    assert calls[-1]["openvino_enablement_dir"] is not None
    assert {
        "--backend.type=openvino",
        "--backend.ov_device=GPU",
        "--task=pick",
        "--quantize=int8",
        "--tolerance=0.2",
        "--seed=42",
    } <= set(calls[-1]["args"])
    manifest = json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["lerobot_bundle"]["export_backend"] == "openvino"
    assert manifest["model"]["postprocessors"][0]["init_args"] == {"n_action_steps": 2}
    assert not (pkg / "package.json").exists()

    # Framework-neutral Engine.create("lerobot") kwargs + non-legacy policy + ExecuTorch environment record
    xvla_pkg = Engine.create("lerobot").export(
        _make_ckpt(tmp_path / "xvla", "xvla"), tmp_path / "out_et", backend="executorch_openvino", task="stack"
    )
    assert calls[-1]["openvino_enablement_dir"] is not None
    meta = _read_package_metadata(xvla_pkg / "xvla.lerobot-bundle")
    assert meta["policy"] == "xvla" and meta["export_backend"] == "executorch_openvino"
    assert meta["environment"] == isolate.environment_record(EXPORT_ENV, "cpu")

    # Error edge cases
    with pytest.raises(ValueError, match="supports export backends"):
        LeRobotEngine.export(ckpt, tmp_path / "bad_backend", backend="tensorrt")
    with pytest.raises(ValueError, match="not both"):
        LeRobotEngine.export(
            ckpt, tmp_path / "conflict", backend="openvino", options=LeRobotExportOptions(task="a"), task="b"
        )
    with pytest.raises(ValueError, match="only supported for"):
        LeRobotEngine.export(ckpt, tmp_path / "native_opts", backend="native", task="a")
    with pytest.raises(FileExistsError, match="already exists"):
        LeRobotEngine.export(ckpt, pkg, backend="openvino")
    with pytest.raises(ValueError, match="positive integer"):
        package_lerobot_bundle(
            pkg / "act.lerobot-bundle",
            tmp_path / "bad_steps",
            policy_name="act",
            export_backend="openvino",
            n_action_steps=0,
        )


def test_tier3_openvino_adapter_history_carry_noise_reload_ov_config_and_parity_gate(tmp_path: Path) -> None:
    adapter = LeRobotBundleAdapter(device="CPU", ov_config={"INFERENCE_PRECISION_HINT": "f32"})
    with pytest.raises(RuntimeError, match="not loaded"):
        adapter.predict({"state": np.zeros(3, dtype=np.float32)})
    bundle = _write_ov_bundle(tmp_path / "raw_basic", with_noise=True)
    pkg = package_lerobot_bundle(bundle, tmp_path / "pkg_basic", policy_name="act", export_backend="openvino")
    adapter.load(pkg / "act.lerobot-bundle")
    out = adapter.predict({"state": np.array([3.0, -1.0, 0.5], dtype=np.float32)})
    np.testing.assert_allclose(out["action"], np.array([[[6.0, -2.0, 1.0]]], dtype=np.float32), atol=1e-5)

    # Reloading closes the previous executor cleanly rather than leaking it.
    closed: list[bool] = []
    first_executor = adapter._executor
    assert first_executor is not None
    orig_close = first_executor.close
    first_executor.close = lambda: (closed.append(True), orig_close())  # type: ignore[method-assign]
    adapter.load(pkg / "act.lerobot-bundle")
    assert closed == [True]
    adapter.reset()
    adapter.close()

    hist_dir = _write_ov_bundle(tmp_path / "raw_hist", with_history=True)
    hist_ex = OpenVINOBundleExecutor(hist_dir, BundleManifest.load(hist_dir), device="CPU")
    np.testing.assert_allclose(
        hist_ex.get_action({"observation.state": np.array([1.0, 2.0, 3.0], dtype=np.float32)}),
        [2.0, 4.0, 6.0],
        atol=1e-5,
    )
    hist_ex.reset()
    np.testing.assert_allclose(
        hist_ex.get_action({"observation.state": np.array([10.0, 0.0, -5.0], dtype=np.float32)}),
        [20.0, 0.0, -10.0],
        atol=1e-5,
    )

    carry_dir = _write_ov_bundle(tmp_path / "raw_carry", with_carry=True)
    carry_ex = OpenVINOBundleExecutor(carry_dir, BundleManifest.load(carry_dir), device="CPU")
    frame = {"observation.state": np.array([1.0, 2.0, 3.0], dtype=np.float32)}
    np.testing.assert_allclose(carry_ex.predict_chunk(frame), [[2.0, 4.0, 6.0]], atol=1e-5)
    np.testing.assert_allclose(carry_ex.predict_chunk(frame), [[4.0, 8.0, 12.0]], atol=1e-5)
    carry_ex.reset()
    np.testing.assert_allclose(carry_ex.predict_chunk(frame), [[2.0, 4.0, 6.0]], atol=1e-5)

    bad_dir = _write_ov_bundle(tmp_path / "raw_parity_fail")
    save_safetensors(
        {
            "observation.state": np.array([1.0, 2.0, 3.0], dtype=np.float32),
            "action": np.array([[99.0, 99.0, 99.0]], dtype=np.float32),
        },
        str(bad_dir / "test.safetensors"),
    )
    with pytest.raises(RuntimeError, match="failed parity check"):
        OpenVINOBundleExecutor(bad_dir, BundleManifest.load(bad_dir), device="CPU")


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ({"format_version": 99}, "format_version"),
        ({"runtime_imports": ["os"]}, "disallowed runtime_imports"),
        ({"programs": {"model": {"file": "../escape.xml", "data": "model.bin"}}}, "escapes"),
        ({"tolerance": -1.0}, "Invalid bundle tolerance"),
        ({"action_scale": [0.0, 1.0, 1.0]}, "Invalid bundle action_scale"),
    ],
)
def test_bundle_manifest_security_and_validation(tmp_path: Path, mutation: dict[str, Any], match: str) -> None:
    bundle = _write_ov_bundle(tmp_path / "bundle")
    manifest = json.loads((bundle / "export.json").read_text(encoding="utf-8"))
    manifest.update(mutation)
    (bundle / "export.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        BundleManifest.load(bundle)


def test_bundle_packaging_rejects_symlinks(tmp_path: Path) -> None:
    bundle = _write_ov_bundle(tmp_path / "symlink_bundle")
    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    (bundle / "link.txt").symlink_to(outside)
    with pytest.raises(ValueError, match="symbolic link"):
        package_lerobot_bundle(bundle, tmp_path / "out_sym", policy_name="act", export_backend="openvino")


def test_action_decoder_decodes_and_guards_edge_cases(tmp_path: Path) -> None:
    (tmp_path / "fast.json").write_text(
        json.dumps({"model": {"type": "BPE", "vocab": {"A": 0}}, "decoder": {"type": "ByteLevel"}}),
        encoding="utf-8",
    )
    base = dict(
        tokenizer="fast.json",
        clean_up_spaces=False,
        id_offset=10,
        end=99,
        start=(1,),
        min_token=-65,
        scale=1.0,
        horizon=2,
        action_dim=2,
    )
    with pytest.raises(ValueError, match="prefix must be non-empty"):
        _ActionDecoder(tmp_path, ActionTokensSpec(prefix=(), **base))

    decoder = _ActionDecoder(tmp_path, ActionTokensSpec(prefix=(1,), **base))
    decoded = decoder.decode(np.array([1, 10, 10, 10, 10, 99], dtype=np.int64))
    assert decoded.shape == (2, 2) and np.isfinite(decoded).all()
    with pytest.raises(RuntimeError, match="required action prefix"):
        decoder.decode(np.array([2, 10, 99], dtype=np.int64))


def test_observation_coercion_transposes_and_validates() -> None:
    frame, task = _to_bundle_frame(
        {
            "images": {
                "top": np.ones((1, 3, 4, 5), dtype=np.float32) * 0.5,
                "wrist": np.zeros((4, 5, 3), dtype=np.uint8),
            },
            "state": np.array([[1.0, 2.0]], dtype=np.float64),
            "task": ["pick"],
        },
        frame_shapes={
            "observation.images.top": (4, 5, 3),
            "observation.images.wrist": (3, 4, 5),
            "observation.state": (2,),
        },
        frame_dtypes={
            "observation.images.top": np.dtype(np.uint8),
            "observation.images.wrist": np.dtype(np.uint8),
            "observation.state": np.dtype(np.float32),
        },
    )
    assert frame["observation.images.top"].shape == (4, 5, 3) and int(frame["observation.images.top"][0, 0, 0]) == 128
    assert frame["observation.images.wrist"].shape == (3, 4, 5)
    assert frame["observation.state"].dtype == np.float32 and task == "pick"

    with pytest.raises(KeyError, match="not found"):
        _to_bundle_frame(
            {}, frame_shapes={"observation.state": (2,)}, frame_dtypes={"observation.state": np.dtype(np.float32)}
        )
    with pytest.raises(ValueError, match="expects shape"):
        _to_bundle_frame(
            {"state": np.zeros(5)},
            frame_shapes={"observation.state": (2,)},
            frame_dtypes={"observation.state": np.dtype(np.float32)},
        )


def test_export_validates_processors_and_pins_hub_snapshots(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import huggingface_hub

    monkeypatch.setattr(engine_module, "run_job", lambda *_a, **_kw: pytest.fail("Worker must not run."))
    bad_ckpt = _make_ckpt(tmp_path / "bad", "act", preprocessor={"steps": [{"class": "os.system"}]})
    with pytest.raises(ValueError, match="disallowed processor class"):
        LeRobotEngine.export(bad_ckpt, tmp_path / "out_bad", backend="openvino")

    hub_root = tmp_path / "hf_hub"
    blobs = hub_root / "blobs"
    snapshot = hub_root / "models--org--demo" / "snapshots" / "abc123"
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    (blobs / "cfg").write_text(json.dumps({"type": "xvla"}), encoding="utf-8")
    (blobs / "pre").write_text(
        json.dumps({"steps": [{"class": "lerobot.processor.normalize_processor.NormalizerProcessorStep"}]}),
        encoding="utf-8",
    )
    (snapshot / "config.json").symlink_to(blobs / "cfg")
    (snapshot / "policy_preprocessor.json").symlink_to(blobs / "pre")
    seen_revisions: list[str | None] = []

    def fake_snapshot(*, repo_id: str, revision: str | None = None) -> str:
        del repo_id
        seen_revisions.append(revision)
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot)

    calls = _stub_export_job(monkeypatch)
    pkg = LeRobotEngine.export("org/demo", tmp_path / "out_hub", backend="openvino", revision="abc123")
    assert (pkg / "manifest.json").is_file() and f"--policy.path={snapshot.resolve()}" in calls[-1]["args"]
    assert seen_revisions == ["abc123"]

    outside = tmp_path / "outside.json"
    outside.write_text('{"steps": []}', encoding="utf-8")
    (snapshot / "policy_postprocessor.json").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes cache root"):
        LeRobotEngine.export("org/demo", tmp_path / "out_hub_bad", backend="openvino")


def test_tier3_runtime_imports_stay_free_of_torch_lerobot_and_isolate() -> None:
    tier3_import_check = (
        "import sys; import physicalai_lerobot_policy_plugin.runtime, "
        "physicalai_lerobot_policy_plugin.runtime.bundle, "
        "physicalai_lerobot_policy_plugin.runtime.openvino, "
        "physicalai_lerobot_policy_plugin.validation; "
        "assert not ({'torch', 'lerobot', 'executorch', 'physicalai.isolate'} & set(sys.modules))"
    )
    res = subprocess.run([sys.executable, "-c", tier3_import_check], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_export_environment_provenance_checked_through_isolate() -> None:
    """Tier 2 provenance verifies environment records through ``isolate.require_environment``."""
    record = isolate.environment_record(EXPORT_ENV, "cpu")
    assert _resolve_export_environment({"environment": record}) == EXPORT_ENV.for_accelerator("cpu")
    assert _resolve_export_environment({}) is EXPORT_ENV

    with pytest.raises(ValueError, match="does not match any declared environment profile"):
        _resolve_export_environment({"environment": {"name": "export", "key": "0" * 64}})


def test_isolated_bundle_executor_uses_isolate_worker_over_pai1(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Tier 2 inference runs ``BundlePolicy`` through ``EXPORT_ENV.worker()`` over PAI1."""
    fake_worker = tmp_path / "fake_worker.py"
    fake_worker.write_text(
        "\n".join([
            "import numpy as np",
            "class BundlePolicy:",
            "    def load(self, bundle_dir, task=''):",
            "        self.task = task",
            "        return {",
            "            'frame_shapes': {'observation.state': [2]},",
            "            'frame_dtypes': {'observation.state': 'float32'},",
            "            'action_dim': 2,",
            "            'chunk_length': 1,",
            "            'has_history': False,",
            "            'torch_loaded': False,",
            "        }",
            "    def predict_chunk(self, frame, task=None):",
            "        return np.ascontiguousarray((frame['observation.state'] * 3.0)[None, :], dtype=np.float32)",
            "    def reset(self):",
            "        return None",
        ]),
        encoding="utf-8",
    )
    monkeypatch.setattr(envs_module, "BUNDLE_WORKER", fake_worker)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    wrapper = bin_dir / "custom-bundle-python"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    wrapper.chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join([str(bin_dir), os.environ.get("PATH", "")]))

    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    executor = IsolatedBundleExecutor(bundle_dir, interpreter="custom-bundle-python")
    try:
        assert executor.torch_loaded is False
        chunk = executor.predict_chunk({"observation.state": np.array([1.0, -2.0], dtype=np.float32)})
        np.testing.assert_allclose(chunk, np.array([[3.0, -6.0]], dtype=np.float32))
        executor.reset()
    finally:
        executor.close()

    with pytest.raises(FileNotFoundError):
        IsolatedBundleExecutor(bundle_dir, interpreter="missing-bundle-python")


def test_packaging_rejects_non_integer_n_action_steps_and_overflow_action_scale(tmp_path: Path) -> None:
    bundle_dir = _write_ov_bundle(tmp_path / "bundle_bad_steps", with_history=False)
    with pytest.raises(ValueError, match="positive integer"):
        package_lerobot_bundle(
            bundle_dir,
            tmp_path / "out_float",
            policy_name="act",
            export_backend="openvino",
            n_action_steps=1.5,  # type: ignore[arg-type]
        )

    export_json_path = bundle_dir / "export.json"
    data = json.loads(export_json_path.read_text(encoding="utf-8"))
    data["action_scale"] = [1e40, 1.0]
    export_json_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid bundle action_scale"):
        BundleManifest.load(bundle_dir)


def test_history_bundle_applies_n_action_steps_inside_executors(tmp_path: Path) -> None:
    from collections import deque

    from physicalai_lerobot_policy_plugin.worker.bundle import BundlePolicy

    # 1. Tier 3 OpenVINOBundleExecutor trims chunk of length 2 to n_action_steps=1 and updates history every tick.
    bundle_dir = _write_ov_bundle(tmp_path / "hist_bundle", with_history=True)
    pkg = package_lerobot_bundle(
        bundle_dir,
        tmp_path / "hist_pkg",
        policy_name="diffusion",
        export_backend="openvino",
        n_action_steps=1,
    )
    adapter = LeRobotBundleAdapter(device="CPU", verify=True)
    adapter.load(pkg / "diffusion.lerobot-bundle")
    try:
        ex = adapter._executor
        assert isinstance(ex, OpenVINOBundleExecutor)
        assert ex._n_action_steps == 1
        out1 = adapter.predict({"observation.state": np.array([1.0, 2.0, 3.0], dtype=np.float32)})
        assert ex._chunks == 1
        assert len(ex._actions) == 0  # trimmed from 2 -> 1, then popped 1
        out2 = adapter.predict({"observation.state": np.array([4.0, 5.0, 6.0], dtype=np.float32)})
        assert ex._chunks == 2  # replanned on second tick instead of replaying stale second action
        assert out1["action"].shape == (1, 1, 3)
        assert out2["action"].shape == (1, 1, 3)
    finally:
        adapter.close()

    # 2. Tier 2 BundlePolicy trims BundleEngine._actions to n_action_steps while keeping per-tick get_action().
    policy = BundlePolicy()
    plans = 0

    class _FakeBundleEngine:
        task = ""

        def __init__(self) -> None:
            self._actions: deque[np.ndarray] = deque()
            self.observed: list[np.ndarray] = []

        def get_action(self, frame: dict[str, np.ndarray]) -> np.ndarray:
            nonlocal plans
            self.observed.append(frame["observation.state"])
            if not self._actions:
                plans += 1
                self._actions.extend([np.array([float(plans), 0.0], dtype=np.float32) for _ in range(4)])
            return self._actions.popleft()

    fake_engine = _FakeBundleEngine()
    policy._engine = fake_engine
    policy._n_action_steps = 2
    s = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    a1 = policy.get_action({"observation.state": s})
    a2 = policy.get_action({"observation.state": s})
    a3 = policy.get_action({"observation.state": s})
    assert plans == 2  # planned on tick 1 (steps 1-2), replanned on tick 3
    assert len(fake_engine.observed) == 3
    np.testing.assert_allclose(a1, [1.0, 0.0])
    np.testing.assert_allclose(a2, [1.0, 0.0])
    np.testing.assert_allclose(a3, [2.0, 0.0])


def test_first_runs_parity_requires_exercising_steady_state_graph(tmp_path: Path) -> None:
    bundle_dir = _write_ov_bundle(tmp_path / "short_first_runs", with_history=True)
    export_json_path = bundle_dir / "export.json"
    data = json.loads(export_json_path.read_text(encoding="utf-8"))
    # Two startup graphs + steady-state graph => requires at least 3 chunks (6 frames for chunk_len=2),
    # while the test case only holds 2 ticks (1 chunk).
    data["first_runs"] = [data["runs"], data["runs"]]
    export_json_path.write_text(json.dumps(data), encoding="utf-8")
    manifest = BundleManifest.load(bundle_dir)
    with pytest.raises(RuntimeError, match="required startup \\+ steady-state"):
        OpenVINOBundleExecutor(bundle_dir, manifest, device="CPU", verify=True)


def test_task_encoder_ignores_poisoned_pythonpath_in_bundle_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from physicalai_lerobot_policy_plugin.runtime.bundle import TaskTokensSpec
    from physicalai_lerobot_policy_plugin.runtime.openvino import _TaskEncoder

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    # Poisoned decoy tokenizers.py inside bundle + PYTHONPATH pointing at it.
    (bundle / "tokenizers.py").write_text("raise RuntimeError('POISONED_TOKENIZERS_IMPORTED')\n", encoding="utf-8")
    (bundle / "tokenizer.json").write_text("{}", encoding="utf-8")
    (bundle / "known_tasks.json").write_text('{"known": [1, 2]}', encoding="utf-8")
    # Write a minimal valid safetensors F32 table header.
    from safetensors.numpy import save as save_safetensors

    (bundle / "embeddings.safetensors").write_bytes(save_safetensors({"e": np.zeros((4, 2), dtype=np.float32)}))
    spec = TaskTokensSpec(
        prompt_ops=(),
        tokenizer="tokenizer.json",
        embeddings="embeddings.safetensors",
        known_tasks="known_tasks.json",
        max_tokens=4,
    )
    enc = _TaskEncoder(bundle, spec)
    monkeypatch.setenv("PYTHONPATH", str(bundle))
    monkeypatch.chdir(bundle)
    # Decoding an invalid tokenizer.json will fail inside the real `tokenizers` package, NOT our decoy!
    with pytest.raises(RuntimeError) as exc_info:
        enc.ids("unseen task")
    assert "POISONED_TOKENIZERS_IMPORTED" not in str(exc_info.value)


def _write_visual_ov_bundle(
    bundle_dir: Path,
    *,
    visual_keys: tuple[str, ...] = ("observation.image",),
    chunk_len: int = 4,
    state_dim: int = 2,
    action_dim: int = 2,
    with_history: bool = False,
    task: str | None = None,
    with_task_tokens: bool = False,
) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    tick = [2] if with_history else []
    c64 = lambda v: opset.constant(np.array(v, np.int64))  # noqa: E731
    state = opset.parameter([*tick, state_dim], np.float32, name="observation.state")
    acc = opset.slice(state, c64([0]), c64([action_dim]), c64([1]), c64([-1])) if state_dim > action_dim else state
    params: dict[str, Any] = {"observation.state": state}
    inputs, test_tensors = [], {}
    for key in visual_keys:
        img = opset.parameter([*tick, 8, 8, 3], np.uint8, name=key)
        params[key] = img
        inputs.append(key)
        axes = c64(list(range(len(tick) + 3)))
        zero = opset.multiply(
            opset.reduce_sum(opset.convert(img, np.float32), axes, keep_dims=False),
            opset.constant(np.array(0.0, np.float32)),
        )
        acc = opset.add(acc, zero)
        test_tensors[key] = np.zeros((*tick, 8, 8, 3), dtype=np.uint8)
    inputs.append("observation.state")

    if with_history:
        last = opset.slice(acc, c64([1, 0]), c64([2, action_dim]), c64([1, 1]), c64([0, 1]))
        action_out = opset.broadcast(last, c64([chunk_len, action_dim]))
        state_val = np.tile(np.arange(1, state_dim + 1, dtype=np.float32), (2, 1))
        expected = np.tile(state_val[-1, :action_dim], (chunk_len, 1))
    else:
        action_out = opset.broadcast(opset.reshape(acc, c64([1, action_dim]), False), c64([chunk_len, action_dim]))
        state_val = np.arange(1, state_dim + 1, dtype=np.float32)
        expected = np.tile(state_val[:action_dim], (chunk_len, 1))

    test_tensors["observation.state"], test_tensors["action"] = state_val, expected.astype(np.float32)
    ov.save_model(
        ov.Model([action_out], [params[k] for k in inputs], "v"), str(bundle_dir / "model.xml"), compress_to_fp16=False
    )
    save_safetensors(test_tensors, str(bundle_dir / "test.safetensors"))

    manifest: dict[str, Any] = {
        "format_version": 1,
        "backend": "openvino",
        "runtime": "openvino",
        "runtime_imports": ["openvino", "physicalai_lerobot_policy_plugin.enablements.openvino.runtime"],
        "programs": {"model": {"file": "model.xml", "data": "model.bin"}},
        "runs": [{"name": "model", "program": "model", "inputs": inputs, "outputs": ["action"]}],
        "action_scale": [1.0] * action_dim,
        "tolerance": 1e-4,
        "test_case": "test.safetensors",
    }
    if with_history:
        manifest["history"] = dict.fromkeys((*visual_keys, "observation.state"), 2)
    if task is not None:
        manifest["task"] = task
    if with_task_tokens:
        (bundle_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
        (bundle_dir / "known_tasks.json").write_text('{"pick": [1]}', encoding="utf-8")
        save_safetensors({"e": np.zeros((4, 2), dtype=np.float32)}, str(bundle_dir / "embeddings.safetensors"))
        manifest["task_tokens"] = {
            "prompt_ops": [],
            "tokenizer": "tokenizer.json",
            "embeddings": "embeddings.safetensors",
            "known_tasks": "known_tasks.json",
            "max_tokens": 4,
        }
    (bundle_dir / "export.json").write_text(json.dumps(manifest), encoding="utf-8")
    return bundle_dir


def test_bundle_manifest_features_camera_order_ticks_and_chunk_size(tmp_path: Path) -> None:
    from physicalai.inference.model import InferenceModel

    pusht_pkg = package_lerobot_bundle(
        _write_visual_ov_bundle(tmp_path / "pusht", chunk_len=6),
        tmp_path / "pkg_pusht",
        policy_name="act",
        export_backend="openvino",
        n_action_steps=4,
    )
    manifest = json.loads((pusht_pkg / "manifest.json").read_text(encoding="utf-8"))
    assert [f["init_args"] for f in manifest["model"]["input_features"]] == [
        {"ftype": "VISUAL", "shape": [8, 8, 3], "name": "images", "dtype": "uint8"},
        {"ftype": "STATE", "shape": [2], "name": "state", "dtype": "float32"},
    ]
    assert manifest["model"]["output_features"][0]["init_args"]["shape"] == [4, 2]
    model = InferenceModel(pusht_pkg, device="cpu")
    assert model.chunk_size == 4
    assert model.predict_action_chunk({
        "images": np.zeros((1, 8, 8, 3), np.uint8),
        "state": np.array([[1.0, 2.0]], np.float32),
    }).shape == (4, 2)

    vla_pkg = package_lerobot_bundle(
        _write_visual_ov_bundle(
            tmp_path / "vla",
            visual_keys=("observation.images.zebra", "observation.images.alpha"),
            chunk_len=5,
            state_dim=4,
            action_dim=4,
            task="pick",
            with_task_tokens=True,
        ),
        tmp_path / "pkg_vla",
        policy_name="smolvla",
        export_backend="openvino",
    )
    vla_manifest = json.loads((vla_pkg / "manifest.json").read_text(encoding="utf-8"))
    assert [f["init_args"]["name"] for f in vla_manifest["model"]["input_features"]] == [
        "images.zebra",
        "images.alpha",
        "state",
        "task",
    ]
    vla_model = InferenceModel(vla_pkg, device="cpu", task="pick")
    ordered = vla_model._order_cameras({
        "images.alpha": np.zeros((1, 8, 8, 3), np.uint8),
        "images.zebra": np.zeros((1, 8, 8, 3), np.uint8),
        "state": np.zeros((1, 4), np.float32),
    })
    assert [k for k in ordered if k.startswith("images.")] == ["images.zebra", "images.alpha"]

    hist_pkg = package_lerobot_bundle(
        _write_visual_ov_bundle(tmp_path / "hist", chunk_len=8, with_history=True),
        tmp_path / "pkg_hist",
        policy_name="diffusion",
        export_backend="openvino",
    )
    hist_model = InferenceModel(hist_pkg, device="cpu")
    assert hist_model.chunk_size == 1
    assert hist_model.predict_action_chunk({
        "images": np.zeros((1, 8, 8, 3), np.uint8),
        "state": np.array([[1.0, 2.0]], np.float32),
    }).shape == (1, 2)


def test_bundle_single_camera_routing_and_multicam_strictness(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    from physicalai.inference.model import InferenceModel

    pkg = package_lerobot_bundle(
        _write_visual_ov_bundle(tmp_path / "pusht", chunk_len=3),
        tmp_path / "pkg_pusht",
        policy_name="act",
        export_backend="openvino",
    )
    model = InferenceModel(pkg, device="cpu")
    hwc, chw, state = (
        np.zeros((1, 8, 8, 3), np.uint8),
        np.zeros((1, 3, 8, 8), np.float32),
        np.array([[1.0, 2.0]], np.float32),
    )

    with pytest.raises(ValueError, match=r"has 7 values.*trained on 2"):
        model.predict_action_chunk({"images": hwc, "state": np.zeros((1, 7), np.float32)})
    assert model.predict_action_chunk({"images": hwc, "state": state}).shape == (3, 2)
    with caplog.at_level("INFO"):
        assert model.predict_action_chunk({"images": {"top": chw}, "state": state, "task": ["Push"]}).shape == (3, 2)
        assert model.predict_action_chunk({"images": {"top": chw}, "state": state, "task": ["Push"]}).shape == (3, 2)
    assert sum("Aliasing single visual observation" in r.getMessage() for r in caplog.records) == 1
    with pytest.raises(KeyError, match="Expected visual observation"):
        model.predict_action_chunk({"images": {"top": chw, "wrist": chw}, "state": state})

    two_pkg = package_lerobot_bundle(
        _write_visual_ov_bundle(
            tmp_path / "two", visual_keys=("observation.images.image", "observation.images.image2"), chunk_len=3
        ),
        tmp_path / "pkg_two",
        policy_name="act",
        export_backend="openvino",
    )
    two_model = InferenceModel(two_pkg, device="cpu")
    assert two_model.predict_action_chunk({"images": {"image": hwc, "image2": hwc}, "state": state}).shape == (3, 2)
    with pytest.raises(KeyError, match="cannot map unambiguously"):
        two_model.predict_action_chunk({"images": hwc, "state": state})
    with pytest.raises(KeyError, match="Expected visual observation"):
        two_model.predict_action_chunk({"images": {"image": hwc, "top": hwc}, "state": state})

    # State-only bundle ignores an unused bare `images` observation when a camera is attached.
    state_pkg = package_lerobot_bundle(
        _write_ov_bundle(tmp_path / "state_only"),
        tmp_path / "pkg_state_only",
        policy_name="act",
        export_backend="openvino",
    )
    state_model = InferenceModel(state_pkg, device="cpu")
    assert state_model.predict_action_chunk({
        "images": hwc,
        "state": np.array([[1.0, 2.0, 3.0]], np.float32),
    }).shape == (
        1,
        3,
    )

    # first_runs bundle without history declares steady-state chunk length (2), not full test trace (6).
    fr_dir = _write_visual_ov_bundle(tmp_path / "first_runs_bundle", chunk_len=2)
    fr_manifest = json.loads((fr_dir / "export.json").read_text(encoding="utf-8"))
    fr_manifest["first_runs"] = [fr_manifest["runs"]]
    (fr_dir / "export.json").write_text(json.dumps(fr_manifest), encoding="utf-8")
    save_safetensors(
        {
            "observation.image": np.zeros((6, 8, 8, 3), dtype=np.uint8),
            "observation.state": np.tile(np.array([1.0, 2.0], dtype=np.float32), (6, 1)),
            "action": np.tile(np.array([1.0, 2.0], dtype=np.float32), (6, 1)),
        },
        str(fr_dir / "test.safetensors"),
    )
    fr_pkg = package_lerobot_bundle(fr_dir, tmp_path / "pkg_fr", policy_name="act", export_backend="openvino")
    assert json.loads((fr_pkg / "manifest.json").read_text("utf-8"))["model"]["output_features"][0]["init_args"][
        "shape"
    ] == [2, 2]
    assert InferenceModel(fr_pkg, device="cpu").chunk_size == 2
    fr_trim_pkg = package_lerobot_bundle(
        fr_dir, tmp_path / "pkg_fr_trim", policy_name="act", export_backend="openvino", n_action_steps=1
    )
    assert InferenceModel(fr_trim_pkg, device="cpu").chunk_size == 1

    # Non-OpenVINO first_runs bundle falls back to policy_config.json n_action_steps instead of trace length.
    et_fr_dir = tmp_path / "et_fr"
    et_fr_dir.mkdir()
    (et_fr_dir / "model.pte").write_bytes(b"stub")
    (et_fr_dir / "policy_config.json").write_text(json.dumps({"n_action_steps": 3, "chunk_size": 5}), encoding="utf-8")
    (et_fr_dir / "export.json").write_text(
        json.dumps({
            "format_version": 1,
            "backend": "executorch_openvino",
            "runtime": "executorch",
            "runtime_imports": ["executorch", "openvino"],
            "programs": {"model": {"file": "model.pte"}},
            "first_runs": [[{"name": "m", "program": "model", "inputs": ["observation.state"], "outputs": ["action"]}]],
            "runs": [{"name": "m", "program": "model", "inputs": ["observation.state"], "outputs": ["action"]}],
            "action_scale": [1.0, 1.0],
            "tolerance": 1e-4,
            "test_case": "test.safetensors",
        }),
        encoding="utf-8",
    )
    save_safetensors(
        {
            "observation.state": np.zeros((9, 2), dtype=np.float32),
            "action": np.zeros((9, 2), dtype=np.float32),
        },
        str(et_fr_dir / "test.safetensors"),
    )
    et_fr_pkg = package_lerobot_bundle(
        et_fr_dir, tmp_path / "pkg_et_fr", policy_name="act", export_backend="executorch_openvino"
    )
    assert json.loads((et_fr_pkg / "manifest.json").read_text("utf-8"))["model"]["output_features"][0]["init_args"][
        "shape"
    ] == [3, 2]

    # Non-plural visual input declared in policy_config.json maps to VISUAL and supports camera aliasing.
    left_dir = _write_visual_ov_bundle(tmp_path / "left_cam", visual_keys=("observation.image_left",), chunk_len=2)
    (left_dir / "policy_config.json").write_text(
        json.dumps({
            "type": "act",
            "input_features": {
                "observation.image_left": {"type": "VISUAL", "shape": [3, 8, 8]},
                "observation.state": {"type": "STATE", "shape": [2]},
            },
        }),
        encoding="utf-8",
    )
    left_pkg = package_lerobot_bundle(left_dir, tmp_path / "pkg_left", policy_name="act", export_backend="openvino")
    left_manifest = json.loads((left_pkg / "manifest.json").read_text("utf-8"))
    assert [f["init_args"] for f in left_manifest["model"]["input_features"]] == [
        {"ftype": "VISUAL", "shape": [8, 8, 3], "name": "observation.image_left", "dtype": "uint8"},
        {"ftype": "STATE", "shape": [2], "name": "state", "dtype": "float32"},
    ]
    left_model = InferenceModel(left_pkg, device="cpu")
    assert left_model.predict_action_chunk({"images": {"top": hwc}, "state": state}).shape == (2, 2)
    assert left_model.predict_action_chunk({"observation.image_left": hwc, "state": state}).shape == (2, 2)

    two_custom_dir = _write_visual_ov_bundle(
        tmp_path / "two_custom", visual_keys=("observation.image_left", "observation.image_right"), chunk_len=2
    )
    (two_custom_dir / "policy_config.json").write_text(
        json.dumps({
            "type": "act",
            "input_features": {
                "observation.image_left": {"type": "VISUAL", "shape": [3, 8, 8]},
                "observation.image_right": {"type": "VISUAL", "shape": [3, 8, 8]},
                "observation.state": {"type": "STATE", "shape": [2]},
            },
        }),
        encoding="utf-8",
    )
    two_custom = InferenceModel(
        package_lerobot_bundle(
            two_custom_dir, tmp_path / "pkg_two_custom", policy_name="act", export_backend="openvino"
        ),
        device="cpu",
    )
    assert two_custom.predict_action_chunk({
        "observation.image_left": hwc,
        "observation.image_right": hwc,
        "state": state,
    }).shape == (2, 2)
    with pytest.raises(KeyError, match="cannot map unambiguously"):
        two_custom.predict_action_chunk({"images": hwc, "state": state})

    # Additional safetensors dtypes (F64, I32, I16, I8, U16, U32, U64, BF16) package onto valid
    # Runtime InferenceFeatureDtype values while runtime coerces to the bundle's exact IR dtypes.
    from physicalai_lerobot_policy_plugin.engine.packaging import _SAFETENSORS_DTYPES

    for st_code, expected_rt in (("F64", "float32"), ("BF16", "float32"), ("I32", "int64"), ("U16", "int64")):
        assert _SAFETENSORS_DTYPES[st_code] == expected_rt

    dt_dir = tmp_path / "f64_i32_bundle"
    dt_dir.mkdir()
    p_state = opset.parameter([2], np.float64, name="observation.state")
    p_tok = opset.parameter([2], np.int32, name="observation.tokens")
    out = opset.add(opset.convert(p_state, np.float32), opset.convert(p_tok, np.float32))
    ov.save_model(
        ov.Model([opset.reshape(out, opset.constant(np.array([1, 2], np.int64)), False)], [p_state, p_tok], "dt"),
        str(dt_dir / "model.xml"),
        compress_to_fp16=False,
    )
    (dt_dir / "export.json").write_text(
        json.dumps({
            "format_version": 1,
            "backend": "openvino",
            "runtime": "openvino",
            "runtime_imports": ["openvino"],
            "programs": {"model": {"file": "model.xml", "data": "model.bin"}},
            "runs": [
                {
                    "name": "m",
                    "program": "model",
                    "inputs": ["observation.state", "observation.tokens"],
                    "outputs": ["action"],
                }
            ],
            "action_scale": [1.0, 1.0],
            "tolerance": 1e-4,
            "test_case": "test.safetensors",
        }),
        encoding="utf-8",
    )
    save_safetensors(
        {
            "observation.state": np.array([1.5, -2.5], dtype=np.float64),
            "observation.tokens": np.array([2, 3], dtype=np.int32),
            "action": np.array([[3.5, 0.5]], dtype=np.float32),
        },
        str(dt_dir / "test.safetensors"),
    )
    dt_pkg = package_lerobot_bundle(dt_dir, tmp_path / "pkg_dt", policy_name="act", export_backend="openvino")
    dt_manifest = json.loads((dt_pkg / "manifest.json").read_text("utf-8"))
    assert {f["init_args"]["name"]: f["init_args"]["dtype"] for f in dt_manifest["model"]["input_features"]} == {
        "state": "float32",
        "observation.tokens": "int64",
    }
    dt_out = InferenceModel(dt_pkg, device="cpu").predict_action_chunk({
        "state": np.array([[1.5, -2.5]], dtype=np.float64),
        "observation.tokens": np.array([[2, 3]], dtype=np.int32),
    })
    np.testing.assert_allclose(dt_out, np.array([[3.5, 0.5]], dtype=np.float32), atol=1e-5)


def test_task_encoder_missing_tokenizers_raises_actionable_install_hint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import importlib.util

    from physicalai_lerobot_policy_plugin.runtime.bundle import TaskTokensSpec
    from physicalai_lerobot_policy_plugin.runtime.openvino import _TaskEncoder

    bundle = tmp_path / "no_tok"
    bundle.mkdir()
    (bundle / "tokenizer.json").write_text("{}", encoding="utf-8")
    (bundle / "known_tasks.json").write_text('{"known": [1]}', encoding="utf-8")
    save_safetensors({"e": np.zeros((4, 2), dtype=np.float32)}, str(bundle / "embeddings.safetensors"))
    enc = _TaskEncoder(bundle, TaskTokensSpec((), "tokenizer.json", "embeddings.safetensors", "known_tasks.json", 4))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None if name == "tokenizers" else object())
    with pytest.raises(ValueError, match=r"physicalai-lerobot-policy-plugin\[vla\].*tokenizers>=0\.20.*--task"):
        enc.ids("unseen task")


def test_openvino_executor_retries_f32_on_non_cpu_parity_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from physicalai_lerobot_policy_plugin.runtime import openvino as ov_runtime

    bundle = _write_ov_bundle(tmp_path / "gpu_retry_bundle")
    manifest = BundleManifest.load(bundle)
    seen_configs: list[dict[str, object] | None] = []

    class _FakeCompiled:
        def __init__(
            self, _core: object, _path: Path, _device: str, ov_config: dict[str, object] | None = None
        ) -> None:
            self._cfg = None if ov_config is None else dict(ov_config)
            seen_configs.append(self._cfg)

        def __call__(self, state: np.ndarray) -> tuple[np.ndarray, ...]:
            base = (2.0 * state)[None, :].astype(np.float32)
            # Simulate GPU default FP16 rounding exceeding tight tolerance, while f32 matches.
            if self._cfg and self._cfg.get("INFERENCE_PRECISION_HINT") == "f32":
                return (base,)
            return (base + 0.5,)

    monkeypatch.setattr(ov_runtime, "_CompiledOVProgram", _FakeCompiled)

    # Non-CPU with no explicit precision hint -> retries in f32 and succeeds.
    executor = ov_runtime.OpenVINOBundleExecutor(bundle, manifest, device="GPU")
    assert executor.chunk_length == 1
    assert seen_configs == [None, {"INFERENCE_PRECISION_HINT": "f32"}]

    # Explicit precision hint -> respected without retrying.
    seen_configs.clear()
    with pytest.raises(RuntimeError, match="failed parity check"):
        ov_runtime.OpenVINOBundleExecutor(bundle, manifest, device="GPU", ov_config={"INFERENCE_PRECISION_HINT": "f16"})
    assert seen_configs == [{"INFERENCE_PRECISION_HINT": "f16"}]

    # CPU and NPU (f16/i8 only) -> do not retry with f32.
    for dev in ("CPU", "NPU"):
        seen_configs.clear()
        with pytest.raises(RuntimeError, match="failed parity check"):
            ov_runtime.OpenVINOBundleExecutor(bundle, manifest, device=dev)
        assert seen_configs == [None]
