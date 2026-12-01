# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for LeRobot export enablements, bundle packaging, and Tier 3 OpenVINO execution."""

from __future__ import annotations

import builtins
import json
import os
import subprocess
import sys
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import openvino as ov
import pytest
from openvino import opset13 as opset
from physicalai import isolate
from physicalai.engine import Engine, Run, to_isolate_environment
from safetensors.numpy import save_file as save_safetensors

from physicalai_lerobot_policy_plugin import bundle_runtime
from physicalai_lerobot_policy_plugin import engine as engine_module
from physicalai_lerobot_policy_plugin._worker import export as export_worker
from physicalai_lerobot_policy_plugin.bundle_runtime import (
    IsolatedBundleExecutor,
    LeRobotBundleAdapter,
    OpenVINOBundleExecutor,
    _ActionDecoder,
    _ActionTokensSpec,
    _BundleManifest,
    _prepare_export_isolate_env,
    _read_package_metadata,
    _to_bundle_frame,
)
from physicalai_lerobot_policy_plugin.engine import LeRobotEngine, LeRobotExportOptions
from physicalai_lerobot_policy_plugin.environments import export_isolate_environment, export_worker_env
from physicalai_lerobot_policy_plugin.package import package_lerobot_bundle
from physicalai_lerobot_policy_plugin.policy_support import require_exportable_policy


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
        # Tick 0: 2*s + 0 = [2,4,6] (carry=[2,4,6]); Tick 1: 2*s + [2,4,6] = [4,8,12].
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
        "runtime_imports": ["openvino", "physicalai_lerobot_policy_plugin._enablements.openvino.runtime"],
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


def _stub_export_worker(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_run_worker(
        env: Any, args: list[str], *, device: str, accelerator: str, interpreter: Any = None, extra_env: Any = None
    ) -> Run:
        calls.append({
            "env": env.name,
            "args": list(args),
            "device": device,
            "accelerator": accelerator,
            "extra_env": dict(extra_env or {}),
        })
        out_dir = Path(next(a for a in args if a.startswith("--output_dir=")).split("=", 1)[1])
        _write_ov_bundle(out_dir)
        return Run(framework="lerobot", output_dir=out_dir, checkpoint=out_dir)

    monkeypatch.setattr(engine_module, "run_worker", fake_run_worker)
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

    assert require_exportable_policy("xvla") == "xvla"
    with caplog.at_level("WARNING"):
        assert require_exportable_policy("groot") == "groot"
    assert "unpinned remote code" in caplog.text
    for bad, match in [("", "Cannot determine"), ("../escape", "must match")]:
        with pytest.raises(ValueError, match=match):
            require_exportable_policy(bad)


def test_export_routing_options_kwargs_and_errors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _stub_export_worker(monkeypatch)
    ckpt = _make_ckpt(tmp_path / "act", "act")

    # Typed LeRobotExportOptions + ActionChunkTrimmer + OpenVINO enablement env
    pkg = LeRobotEngine.export(
        ckpt,
        tmp_path / "out_ov",
        backend="openvino",
        options=LeRobotExportOptions(
            task="pick", quantize="int8", tolerance=0.2, n_action_steps=2, seed=42, device="GPU"
        ),
    )
    assert calls[-1]["env"] == "export"
    assert calls[-1]["accelerator"] == "cpu"
    assert "PHYSICALAI_LEROBOT_ENABLEMENT_OV_DIR" in calls[-1]["extra_env"]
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

    # Framework-neutral Engine.create("lerobot") kwargs + non-legacy policy + ExecuTorch provenance key
    xvla_pkg = Engine.create("lerobot").export(
        _make_ckpt(tmp_path / "xvla", "xvla"), tmp_path / "out_et", backend="executorch_openvino", task="stack"
    )
    meta = _read_package_metadata(xvla_pkg / "xvla.lerobot-bundle")
    assert meta["policy"] == "xvla" and meta["export_backend"] == "executorch_openvino"
    assert meta["worker_env_key"] == export_isolate_environment().key()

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


def test_tier3_openvino_adapter_history_carry_noise_and_parity_gate(tmp_path: Path) -> None:
    # Basic adapter predict + reset + uninitialized guard
    adapter = LeRobotBundleAdapter(device="CPU")
    with pytest.raises(RuntimeError, match="not loaded"):
        adapter.predict({"state": np.zeros(3, dtype=np.float32)})
    bundle = _write_ov_bundle(tmp_path / "raw_basic", with_noise=True)
    pkg = package_lerobot_bundle(bundle, tmp_path / "pkg_basic", policy_name="act", export_backend="openvino")
    adapter.load(pkg / "act.lerobot-bundle")
    out = adapter.predict({"state": np.array([3.0, -1.0, 0.5], dtype=np.float32)})
    np.testing.assert_allclose(out["action"], np.array([[[6.0, -2.0, 1.0]]], dtype=np.float32), atol=1e-5)
    adapter.reset()
    adapter.close()

    # History buffer + reset
    hist_dir = _write_ov_bundle(tmp_path / "raw_hist", with_history=True)
    hist_ex = OpenVINOBundleExecutor(hist_dir, _BundleManifest.load(hist_dir), device="CPU")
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

    # Carry accumulation across chunks + reset
    carry_dir = _write_ov_bundle(tmp_path / "raw_carry", with_carry=True)
    carry_ex = OpenVINOBundleExecutor(carry_dir, _BundleManifest.load(carry_dir), device="CPU")
    frame = {"observation.state": np.array([1.0, 2.0, 3.0], dtype=np.float32)}
    np.testing.assert_allclose(carry_ex.predict_chunk(frame), [[2.0, 4.0, 6.0]], atol=1e-5)
    np.testing.assert_allclose(carry_ex.predict_chunk(frame), [[4.0, 8.0, 12.0]], atol=1e-5)
    carry_ex.reset()
    np.testing.assert_allclose(carry_ex.predict_chunk(frame), [[2.0, 4.0, 6.0]], atol=1e-5)

    # Load-time parity failure raises RuntimeError
    bad_dir = _write_ov_bundle(tmp_path / "raw_parity_fail")
    save_safetensors(
        {
            "observation.state": np.array([1.0, 2.0, 3.0], dtype=np.float32),
            "action": np.array([[99.0, 99.0, 99.0]], dtype=np.float32),
        },
        str(bad_dir / "test.safetensors"),
    )
    with pytest.raises(RuntimeError, match="failed parity check"):
        OpenVINOBundleExecutor(bad_dir, _BundleManifest.load(bad_dir), device="CPU")


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ({"format_version": 99}, "format_version"),
        ({"runtime_imports": ["os"]}, "disallowed runtime_imports"),
        ({"programs": {"model": {"file": "../escape.xml", "data": "model.bin"}}}, "outside the bundle folder"),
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
        _BundleManifest.load(bundle)


def test_bundle_packaging_rejects_symlinks(tmp_path: Path) -> None:
    bundle = _write_ov_bundle(tmp_path / "symlink_bundle")
    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    (bundle / "link.txt").symlink_to(outside)
    with pytest.raises(ValueError, match="symbolic links"):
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
        _ActionDecoder(tmp_path, _ActionTokensSpec(prefix=(), **base))

    decoder = _ActionDecoder(tmp_path, _ActionTokensSpec(prefix=(1,), **base))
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

    monkeypatch.setattr(engine_module, "run_worker", lambda *_a, **_kw: pytest.fail("Worker must not run."))
    bad_ckpt = _make_ckpt(tmp_path / "bad", "act", preprocessor={"steps": [{"class": "os.system"}]})
    with pytest.raises(ValueError, match="disallowed processor class"):
        LeRobotEngine.export(bad_ckpt, tmp_path / "out_bad", backend="openvino")

    # Hub snapshot with valid HF blob symlinks succeeds; escaping symlink is rejected.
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

    calls = _stub_export_worker(monkeypatch)
    pkg = LeRobotEngine.export("org/demo", tmp_path / "out_hub", backend="openvino", revision="abc123")
    assert (pkg / "manifest.json").is_file() and f"--policy.path={snapshot.resolve()}" in calls[-1]["args"]
    assert seen_revisions == ["abc123"]

    outside = tmp_path / "outside.json"
    outside.write_text('{"steps": []}', encoding="utf-8")
    (snapshot / "policy_postprocessor.json").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes cache root"):
        LeRobotEngine.export("org/demo", tmp_path / "out_hub_bad", backend="openvino")


def test_worker_staging_device_forwarding_and_isolation_boundaries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with resources.as_file(resources.files("physicalai_lerobot_policy_plugin") / "_enablements" / "openvino") as ov_dir:
        monkeypatch.setenv("PHYSICALAI_LEROBOT_ENABLEMENT_OV_DIR", str(ov_dir))
        staged = export_worker._stage_openvino_enablement(tmp_path / "stage")
    assert staged is not None
    assert (Path(staged) / "physicalai_lerobot_policy_plugin" / "_enablements" / "openvino" / "runtime.py").is_file()
    assert export_worker._requested_ov_device(["--backend.ov_device=GPU"]) == "GPU"
    assert export_worker._requested_ov_device(["--backend.ov_device", "NPU"]) == "NPU"

    # Layer 1 modules stay free of torch / lerobot / executorch.
    layer1 = (
        "import sys; import physicalai_lerobot_policy_plugin.bundle_runtime, "
        "physicalai_lerobot_policy_plugin.environments, physicalai_lerobot_policy_plugin.policy_support, "
        "physicalai_lerobot_policy_plugin.inference; "
        "assert not ({'torch', 'lerobot', 'executorch'} & set(sys.modules))"
    )
    res = subprocess.run([sys.executable, "-c", layer1], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr

    # Layer 3 workers import cleanly under python -P without physicalai or torch.
    for worker_name in ("export.py", "infer.py"):
        with resources.as_file(resources.files("physicalai_lerobot_policy_plugin") / "_worker" / worker_name) as path:
            code = (
                "import importlib.util, sys; "
                f"s = importlib.util.spec_from_file_location('w', {str(path)!r}); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                "assert not any(k == 'physicalai' or k.startswith('physicalai.') for k in sys.modules); assert 'torch' not in sys.modules"
            )
            wres = subprocess.run([sys.executable, "-P", "-c", code], capture_output=True, text=True, check=False)
            assert wres.returncode == 0, wres.stderr


def test_export_isolate_environment_matches_engine_and_checks_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Studio and Runtime-only installs share one isolate cache entry and enforce provenance."""
    isolate_env = export_isolate_environment()
    assert isolate_env == to_isolate_environment(export_worker_env(), "cpu")

    # Mismatched bundle provenance key is rejected before preparing or importing physicalai.engine.
    with pytest.raises(RuntimeError, match="does not match this plugin's export environment"):
        _prepare_export_isolate_env("0" * 64)

    # Runtime-only fallback (no physicalai.engine) uses isolate.prepare with uv resolution.
    real_import = builtins.__import__

    def block_engine_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "physicalai.engine" or name.startswith("physicalai.engine."):
            msg = "physicalai-train not installed"
            raise ImportError(msg)
        return real_import(name, *args, **kwargs)

    prepared_calls: list[tuple[isolate.Environment, isolate.UvProvider]] = []
    fake_prepared = isolate.PreparedEnvironment(
        path=tmp_path / "env",
        key=isolate_env.key(),
        profile=isolate_env.profile,
    )

    def fake_isolate_prepare(env: isolate.Environment, *, provider: isolate.UvProvider) -> isolate.PreparedEnvironment:
        prepared_calls.append((env, provider))
        return fake_prepared

    monkeypatch.setattr(builtins, "__import__", block_engine_import)
    monkeypatch.setattr(isolate, "prepare", fake_isolate_prepare)
    monkeypatch.setattr(bundle_runtime, "_installed_uv", lambda: "/venv/bin/uv")

    assert _prepare_export_isolate_env(isolate_env.key()) is fake_prepared
    assert prepared_calls == [(isolate_env, isolate.UvProvider(uv="/venv/bin/uv"))]


def test_isolated_bundle_executor_launches_external_interpreter_through_isolate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """User-managed interpreters launch through isolate.ExternalInterpreter and bare PATH lookup."""
    worker = tmp_path / "fake_infer.py"
    worker.write_text(
        "\n".join(
            [
                "import json, sys",
                "import numpy as np",
                "out = sys.stdout.buffer",
                "def send(header, payload=b''):",
                "    out.write(json.dumps(header).encode() + b'\\n')",
                "    if payload:",
                "        out.write(payload)",
                "    out.flush()",
                "send({'type': 'ready', 'frame_shapes': {'observation.state': [2]}, 'frame_dtypes': {'observation.state': 'float32'}, 'action_dim': 2, 'chunk_length': 1, 'has_history': False, 'torch_loaded': False})",
                "for raw in sys.stdin.buffer:",
                "    req = json.loads(raw.decode())",
                "    cmd = req['cmd']",
                "    if cmd == 'close':",
                "        send({'ok': True})",
                "        break",
                "    if cmd == 'reset':",
                "        send({'ok': True})",
                "    elif cmd == 'predict_chunk':",
                "        spec = req['arrays'][0]",
                "        arr = np.frombuffer(sys.stdin.buffer.read(spec['nbytes']), dtype=spec['dtype']).reshape(spec['shape'])",
                "        res = np.ascontiguousarray((arr * 3.0)[None, :], dtype=np.float32)",
                "        payload = res.tobytes()",
                "        send({'ok': True, 'shape': list(res.shape), 'dtype': str(res.dtype), 'nbytes': len(payload)}, payload)",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(bundle_runtime, "infer_worker_resource", lambda: worker)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    wrapper = bin_dir / "custom-bundle-python"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    wrapper.chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join([str(bin_dir), os.environ.get("PATH", "")]))

    started_targets: list[object] = []
    real_start = isolate.start

    def track_start(target: object, **kwargs: Any) -> isolate.Session:
        started_targets.append(target)
        return real_start(target, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(isolate, "start", track_start)

    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    executor = IsolatedBundleExecutor(bundle_dir, interpreter="custom-bundle-python")
    try:
        assert started_targets == [isolate.ExternalInterpreter(wrapper)]
        assert executor.torch_loaded is False
        chunk = executor.predict_chunk({"observation.state": np.array([1.0, -2.0], dtype=np.float32)})
        np.testing.assert_allclose(chunk, np.array([[3.0, -6.0]], dtype=np.float32))
        executor.reset()
    finally:
        executor.close()

    with pytest.raises(FileNotFoundError, match="'missing-bundle-python' was not found on PATH"):
        IsolatedBundleExecutor(bundle_dir, interpreter="missing-bundle-python")
