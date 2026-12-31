# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for plain-Python worker modules run inside the GR00T environments."""

from __future__ import annotations

import contextlib
import importlib
import json
import os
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
    names = ("gr00t_patches", "gr00t_infer_worker", "gr00t_export_worker", "gr00t_train_worker")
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
    monkeypatch.setattr(workers["gr00t_patches"], "use_one_cpu_thread", lambda: single_threaded.append(True))
    monkeypatch.setattr(infer, "_torch_device", lambda requested: "cpu" if requested == "auto" else requested)

    resets: list[bool] = []
    single_threaded: list[bool] = []
    skipped: list[Any] = []
    monkeypatch.setattr(workers["gr00t_patches"], "skip_repeated_work", skipped.append)
    monkeypatch.setattr(workers["gr00t_patches"], "skip_tokenizer_lookup", lambda: None)
    monkeypatch.setattr(workers["gr00t_patches"], "backbone_without_weights", contextlib.nullcontext)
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
            self.processor = SimpleNamespace(use_albumentations=False)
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

    assert not single_threaded  # PyTorch runs the model on the CPU, so it keeps every core.
    server.load(ctx, "native", model_path, "LIBERO_PANDA", device="cuda:0")
    assert single_threaded == [True]
    assert skipped[-1] is server.policy


def test_native_policy_skips_repeated_work_with_the_same_result(workers: dict[str, ModuleType]) -> None:
    torch = pytest.importorskip("torch")
    computed: list[Any] = []

    class _Projection(torch.nn.Linear):
        def forward(self, context: Any) -> Any:  # ruff: ignore[any-type]  # torch is an optional import here.
            computed.append(self)
            return super().forward(context)

    cross, own = (SimpleNamespace(to_k=_Projection(4, 4), to_v=_Projection(4, 4)) for _ in range(2))
    blocks = [
        SimpleNamespace(cross_attention_dim=4, attn1=cross),
        SimpleNamespace(cross_attention_dim=None, attn1=own),
    ]
    backbone = SimpleNamespace(model=SimpleNamespace(lm_head=torch.nn.Linear(4, 100)))
    head = SimpleNamespace(model=SimpleNamespace(transformer_blocks=blocks))
    contexts = [torch.randn(1, 3, 4)] * 2 + [torch.randn(1, 3, 4)]  # Two steps of one prediction, then the next.
    expected = [cross.to_k(context) for context in contexts]
    computed.clear()

    workers["gr00t_patches"].skip_repeated_work(
        SimpleNamespace(model=SimpleNamespace(backbone=backbone, action_head=head)),
    )
    assert torch.equal(torch.cat([cross.to_k(context) for context in contexts]), torch.cat(expected))
    assert computed == [cross.to_k] * 2
    own.to_k(contexts[0])
    own.to_k(contexts[0])
    assert computed[2:] == [own.to_k] * 2
    assert backbone.model.lm_head(contexts[0]) is contexts[0]


def test_input_preparation_uses_one_thread_unless_the_user_chose(
    workers: dict[str, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    chosen: list[int] = []
    monkeypatch.setattr(torch, "set_num_threads", chosen.append)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    workers["gr00t_patches"].use_one_cpu_thread()
    assert not chosen
    monkeypatch.delenv("OMP_NUM_THREADS")
    workers["gr00t_patches"].use_one_cpu_thread()
    assert chosen == [1]


@pytest.mark.parametrize(
    ("devices", "requested", "expected"),
    [
        ({"CPU": "Intel(R) Xeon(R)"}, "auto", "CPU"),
        ({"CPU": "Intel(R) Core(TM)", "GPU": "Intel(R) Graphics (iGPU)", "NPU": "Intel(R) AI Boost"}, "auto", "GPU"),
        ({"CPU": "", "GPU.0": "Intel(R) Graphics (iGPU)", "GPU.1": "Intel(R) Arc(TM) (dGPU)"}, "auto", "GPU.1"),
        ({"CPU": "Intel(R) Xeon(R)", "GPU.0": "NVIDIA A100 80GB PCIe (dGPU)"}, "auto", "CPU"),
        ({"CPU": "", "GPU": "Intel(R) Graphics (iGPU)"}, "cpu", "CPU"),
        ({"CPU": ""}, "gpu.1", "GPU.1"),
    ],
)
def test_openvino_auto_device_prefers_a_gpu(
    workers: dict[str, ModuleType],
    monkeypatch: pytest.MonkeyPatch,
    devices: dict[str, str],
    requested: str,
    expected: str,
) -> None:
    core = SimpleNamespace(available_devices=list(devices), get_property=lambda name, _property: devices[name])
    monkeypatch.setitem(sys.modules, "openvino", SimpleNamespace(Core=lambda: core))
    assert workers["gr00t_infer_worker"]._openvino_device(requested) == expected


_INPUTS_PROBE = """
import json, sys
sys.path.insert(0, sys.argv[1])
import numpy as np, torch
from types import SimpleNamespace
import gr00t_patches as patches
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

processor = Gr00tN1d7Processor(
    {"libero_sim": MODALITY_CONFIGS["libero_sim"]},
    image_crop_size=[230, 230], image_target_size=[256, 256], shortest_image_edge=int(sys.argv[2]),
    use_albumentations=True, model_name="Qwen/Qwen3-VL-2B-Instruct", transformers_loading_kwargs={},
)
processor.eval()
report = {"fast": [], "identical": []}
random = np.random.default_rng(0)
# Upstream's policy casts to bf16 without naming the type; the Suite's names it.
for dtype, attributes in ((torch.bfloat16, {}), (None, {"model_dtype": None})):
    policy = SimpleNamespace(processor=processor, collate_fn=processor.collator, **attributes)
    upstream = processor._get_vlm_inputs, processor.collator

    def prepare(vlm_inputs, collate, size, prompt):
        images = {k: [random_images[k]] for k in ("image", "wrist_image")}
        content = vlm_inputs(image_keys=["image", "wrist_image"], images=images, masks=None,
                             image_transform=processor.eval_image_transform, language=prompt)
        fast = "frames" in content["vlm_content"]
        return fast, dict(collate([{"state": np.ones((1, 4), np.float32), "embodiment_id": 2, **content}])["inputs"])

    patches.DirectInputs.install(policy)
    for size, prompt in [((256, 256), "a"), ((256, 256), "a"), ((480, 640), "a"), ((720, 1280), "a"),
                         ((480, 640), "put it down"), ((480, 640), "put it down"), ((37, 91), "put it down")]:
        random_images = {k: random.integers(0, 256, (*size, 3), dtype=np.uint8) for k in ("image", "wrist_image")}
        _, expected = prepare(*upstream, size, prompt)
        fast, actual = prepare(processor._get_vlm_inputs, policy.collate_fn, size, prompt)
        for inputs in (expected, actual):  # Gr00tPolicy casts what the collator returns.
            inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
        report["fast"].append(fast)
        report["identical"].append(actual.keys() == expected.keys() and all(
            actual[k].dtype == expected[k].dtype and torch.equal(actual[k], expected[k]) for k in expected))
    del processor._get_vlm_inputs
print("PROBE " + json.dumps(report))
"""


@pytest.mark.skipif(
    not os.environ.get("PHYSICALAI_RUN_GR00T_ENV_TESTS"),
    reason="Set PHYSICALAI_RUN_GR00T_ENV_TESTS=1: prepares the GR00T OpenVINO environment (about 2 GB, CPU).",
)
@pytest.mark.parametrize(
    ("edge", "fast"),
    [
        (256, [False, True, True, True, False, True, True]),  # Upstream's code runs once per prompt.
        (224, [False] * 7),  # Qwen's processor enlarges these frames, which the faster code leaves to upstream.
    ],
)
def test_direct_inputs_are_identical_to_upstream(edge: int, fast: list[bool]) -> None:
    from physicalai_gr00t_policy_plugin import envs  # ruff: ignore[import-outside-top-level]

    prepared = envs.OPENVINO.prepare()
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]  # Prepared interpreter, fixed probe.
        [str(prepared.python), "-I", "-c", _INPUTS_PROBE, str(_WORKER_DIR), str(edge)],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
        env={"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", "")},
    )
    lines = [line for line in result.stdout.splitlines() if line.startswith("PROBE ")]
    assert lines, result.stderr[-4000:]
    report = json.loads(lines[-1].removeprefix("PROBE "))
    assert report["identical"] == [True] * 14
    assert report["fast"] == fast * 2
    assert ("upstream's slower code" in result.stderr) == (edge != 256)


_OFFLINE_PROBE = """
import json, sys
sys.path.insert(0, sys.argv[1])
import torch
import gr00t_patches as patches
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

name = "Qwen/Qwen3-VL-2B-Instruct"
patches.skip_tokenizer_lookup()
AutoProcessor.from_pretrained(name)
original = Qwen3VLForConditionalGeneration.from_pretrained
with patches.backbone_without_weights(), torch.device("meta"):  # Enough to see what it builds.
    models = [
        Qwen3VLForConditionalGeneration.from_pretrained(name, attn_implementation="sdpa", **options)
        for options in ({}, {"torch_dtype": torch.bfloat16})
    ]
print("PROBE " + json.dumps({
    "dtypes": [sorted({str(p.dtype) for p in model.parameters()}) for model in models],
    "restored": Qwen3VLForConditionalGeneration.from_pretrained == original,
}))
"""


@pytest.mark.skipif(
    not os.environ.get("PHYSICALAI_RUN_GR00T_ENV_TESTS"),
    reason="Set PHYSICALAI_RUN_GR00T_ENV_TESTS=1: prepares the GR00T OpenVINO environment (about 2 GB, CPU).",
)
def test_backbone_loads_offline_without_its_weights(tmp_path: Path) -> None:
    from physicalai_gr00t_policy_plugin import envs  # ruff: ignore[import-outside-top-level]

    prepared = envs.OPENVINO.prepare()
    env = {"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", ""), "HF_HUB_CACHE": str(tmp_path)}
    offline = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}  # What the adapter's `offline` option sets.
    for extra in ({}, offline):  # The first run fills the empty cache.
        result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]  # Prepared interpreter, fixed probe.
            [str(prepared.python), "-I", "-c", _OFFLINE_PROBE, str(_WORKER_DIR)],
            capture_output=True,
            text=True,
            check=False,
            timeout=900,
            env=env | extra,
        )
        lines = [line for line in result.stdout.splitlines() if line.startswith("PROBE ")]
        assert lines, result.stderr[-4000:]
        report = json.loads(lines[-1].removeprefix("PROBE "))
        assert report == {"dtypes": [["torch.float32"], ["torch.bfloat16"]], "restored": True}
    assert not list(tmp_path.rglob("*.safetensors"))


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
    verified: list[str] = []

    class _ExportConfig:
        output_dir: str

        def __init__(self, **kwargs: Any) -> None:  # ruff: ignore[any-type]
            for key, value in kwargs.items():
                setattr(self, key, value)
            self.output_name = "gr00t_n1d7_fp16"

    def verify_openvino_single_ov(output_path: str) -> dict[str, Any]:
        verified.append(Path(output_path).read_text(encoding="utf-8"))
        return {"cosine": 0.9999, "mae": 1e-4, "flag": True, "bad": float("nan")}

    def exporter_main(config: _ExportConfig) -> None:
        output_path = Path(config.output_dir) / "model.xml"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("fp16", encoding="utf-8")
        exporter_mod.verify_openvino_single_ov(output_path=str(output_path))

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

    # Called as `python -I gr00t_int8.py model.xml`, and before the exporter verifies the IR.
    nncf_python = tmp_path / "python"
    nncf_python.write_text('#!/bin/sh\n[ -f "$2" ] && printf int8 > "$3"\n', encoding="utf-8")
    nncf_python.chmod(0o755)
    record = export_worker.export(
        _FakeContext(project=tmp_path),
        model_path=str(tmp_path / "ckpt"),
        embodiment_tag="LIBERO_PANDA",
        output_dir=str(out_dir),
        nncf_python=str(nncf_python),
    )
    assert record["precision"] == "int8"
    assert verified == ["fp16", "int8"]


_MODEL_PROBE = """
import sys
import numpy as np
import openvino as ov
from openvino import opset13 as ops

path, action = sys.argv[1:]
if action == "write":
    x = ops.parameter([1, 256], np.float32)
    weights = np.random.default_rng(0).normal(size=(256, 256)).astype(np.float32)
    ov.save_model(ov.Model([ops.matmul(x, weights, False, False)], [x]), path)
model = ov.Core().read_model(path)
types = sorted({op.get_element_type().get_type_name() for op in model.get_ops() if op.get_type_name() == "Constant"})
output = ov.Core().compile_model(model, "CPU")(np.ones((1, 256), np.float32))[0]
print("PROBE", types, *output[0, :8])
"""


@pytest.mark.skipif(
    not os.environ.get("PHYSICALAI_RUN_GR00T_ENV_TESTS"),
    reason="Set PHYSICALAI_RUN_GR00T_ENV_TESTS=1: prepares the GR00T OpenVINO and NNCF environments (CPU).",
)
def test_int8_weights_load_in_the_openvino_environment(tmp_path: Path) -> None:
    from physicalai_gr00t_policy_plugin import envs  # ruff: ignore[import-outside-top-level]

    model = tmp_path / "model.xml"

    def run(python: Path, *args: str) -> list[str]:
        result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]  # Prepared interpreter.
            [str(python), "-I", *args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr[-4000:]
        return [line for line in result.stdout.splitlines() if line.startswith("PROBE ")]

    openvino = envs.OPENVINO.prepare().python
    (before,) = run(openvino, "-c", _MODEL_PROBE, str(model), "write")
    size = model.with_suffix(".bin").stat().st_size
    run(envs.NNCF.prepare().python, str(_WORKER_DIR / "gr00t_int8.py"), str(model))
    (after,) = run(openvino, "-c", _MODEL_PROBE, str(model), "read")

    assert "'i8'" not in before
    assert "'i8'" in after
    assert model.with_suffix(".bin").stat().st_size < 0.6 * size
    assert sorted(path.name for path in tmp_path.iterdir()) == ["model.bin", "model.xml"]
    values = [np.array(line.split("]")[1].split(), dtype=np.float32) for line in (before, after)]
    np.testing.assert_allclose(*values, atol=0.5)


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


def test_hf_progress_records_cancelled_step_when_cancel_arrives_before_on_log(
    workers: dict[str, ModuleType],
) -> None:
    """Cancellation arriving between ``on_step_end`` and ``on_log`` must still set ``cancelled_step``."""
    ctx = _FakeContext(hosted=True)
    run = workers["gr00t_patches"].TrainRun()
    callback = _progress_callback(workers, ctx, run)
    control: Any = SimpleNamespace(should_training_stop=False, should_log=True)

    callback.on_step_end(None, SimpleNamespace(global_step=4, max_steps=10), control)
    assert control.should_training_stop is False
    assert run.cancelled_step is None

    ctx.cancelled.set()
    callback.on_log(None, SimpleNamespace(global_step=4, max_steps=10), control, logs={"loss": 0.25})
    assert control.should_training_stop is True
    assert (run.global_step, run.cancelled_step) == (4, 4)
    assert ctx.events == [(4, 10, {"loss": 0.25})]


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
    recorded_before_training: list[bool] = []

    def native_run(cfg: Any) -> None:  # ruff: ignore[any-type]
        # A run killed during its final save must still have its run info.
        recorded_before_training.append((Path(cfg.training.output_dir) / "physicalai_run.json").is_file())

    experiment_mod.run = native_run  # type: ignore[attr-defined]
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
    assert (out / workers["gr00t_patches"].RUN_INFO_NAME).is_file()
    assert recorded_before_training == [True]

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
