# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Torch-free OpenVINO pipeline pieces, packaging, and the Runtime adapter with fake graphs.

The real conversion is checked against PyTorch by the export worker itself on every export;
these tests pin the numpy ports to hand-computed values and the glue around the graphs.
"""

import importlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from physicalai.inference import InferenceModel
from physicalai.inference.manifest import Manifest, MetadataSpec, ModelSpec, PolicySource, PolicySpec

from physicalai_starvla_policy_plugin import engine
from physicalai_starvla_policy_plugin import envs as environments
from physicalai_starvla_policy_plugin.engine import openvino_packaging as openvino_package
from physicalai_starvla_policy_plugin.runtime import openvino as openvino_runtime
from physicalai_starvla_policy_plugin.runtime import openvino_pipeline as pipeline
from physicalai_starvla_policy_plugin.runtime.descriptor import ARTIFACT, IoSpec, load_openvino_descriptor

VOCAB = {"[UNK]": 0, "<vs>": 1, "<img>": 2, "<ve>": 3, "pick": 4, "up": 5, "go": 6, "<q>": 7, "STATE": 8, "ACTION": 9}


@pytest.mark.parametrize(
    ("size", "expected"),
    [((256, 256), (256, 256)), ((224, 224), (256, 256)), ((480, 640), (480, 640)), ((250, 333), (256, 320))],
)
def test_smart_resize_matches_qwen_vl(size: tuple[int, int], expected: tuple[int, int]) -> None:
    assert pipeline.smart_resize(*size, 32, 65536, 16777216) == expected


@pytest.mark.parametrize(
    ("size", "resized"),
    [((224, 224), (256, 256)), ((200, 300), (224, 320)), ((480, 640), (256, 352)), ((120, 160), (256, 320))],
)
def test_resize_matches_torchvision_uint8_bicubic(size: tuple[int, int], resized: tuple[int, int]) -> None:
    torch = pytest.importorskip("torch")
    functional = pytest.importorskip("torchvision.transforms.v2.functional")
    if "AVX2" not in torch.backends.cpu.get_cpu_capability():
        pytest.skip("torchvision's exact uint8 bicubic kernel needs AVX2")
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0 : size[0], 0 : size[1]]
    smooth = np.stack([127 + 120 * np.sin(xx / 7 + c) * np.cos(yy / 11) for c in range(3)], -1).astype(np.uint8)
    for image in (rng.integers(0, 256, (*size, 3), dtype=np.uint8), smooth):
        expected = functional.resize(
            torch.from_numpy(image).permute(2, 0, 1),
            list(resized),
            interpolation=functional.InterpolationMode.BICUBIC,
            antialias=True,
        )
        np.testing.assert_array_equal(pipeline.resize_bicubic(image, *resized), expected.permute(1, 2, 0).numpy())


def test_resize_keeps_an_axis_that_already_has_its_size() -> None:
    image = np.random.default_rng(1).integers(0, 256, (6, 9, 3), dtype=np.uint8)
    np.testing.assert_array_equal(pipeline.resize_bicubic(image, 6, 9), image)
    widened = pipeline.resize_bicubic(image, 6, 12)
    assert widened.shape == (6, 12, 3)
    assert widened.dtype == np.uint8
    # A constant image stays constant: each output's weights sum to one in fixed point.
    np.testing.assert_array_equal(pipeline.resize_bicubic(np.full((7, 5, 3), 200, np.uint8), 16, 11), 200)


def test_image_patches_use_merge_window_order() -> None:
    spec = {"resized": [8, 8], "mean": [0.0] * 3, "std": [1 / 255] * 3, "patch_size": 2, "temporal_patch_size": 2}
    spec["merge_size"] = 2
    image = np.arange(8 * 8 * 3, dtype=np.int64).reshape(8, 8, 3).astype(np.uint8)
    patches = pipeline.image_patches(image, spec)
    assert patches.shape == (16, 3 * 2 * 2 * 2)
    # Row for patch (y=1, x=2): merge block (0, 1), position (1, 0) inside it -> 1*4 + 1*2 + 0.
    # Columns are (channel, temporal, dy, dx); the frame is repeated over the temporal axis.
    row = patches[6].reshape(3, 2, 2, 2)
    np.testing.assert_array_equal(row[:, 0], row[:, 1])
    np.testing.assert_array_equal(row[:, 0], image[2:4, 4:6].transpose(2, 0, 1).astype(np.float32))


def test_rope_index_offsets_image_grid_after_text() -> None:
    ids = np.array([[9, 9, 1, 2, 2, 2, 2, 3, 9]])
    positions = pipeline.rope_index(ids, [[1, 4, 4]], {"merge_size": 2, "image_token_id": 2})
    assert positions.shape == (3, 1, 9)
    np.testing.assert_array_equal(
        positions[:, 0],
        [[0, 1, 2, 3, 3, 3, 3, 5, 6], [0, 1, 2, 3, 3, 4, 4, 5, 6], [0, 1, 2, 3, 4, 3, 4, 5, 6]],
    )
    with pytest.raises(ValueError, match="image"):
        pipeline.rope_index(ids, [[1, 4, 4], [1, 4, 4]], {"merge_size": 2, "image_token_id": 2})


@pytest.mark.parametrize(
    ("mode", "stats", "raw", "normalized"),
    [
        ("min_max", {"min": [0, 1], "max": [2, 1]}, [1.5, 7.0], [0.5, 0.0]),
        ("q99", {"q01": [0, 1], "q99": [1, 1]}, [5.0, 7.0], [2.2, 2.2]),
        ("q99", {"q01": [0, 0], "q99": [4, 4]}, [1.0, 3.0], [-0.5, 0.5]),
        ("mean_std", {"mean": [1, 2], "std": [2, 0]}, [5.0, 7.0], [2.0, 7.0]),
        ("binary", {}, [0.2, 0.9], [0.0, 1.0]),
    ],
)
def test_normalization_matches_starvla(mode: str, stats: dict, raw: list, normalized: list) -> None:
    spec = {"mode": mode, "stats": stats}
    np.testing.assert_allclose(pipeline.normalize(np.array(raw), spec, 0.5), normalized, rtol=1e-6)


def test_unnormalization_inverts_starvla_modes() -> None:
    x = np.array([[-1.0, 0.0, 1.0]], np.float32)
    np.testing.assert_allclose(
        pipeline.unnormalize(x, {"mode": "min_max", "stats": {"min": [0] * 3, "max": [2] * 3}}, 0.5),
        [[0, 1, 2]],
    )
    np.testing.assert_allclose(
        pipeline.unnormalize(x, {"mode": "mean_std", "stats": {"mean": [1] * 3, "std": [2] * 3}}, 0.5),
        [[-1, 1, 3]],
    )
    np.testing.assert_allclose(pipeline.unnormalize(x, {"mode": "binary", "stats": {}}, 0.5), [[0, 0, 1]])
    with pytest.raises(ValueError, match="mode"):
        pipeline.unnormalize(x, {"mode": "scale", "stats": {}}, 0.5)


def test_bfloat16_embeddings_are_exact(tmp_path: Path) -> None:
    values = np.array([[1.0, -2.5], [0.15625, 3.0e-5]], np.float32)
    bits = (values.view(np.uint32) >> 16).astype(np.uint16)
    np.save(tmp_path / "e.npy", bits)
    table = pipeline.EmbeddingTable(tmp_path / "e.npy", "bfloat16")
    expected = (bits.astype(np.uint32) << 16).view(np.float32)
    np.testing.assert_array_equal(table(np.array([1, 0])), expected[[1, 0]])
    np.testing.assert_array_equal(table(np.array([0]))[0, :1], [1.0])


def test_export_image_size_is_only_read_once_resolved(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.syspath_prepend(str(environments.WORKER_DIR))
    worker = importlib.import_module("starvla_openvino_export")

    export = worker.Export(tmp_path, tmp_path / "out", "fp16", image_size=None)
    with pytest.raises(worker.ExportError, match="image size"):
        _ = export.resolved_image_size
    export.image_size = (224, 256)
    assert export.resolved_image_size == (224, 256)


# A tiny OpenVINO package: real descriptor, tokenizer and embeddings, fake compiled graphs. ------
@pytest.fixture
def descriptor(io: IoSpec) -> dict[str, Any]:
    return {
        "format_version": 1,
        "backend": "openvino",
        "policy": "QwenGR00T",
        "weights": "fp16",
        "unnorm_key": "franka",
        "io": {"cameras": io.cameras, "state": io.state, "action": io.action},
        "image": {
            "cameras": 2,
            "size": [4, 4],
            "resized": [4, 4],
            "grid": [1, 2, 2],
            "tokens": 4,
            "mean": [0.5] * 3,
            "std": [0.5] * 3,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "merge_size": 1,
        },
        "prompt": {"prefix": "<vs><img><ve><vs><img><ve>", "suffix": " go", "image_token": "<img>"},
        "tokens": {"image_token_id": 2, "vision_start_token_id": 1},
        "embedding": {"dtype": "float32", "shape": [len(VOCAB), 3]},
        "state": {"keys": [["state.arm", 2]]},
        "action": {"keys": [["action.arm", 2], ["action.gripper", 1]], "horizon": 2, "dim": 3},
        "normalization": {
            "binary_threshold": 0.5,
            "keys": {
                "state.arm": {"mode": "min_max", "stats": {"min": [0, 0], "max": [1, 2]}},
                "action.arm": {"mode": "mean_std", "stats": {"mean": [10, 20], "std": [1, 2]}},
                "action.gripper": {"mode": "binary", "stats": {}},
            },
        },
        "validation": {"actions": {"max_abs": 0.0}},
    }


def _write_artifact(artifact: Path, descriptor: dict[str, Any]) -> Path:
    from tokenizers import Tokenizer, models, pre_tokenizers  # ruff: ignore[import-outside-top-level]

    artifact.mkdir(parents=True)
    tokenizer = Tokenizer(models.WordLevel(VOCAB, unk_token="[UNK]"))  # ruff: ignore[hardcoded-password-func-arg]
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(["<vs>", "<img>", "<ve>", "<q>"])
    tokenizer.save(str(artifact / pipeline.TOKENIZER))
    np.save(artifact / pipeline.EMBEDDINGS, np.arange(len(VOCAB) * 3, dtype=np.float32).reshape(-1, 3))
    for name in pipeline.MODELS:
        (artifact / f"{name}.xml").write_text("<net/>")
        (artifact / f"{name}.bin").write_bytes(b"")
    (artifact / pipeline.DESCRIPTOR).write_text(json.dumps(descriptor))
    return artifact


class FakePipeline(pipeline.StarVLAPipeline):
    """Real glue, preprocessing and normalization; the three graphs are recorded fakes."""

    calls: list[dict[str, Any]]

    def __init__(self, artifact: Path, device: str = "CPU", config: dict | None = None) -> None:
        """Load the real descriptor, tokenizer and embeddings; record graph calls."""
        from tokenizers import Tokenizer  # ruff: ignore[import-outside-top-level]

        self.artifact, self.device, self.config = artifact, device, config
        self.descriptor = pipeline.load_descriptor(artifact)
        self.embeddings = pipeline.EmbeddingTable(artifact / pipeline.EMBEDDINGS, "float32")
        self.tokenizer = Tokenizer.from_file(str(artifact / pipeline.TOKENIZER))
        self.calls = []
        FakePipeline.last = self

        def vision(inputs: list[np.ndarray]) -> dict[str, np.ndarray]:
            pixels = inputs[0]
            return {"embeds": pixels[:, :3] * 0 + 100, "deepstack": np.ones((len(pixels), 3), np.float32)}

        def llm(inputs: list[np.ndarray]) -> list[np.ndarray]:
            embeds, mask, positions, deepstack = inputs
            self.calls.append({"embeds": embeds, "mask": mask, "positions": positions, "deepstack": deepstack})
            return [embeds + deepstack.sum(0)]

        def head(inputs: list[np.ndarray]) -> list[np.ndarray]:
            # Inputs arrive in the order the package declares; QwenOFT's head takes only its queries.
            values = dict(zip(pipeline.head_inputs(self.descriptor), inputs, strict=True))
            state, noise = values.get("state"), values.get("noise")
            self.calls.append(
                {
                    "hidden": values.get("vl_embs"),
                    "state": state,
                    "noise": noise,
                    "head_mask": values.get("attention_mask"),
                    "queries": values.get("queries"),
                },
            )
            action = self.descriptor["action"]
            return [
                np.zeros((1, action["horizon"], action["dim"]), np.float32) + (state.sum() if state is not None else 0),
            ]

        self.models = {"vision": vision, "llm": llm, "head": head}


def _write_ov_manifest(package: Path, policy: str) -> None:
    Manifest(
        policy=PolicySpec(name=policy, source=PolicySource()),
        model=ModelSpec(artifacts={openvino_package.BACKEND: openvino_package.OPENVINO_ARTIFACT}),
        metadata=MetadataSpec(created_by="physicalai-starvla-policy-plugin"),
    ).save(package / "manifest.json")


@pytest.fixture
def ov_package(tmp_path: Path, descriptor: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> Path:
    package = tmp_path / "ov-export"
    _write_artifact(package / openvino_package.OPENVINO_ARTIFACT, descriptor)
    _write_ov_manifest(package, "QwenGR00T")
    monkeypatch.setattr(openvino_runtime.pipeline, "StarVLAPipeline", FakePipeline)
    return package


@pytest.fixture
def observation() -> dict:
    return {
        "images": {"front": np.zeros((4, 4, 3), np.uint8), "wrist": np.full((4, 4, 3), 255, np.uint8)},
        "state": np.array([0.5, 1.0], np.float32),
        "task": "pick up",
    }


def test_runtime_adapter_glue_and_normalization(ov_package: Path, observation: dict) -> None:
    model = InferenceModel(ov_package, seed=3)
    assert model.backend == "starvla_openvino"
    first = model(observation)["action"]
    fake = FakePipeline.last
    assert fake.device == "CPU"
    llm, head = fake.calls[0], fake.calls[1]
    # "<vs><img x4><ve>" twice, then "pick up go".
    assert llm["embeds"].shape == (1, 15, 3)
    image_rows = llm["embeds"][0, [1, 2, 3, 4, 7, 8, 9, 10]]
    np.testing.assert_array_equal(image_rows, 100)
    np.testing.assert_array_equal(llm["embeds"][0, 0], [3, 4, 5])  # "<vs>" row of the embedding table.
    np.testing.assert_array_equal(llm["deepstack"][0, 0, [0, 5, 6]], 0)
    np.testing.assert_array_equal(llm["mask"], 1)
    # Temporal mRoPE axis: image tokens share t; the next text token follows the grid's max.
    np.testing.assert_array_equal(llm["positions"][0, 0, :6], [0, 1, 1, 1, 1, 3])
    # min_max state normalization: [0.5, 1.0] over [0..1, 0..2] -> [0, 0].
    np.testing.assert_allclose(head["state"], [[[0.0, 0.0]]])
    assert head["noise"].shape == (1, 2, 3)
    assert head["head_mask"].all()
    # Head returns 0 normalized; arm mean_std -> mean (Runtime slice 1:3), gripper binary -> 0 (slice 0:1).
    np.testing.assert_allclose(first, [[[0, 10, 20], [0, 10, 20]]])

    model(observation)
    model.reset()
    model(observation)
    noises = [call["noise"] for call in fake.calls if "noise" in call]
    np.testing.assert_array_equal(noises[0], noises[2])
    assert not np.array_equal(noises[0], noises[1])
    model.close()


def test_runtime_adapter_rejects_wrong_camera_size(ov_package: Path, observation: dict) -> None:
    model = InferenceModel(ov_package)
    observation["images"]["front"] = np.zeros((5, 4, 3), np.uint8)
    with pytest.raises(ValueError, match="4x4x3"):
        model(observation)


def test_device_names_map_to_openvino() -> None:
    adapter = openvino_runtime.StarVLAOpenVINOAdapter(device="xpu")
    assert adapter.output_names == ["action"]
    assert openvino_runtime._DEVICES[adapter.device.lower()] == "GPU"


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.pop("validation"),
        lambda d: d.update(backend="native"),
        lambda d: d.update(weights="int4"),
        lambda d: d["state"].update(keys=[["state.arm", 3]]),
        lambda d: d["normalization"]["keys"]["state.arm"].update(mode="scale"),
        lambda d: d.update(state={}),
        lambda d: d.update(state="bad"),
        lambda d: d.update(action={"keys": [["action.arm"]]}),
        lambda d: d.update(action={"keys": [["action.arm", True]]}),
        lambda d: d.update(normalization={}),
        lambda d: d.update(normalization={"keys": {"state.arm": "not-a-dict"}}),
        lambda d: d.update(head="bad"),
        lambda d: d.update(head={}),
        lambda d: d.update(head={"inputs": [123]}),
        lambda d: d.update(image={}),
        lambda d: d.update(image={"cameras": True}),
    ],
)
def test_descriptor_rejects_unvalidated_or_mismatched_packages(
    tmp_path: Path,
    descriptor: dict,
    change: Callable[[dict], object],
) -> None:
    change(descriptor)
    artifact = _write_artifact(tmp_path / "artifact", descriptor)
    with pytest.raises(ValueError, match=r"Unsupported|mapping|modes|Package"):
        load_openvino_descriptor(artifact)


def _fake_export_worker(
    descriptor: dict,
    monkeypatch: pytest.MonkeyPatch,
    *,
    error: Exception | None = None,
) -> list:
    calls = []

    def fake_run_job(env: object, entrypoint: object, method: str = "train", /, **kwargs: object) -> dict[str, Any]:
        job_kwargs = kwargs["kwargs"]
        assert isinstance(job_kwargs, dict)
        # The worker builds the graphs from the staged native package; keep its config for checks.
        staged_config = Path(job_kwargs["artifact"]) / "model" / "config.yaml"
        calls.append(((env, entrypoint, method), {**kwargs, "staged_config": staged_config.read_text()}))
        if error is not None:
            raise error
        _write_artifact(Path(job_kwargs["output"]), descriptor)
        return {"validation": descriptor["validation"]}

    monkeypatch.setattr(openvino_package, "run_job", fake_run_job)
    return calls


def test_openvino_export_keeps_only_graphs_and_records_provenance(
    tmp_path: Path,
    checkpoint: Path,
    backbone: Path,
    io: IoSpec,
    descriptor: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _fake_export_worker(descriptor, monkeypatch)
    output = engine.StarVLAEngine.export(
        checkpoint,
        tmp_path / "ov",
        backend="openvino",
        backbone_path=backbone,
        io=io,
        unnorm_key="franka",
        openvino_weights="int8",
        image_size=(4, 4),
    )
    (env, entrypoint, method), kwargs = calls[0]
    assert env is environments.QWENGR00T_OPENVINO_ENV
    assert entrypoint == environments.WORKER_DIR
    assert method == "export"
    assert kwargs["handler"] == "starvla_openvino_export"
    assert kwargs["device"] == "cpu"
    assert kwargs["kwargs"]["weights"] == "int8"
    assert kwargs["kwargs"]["image_size"] == [4, 4]
    assert Path(kwargs["kwargs"]["artifact"]).name == ARTIFACT
    assert not kwargs["extra_env"]["CUDA_VISIBLE_DEVICES"]
    assert kwargs["extra_env"]["HF_HUB_OFFLINE"] == "1"
    assert kwargs["extra_env"]["TRANSFORMERS_OFFLINE"] == "1"
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["model"]["artifacts"] == {"starvla_openvino": "policy.starvla_ov"}
    assert "callbacks" not in manifest["model"]
    artifact = output / openvino_package.OPENVINO_ARTIFACT
    saved = json.loads((artifact / "package.json").read_text())
    assert saved["export_environment"] == environments.QWENGR00T_OPENVINO.provenance()
    assert sorted(path.name for path in output.iterdir()) == ["manifest.json", "policy.starvla_ov"]
    assert not list(output.rglob("*.safetensors"))
    assert not list(tmp_path.glob(".starvla-openvino-*"))
    assert not list(tmp_path.glob(".ov.*"))


def test_failed_openvino_export_leaves_nothing(
    tmp_path: Path,
    checkpoint: Path,
    backbone: Path,
    io: IoSpec,
    descriptor: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_export_worker(descriptor, monkeypatch, error=RuntimeError("starvla worker raised ExportError: failed"))
    with pytest.raises(RuntimeError, match="ExportError: failed"):
        openvino_package.write_openvino_package(
            checkpoint,
            tmp_path / "ov",
            backbone=backbone,
            io=io,
            unnorm_key="franka",
        )
    assert not (tmp_path / "ov").exists()
    assert not list(tmp_path.glob(".starvla-openvino-*"))
    assert not list(tmp_path.glob(".ov.*"))


def test_openvino_export_runs_through_real_isolate_run_job(
    tmp_path: Path,
    checkpoint: Path,
    backbone: Path,
    io: IoSpec,
    descriptor: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise write_openvino_package end-to-end through run_job over PAI1 with a stand-in worker."""
    from physicalai.isolate import Environment  # ruff: ignore[import-outside-top-level]

    worker_dir = tmp_path / "standin_ov_worker"
    worker_dir.mkdir()
    (worker_dir / "starvla_openvino_export.py").write_text(
        f"""
from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np

DESCRIPTOR = {json.dumps(descriptor)!r}


def export(artifact: str, output: str, *, weights: str = "fp16", image_size=None) -> dict:
    assert Path(artifact).is_dir()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    for name in ("vision", "llm", "head"):
        (out / f"{{name}}.xml").write_text("<net/>")
        (out / f"{{name}}.bin").write_bytes(b"")
    np.save(out / "embed_tokens.npy", np.zeros((10, 3), dtype=np.float32))
    (out / "tokenizer.json").write_text("{{}}")
    data = json.loads(DESCRIPTOR)
    data["weights"] = weights
    if image_size is not None:
        data["image"]["size"] = list(image_size)
    (out / "package.json").write_text(json.dumps(data, indent=2) + "\\n")
    return {{"validation": data["validation"]}}
""",
        encoding="utf-8",
    )
    # Clear package verification only because the host test venv does not install `starvla`.
    test_env = Environment(
        source=environments.QWENGR00T_OPENVINO_ENV.source,
        profile=environments.QWENGR00T_OPENVINO_ENV.profile,
        name=environments.QWENGR00T_OPENVINO_ENV.name,
        owner=environments.QWENGR00T_OPENVINO_ENV.owner,
        distribution=environments.QWENGR00T_OPENVINO_ENV.distribution,
        package=None,
    )
    test_spec = environments.PolicyEnvironment(
        policy="QwenGR00T",
        env=test_env,
        revision=environments.QWENGR00T_OPENVINO.revision,
        version=environments.QWENGR00T_OPENVINO.version,
    )
    monkeypatch.setattr(environments, "WORKER_DIR", worker_dir)
    monkeypatch.setattr(environments, "for_openvino_export", lambda _policy: test_spec)

    output = openvino_package.write_openvino_package(
        checkpoint,
        tmp_path / "ov-real",
        backbone=backbone,
        io=io,
        unnorm_key="franka",
        weights="int8",
        image_size=(4, 4),
        interpreter=sys.executable,
    )

    saved = load_openvino_descriptor(output / openvino_package.OPENVINO_ARTIFACT)
    assert saved["weights"] == "int8"
    assert saved["image"]["size"] == [4, 4]
    assert saved["export_environment"] == test_spec.provenance()


@pytest.mark.parametrize(
    ("options", "message"),
    [({"weights": "int4"}, "weights"), ({"image_size": (4,)}, "image_size"), ({"image_size": (4, 0)}, "image_size")],
)
def test_openvino_export_options_are_validated(
    tmp_path: Path,
    checkpoint: Path,
    backbone: Path,
    io: IoSpec,
    options: dict,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        openvino_package.write_openvino_package(
            checkpoint,
            tmp_path / "ov",
            backbone=backbone,
            io=io,
            unnorm_key="franka",
            **options,
        )


@pytest.mark.parametrize(
    ("model_type", "match"),
    [("qwen3_5", "export supports Qwen3-VL backbones"), ("qwen3_vl_moe", "Qwen3-VL MoE backbones are not supported")],
)
def test_openvino_export_refuses_other_backbones_before_staging(
    tmp_path: Path,
    checkpoint: Path,
    backbone: Path,
    io: IoSpec,
    monkeypatch: pytest.MonkeyPatch,
    model_type: str,
    match: str,
) -> None:
    (backbone / "config.json").write_text(json.dumps({"model_type": model_type}))
    staged = Mock()
    monkeypatch.setattr(openvino_package, "write_package", staged)

    with pytest.raises(ValueError, match=match):
        openvino_package.write_openvino_package(
            checkpoint,
            tmp_path / "ov",
            backbone=backbone,
            io=io,
            unnorm_key="franka",
        )
    staged.assert_not_called()


def test_package_without_state_runs_without_it(
    tmp_path: Path,
    descriptor: dict[str, Any],
    observation: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A checkpoint trained without include_state exports a head with no state input; Runtime needs none."""
    package = tmp_path / "ov-stateless"
    descriptor = {**descriptor, "io": {**descriptor["io"], "state": {}}, "state": {"keys": []}}
    _write_artifact(package / openvino_package.OPENVINO_ARTIFACT, descriptor)
    _write_ov_manifest(package, "QwenGR00T")
    monkeypatch.setattr(openvino_runtime.pipeline, "StarVLAPipeline", FakePipeline)

    with InferenceModel(package, seed=3) as model:
        action = model({key: value for key, value in observation.items() if key != "state"})["action"]

    head = FakePipeline.last.calls[1]
    assert head["state"] is None
    assert head["noise"].shape == (1, 2, 3)
    np.testing.assert_allclose(action, [[[0, 10, 20], [0, 10, 20]]])


def test_state_tokens_match_starvlas_binning() -> None:
    """``state2str_transform``: 256 uniform bins over [-1, 1], with values outside clamped to -1 and 255."""
    state = np.array([[[-1.5, -1.0, -0.5, 0.0, 0.1, 0.99, 1.0, 2.0]]], np.float32)
    assert pipeline.state_tokens(state, 256) == "-1 0 64 128 140 254 255 255"


def _install(tmp_path: Path, descriptor: dict, monkeypatch: pytest.MonkeyPatch, policy: str) -> Path:
    package = tmp_path / f"ov-{policy}"
    _write_artifact(package / openvino_package.OPENVINO_ARTIFACT, descriptor)
    _write_ov_manifest(package, policy)
    monkeypatch.setattr(openvino_runtime.pipeline, "StarVLAPipeline", FakePipeline)
    return package


def test_a_qwenoft_package_prompts_with_state_and_reads_its_query_tokens(
    tmp_path: Path,
    descriptor: dict,
    observation: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    descriptor = {
        **descriptor,
        "policy": "QwenOFT",
        "prompt": {**descriptor["prompt"], "instruction_suffix": " <q><q>"},
        "state": {"keys": [["state.arm", 2]], "prompt_bins": 256},
        "head": {"inputs": ["queries"]},
        "queries": {"token_id": VOCAB["<q>"], "count": 2},
    }
    package = _install(tmp_path, descriptor, monkeypatch, "QwenOFT")

    with InferenceModel(package, seed=3) as model:
        action = model(observation)["action"]
        fake = FakePipeline.last
        # min_max state [0.5, 1.0] normalizes to [0, 0]: bin 128 twice, as StarVLA's text.
        assert fake.instruction("pick up", np.zeros((1, 1, 2), np.float32)) == "pick up [STATE] 128 128 [ACTION] <q><q>"
        with pytest.raises(ValueError, match="state"):
            fake.instruction("pick up")

    llm, head = fake.calls
    ids = llm["embeds"][0, :, 0] / 3  # Each embedding row starts at 3 * token id.
    query_positions = np.flatnonzero(ids == VOCAB["<q>"])
    assert len(query_positions) == 2
    # The head reads the text model's output at the query tokens, and no noise or state.
    np.testing.assert_array_equal(head["queries"], (llm["embeds"] + llm["deepstack"].sum(0))[:, query_positions])
    assert head["noise"] is None
    assert head["state"] is None
    np.testing.assert_allclose(action, [[[0, 10, 20], [0, 10, 20]]])


def test_a_qwenpi_package_feeds_stacked_layers_and_noise(
    tmp_path: Path,
    descriptor: dict,
    observation: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    descriptor = {
        **descriptor,
        "policy": "QwenPI",
        "head": {"inputs": ["vl_embs", "attention_mask", "state", "noise"]},
    }
    package = _install(tmp_path, descriptor, monkeypatch, "QwenPI")

    def layers(inputs: list[np.ndarray]) -> list[np.ndarray]:  # The last two layers' hidden states.
        embeds = inputs[0]
        return [np.stack([embeds, embeds + 1])]

    with InferenceModel(package, seed=3) as model:
        FakePipeline.last.models["llm"] = layers
        model(observation)
    head = FakePipeline.last.calls[-1]
    assert head["hidden"].shape == (2, 1, 15, 3)
    assert head["head_mask"].shape == (1, 15)
    assert head["noise"].shape == (1, 2, 3)
    np.testing.assert_allclose(head["state"], [[[0.0, 0.0]]])


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(head={"inputs": ["vl_embs", "attention_mask", "logits"]}),
        lambda d: d.update(head={"inputs": ["queries"]}),
        lambda d: d.update(head={"inputs": ["noise", "noise"]}),
        lambda d: d.update(
            head={"inputs": ["vl_embs", "attention_mask", "state", "noise"]},
            io={**d["io"], "state": {}},
            state={"keys": []},
        ),
    ],
)
def test_descriptor_rejects_unknown_head_inputs(
    tmp_path: Path,
    descriptor: dict,
    change: Callable[[dict], object],
) -> None:
    change(descriptor)
    artifact = _write_artifact(tmp_path / "artifact", descriptor)
    with pytest.raises(ValueError, match="head inputs"):
        load_openvino_descriptor(artifact)


@pytest.mark.parametrize("framework", ["QwenPI", "QwenOFT"])
def test_qwenpi_and_qwenoft_convert_in_the_shared_openvino_environment(
    tmp_path: Path,
    checkpoint: Path,
    backbone: Path,
    io: IoSpec,
    descriptor: dict,
    monkeypatch: pytest.MonkeyPatch,
    framework: str,
) -> None:
    (checkpoint.parents[1] / "config.yaml").write_text(f"framework:\n  name: {framework}\n")
    calls = _fake_export_worker({**descriptor, "policy": framework}, monkeypatch)

    output = openvino_package.write_openvino_package(
        checkpoint,
        tmp_path / "ov",
        backbone=backbone,
        io=io,
        unnorm_key="franka",
    )

    spec = environments.for_openvino_export(framework)
    assert spec.name == environments.QWENGR00T_OPENVINO.name
    assert calls[0][1]["handler"] == "starvla_openvino_export"
    artifact = output / openvino_package.OPENVINO_ARTIFACT
    assert json.loads((artifact / "package.json").read_text())["export_environment"] == spec.provenance()
    assert json.loads((output / "manifest.json").read_text())["policy"]["name"] == framework


def test_openvino_export_builds_from_the_overridden_config_and_records_it(
    tmp_path: Path,
    checkpoint: Path,
    backbone: Path,
    io: IoSpec,
    descriptor: dict,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    override = "framework.action_model.diffusion_model_cfg.use_canonical_forward=false"
    calls = _fake_export_worker(descriptor, monkeypatch)

    output = openvino_package.write_openvino_package(
        checkpoint,
        tmp_path / "ov",
        backbone=backbone,
        io=io,
        unnorm_key="franka",
        overrides=[override],
    )

    assert "use_canonical_forward: false" in calls[0][1]["staged_config"]
    artifact = output / openvino_package.OPENVINO_ARTIFACT
    assert load_openvino_descriptor(artifact)["config_overrides"] == [override]
    with pytest.raises(ValueError, match="would change"):
        openvino_package.write_openvino_package(
            checkpoint,
            tmp_path / "bad",
            backbone=backbone,
            io=io,
            unnorm_key="franka",
            overrides=["framework.name=QwenPI"],
        )
