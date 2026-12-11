"""Tests for offline dataset evaluation runner, quantization round-trip, and episode rendering."""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from physicalai.inference.adapters.pytorch import TorchAdapter
from physicalai.introspection import CapturedText, VisionMaps, probe_for, render_captured_frame
from physicalai.introspection import IntrospectionCapabilities as LibIntrospectionCapabilities
from physicalai.introspection import VisionMapOptions as LibVisionMapOptions

from runtime_session.store import ImageSpec
from schemas.dataset_evaluation import DatasetEvaluationRun
from schemas.runtime_session import VisionMapOptions
from services.dataset_evaluation_service import (
    DatasetEvaluationManager,
    _dataset_fingerprint,
    _dequantize_attention,
    _quantize_attention,
    _run_evaluation_worker,
    delete_model_evaluations,
)

if TYPE_CHECKING:
    from pathlib import Path


def _make_fake_dataset(root: Path, *, num_frames: int = 12, fps: int = 30) -> None:
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "videos" / "observation.images.overview" / "chunk-000").mkdir(parents=True)

    info = {
        "fps": fps,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.state": {"dtype": "float32", "shape": [2], "names": ["j0.pos", "j1.pos"]},
            "action": {"dtype": "float32", "shape": [2], "names": ["j0.pos", "j1.pos"]},
            "observation.images.overview": {"dtype": "video", "shape": [48, 64, 3]},
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")

    episodes_df = pd.DataFrame(
        [
            {
                "episode_index": 0,
                "length": num_frames,
                "tasks": ["put the CPU in the red box"],
                "data/chunk_index": 0,
                "data/file_index": 0,
                "videos/observation.images.overview/chunk_index": 0,
                "videos/observation.images.overview/file_index": 0,
                "videos/observation.images.overview/from_timestamp": 0.0,
                "videos/observation.images.overview/to_timestamp": num_frames / fps,
            }
        ]
    )
    episodes_df.to_parquet(root / "meta" / "episodes" / "chunk-000" / "file-000.parquet", index=False)

    rows = [
        {
            "episode_index": 0,
            "frame_index": i,
            "observation.state": [float(i), float(i) * 0.5],
            "action": [float(i) + 1.0, float(i) * 0.5 + 0.5],
            "task_index": 0,
        }
        for i in range(num_frames)
    ]
    pd.DataFrame(rows).to_parquet(root / "data" / "chunk-000" / "file-000.parquet", index=False)
    # Placeholder video file; tests stub _sample_video_frames.
    (root / "videos" / "observation.images.overview" / "chunk-000" / "file-000.mp4").write_bytes(b"")


def _make_fake_export(export_dir: Path) -> None:
    export_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": "policy_package",
        "policy": {"name": "pi05"},
        "model": {
            "input_features": [
                {"init_args": {"name": "state", "ftype": "STATE", "shape": [2], "dtype": "float32"}},
                {
                    "init_args": {
                        "name": "images.overview",
                        "ftype": "VISUAL",
                        "shape": [3, 48, 64],
                        "dtype": "float32",
                    }
                },
                {"init_args": {"name": "task", "ftype": "LANGUAGE", "shape": [], "dtype": "string"}},
            ],
            "output_features": [
                {"init_args": {"name": "action", "ftype": "ACTION", "shape": [4, 2], "dtype": "float32"}}
            ],
        },
    }
    (export_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_quantize_and_dequantize_attention_preserves_structure() -> None:
    rng = np.random.default_rng(42)
    raw = rng.random((3, 2, 4, 24)).astype(np.float32)
    quant, scales = _quantize_attention(raw)
    assert quant.dtype == np.uint8
    assert scales.dtype == np.float16
    restored = np.stack([_dequantize_attention(quant[i], scales[i]) for i in range(3)], axis=0)
    np.testing.assert_allclose(restored, raw, atol=0.01)


def test_capture_and_render_captured_frame_matches_live_drain() -> None:
    class _Tok:
        all_special_ids = [0]
        vocab = {0: "<bos>", 1: "▁Task", 2: ":", 3: "▁pick", 4: "▁cube"}

        def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
            return [self.vocab.get(i, "") for i in ids]

        def decode(self, ids: list[int]) -> str:
            return "".join(self.convert_ids_to_tokens(ids)).replace("▁", " ")

    def _populate(maps: VisionMaps) -> None:
        maps.outputs.append(np.ones((1, 16, 8), dtype=np.float32))
        w = np.full((2, 2, 21), 0.01, dtype=np.float32)
        w[1, 0, 5] = 0.45
        w[1, 0, 6] = 0.35
        w[1, 0, 19] = 0.25
        w[1, 0, 20] = 0.65
        maps.attention = {0: w[0][np.newaxis], 1: w[1][np.newaxis]}
        maps.data.text = CapturedText(
            raw_text="Task: pick cube",
            token_ids=[0, 1, 2, 3, 4],
            mask=[True] * 5,
            tokenizer=_Tok(),
        )

    cams = {"overview": ImageSpec(height=40, width=40)}
    opts = LibVisionMapOptions(source="attention", layers=[1, 1], head=0, include_self=False)

    live_maps = VisionMaps(probe=probe_for("pi05"))
    _populate(live_maps)
    live_snap = live_maps.drain(cams, opts)

    offline_maps = VisionMaps(probe=probe_for("pi05"))
    _populate(offline_maps)
    captured = offline_maps.capture(cams)
    offline_snap = render_captured_frame(captured, cams, opts)

    assert offline_snap.vision_maps == live_snap.vision_maps
    assert offline_snap.modality_shares == live_snap.modality_shares
    assert offline_snap.token_attention == live_snap.token_attention


def test_worker_evaluates_episode_and_manager_renders_with_different_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_root = tmp_path / "cache"
    monkeypatch.setattr(
        "services.dataset_evaluation_service.get_settings",
        lambda: type("S", (), {"cache_dir": cache_root, "datasets_dir": tmp_path})(),
    )

    dataset_id = uuid4()
    dataset_dir = tmp_path / str(dataset_id)
    _make_fake_dataset(dataset_dir, num_frames=12, fps=30)
    snapshot_dir = tmp_path / "training-snapshot"
    (snapshot_dir / "meta").mkdir(parents=True)
    (snapshot_dir / "meta" / "info.json").write_text(
        json.dumps({"features": {name: {"names": ["j1.pos", "j0.pos"]} for name in ("observation.state", "action")}}),
        encoding="utf-8",
    )
    export_dir = tmp_path / "export"
    _make_fake_export(export_dir)

    model_id = uuid4()
    run_id = uuid4()
    run_dir = cache_root / "evaluations" / str(model_id) / str(run_id)
    run_dir.mkdir(parents=True)

    run = DatasetEvaluationRun(
        id=run_id,
        model_id=model_id,
        project_id=uuid4(),
        dataset_id=dataset_id,
        dataset_name="Test DS",
        model_name="Test Pi0.5",
        policy="pi05",
        backend="openvino",
        device="CPU",
        frame_stride=4,
        episode_indices=[0],
        status="pending",
        created_at=datetime.now(UTC),
        dataset_fingerprint=_dataset_fingerprint(dataset_dir),
    )
    (run_dir / "meta.json").write_text(run.model_dump_json(), encoding="utf-8")

    fake_vision = VisionMaps(probe=probe_for("pi05"))
    fake_adapter = TorchAdapter()
    fake_adapter._policy = object()  # type: ignore[assignment]

    class _FakeModel:
        adapter = fake_adapter

        def reset(self) -> None:
            pass

        def predict_action_chunk(self, obs: dict) -> np.ndarray:
            state = obs["state"][0]
            # In training order, ground truth is state + [0.5, 1.0].
            fake_vision.outputs.append(np.ones((1, 16, 4), dtype=np.float32))
            w = np.full((2, 2, 20), 0.01, dtype=np.float32)
            # Layer 0 head 0 focuses on (0, 0); Layer 1 head 1 focuses on (2, 2).
            w[0, 0, 0] = 0.6
            w[1, 1, 10] = 0.7
            w[1, 1, 17] = 0.4
            fake_vision.attention = {0: w[0][np.newaxis], 1: w[1][np.newaxis]}
            return np.stack([state + np.array([1.5, 0.75], dtype=np.float32) for _ in range(4)], axis=0)

    def _fake_decode(
        _path: Path, _start: float, _fps: int, indices: list[int], *, cancel_event: object = None
    ) -> dict[int, np.ndarray]:
        _ = cancel_event
        return {idx: np.zeros((48, 64, 3), dtype=np.uint8) for idx in indices}

    caps = LibIntrospectionCapabilities(
        sources=["attention", "activation"],
        num_layers=2,
        num_heads=2,
        default_layers=[0, 1],
        supports_modality=True,
        supports_tokens=False,
    )

    with (
        patch("physicalai.inference.InferenceModel", return_value=_FakeModel()),
        patch("physicalai.introspection.capabilities_of", return_value=caps),
        patch("physicalai.introspection.attach", return_value=fake_vision),
        patch("services.dataset_evaluation_service._sample_video_frames", side_effect=_fake_decode),
        patch("services.dataset_evaluation_service._ATTENTION_CHUNK_FRAMES", 2),
    ):
        _run_evaluation_worker(
            str(run_dir),
            str(export_dir),
            str(dataset_dir),
            threading.Event(),
            str(snapshot_dir),  # type: ignore[arg-type]
        )

    manager = DatasetEvaluationManager()
    saved = manager.get_run(model_id, run_id)
    assert saved.status == "completed"
    assert saved.frames_done == 4  # indices 0, 4, 8, 11 (last frame appended)
    assert len(saved.episodes) == 1
    assert saved.episodes[0].mae == pytest.approx(0.625, abs=1e-4)
    # 4 frames flushed with chunk size 2 must produce 2 bounded chunk files.
    assert len(list((run_dir / "episodes").glob("episode_0_chunk_*.npz"))) == 2

    # Gallery-only render loads only the chunk containing frame 8.
    gallery_only = manager.render_episode(
        model_id,
        run_id,
        0,
        VisionMapOptions(source="attention", layers=[1, 1], head=1, include_head_gallery=True),
        gallery_frame_index=8,
        gallery_only=True,
    )
    assert set(gallery_only.attention.keys()) == {8}
    assert gallery_only.attention[8].head_gallery

    # Render episode with layer 1 head 1 and gallery on frame 4.
    detail = manager.render_episode(
        model_id,
        run_id,
        0,
        VisionMapOptions(source="attention", layers=[1, 1], head=1, include_head_gallery=True),
        gallery_frame_index=4,
    )
    assert detail.action_keys == ["j1.pos", "j0.pos"]
    assert detail.frames[1].step0_action == [3.5, 4.75]
    assert [f.frame_index for f in detail.frames] == [0, 4, 8, 11]
    assert set(detail.attention.keys()) == {0, 4, 8, 11}
    assert detail.attention[4].head_gallery
    assert not detail.attention[0].head_gallery

    # Re-render with activation source (no re-inference needed).
    act_detail = manager.render_episode(
        model_id,
        run_id,
        0,
        VisionMapOptions(source="activation"),
    )
    assert set(act_detail.attention.keys()) == {0, 4, 8, 11}
    assert "overview" in act_detail.attention[0].vision_maps

    with (dataset_dir / "meta" / "info.json").open("a", encoding="utf-8") as metadata:
        metadata.write("\n")
    stale = manager.render_episode(model_id, run_id, 0, VisionMapOptions())
    assert stale.dataset_stale
    assert not stale.frames
    assert not stale.attention

    # Cleanup helper deletes everything for the model.
    delete_model_evaluations(model_id)
    assert manager.list_runs(model_id) == []


def test_start_run_rejects_concurrent_runs_and_frame_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from schemas.dataset_evaluation import CreateDatasetEvaluationRequest
    from services.dataset_evaluation_service import MAX_EVALUATED_FRAMES_PER_RUN

    monkeypatch.setattr("services.dataset_evaluation_service.evaluations_root", lambda mid=None: tmp_path / str(mid))

    dataset_dir = tmp_path / "dataset"
    _make_fake_dataset(dataset_dir, num_frames=MAX_EVALUATED_FRAMES_PER_RUN + 5)

    export_dir = tmp_path / "model" / "exports" / "openvino" / "int8"
    export_dir.mkdir(parents=True)
    (export_dir / "manifest.json").write_text(json.dumps({"model": {"input_features": []}}), encoding="utf-8")

    model_id = uuid4()
    fake_model = SimpleNamespace(
        id=model_id,
        project_id=uuid4(),
        dataset_id=None,
        name="Pi0.5",
        policy="pi05",
        path=str(tmp_path / "model"),
        available_backends=["openvino"],
        export_packages=lambda: {("openvino", "int8"): export_dir},
    )
    fake_dataset = SimpleNamespace(id=uuid4(), name="demo", path=str(dataset_dir))

    manager = DatasetEvaluationManager()
    with pytest.raises(ValueError, match="exceeding"):
        manager.start_run(
            model=fake_model,  # type: ignore[arg-type]
            dataset=fake_dataset,  # type: ignore[arg-type]
            request=CreateDatasetEvaluationRequest(
                dataset_id=fake_dataset.id,
                episode_indices=[0],
                frame_stride=1,
                backend="openvino",
                device="cpu",
                variant="int8",
            ),
        )

    # Simulate an active process and verify a second start_run is rejected with RuntimeError (409).
    alive_proc = SimpleNamespace(is_alive=lambda: True)
    manager._active[uuid4()] = (model_id, alive_proc, threading.Event())  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="already running"):
        manager.start_run(
            model=fake_model,  # type: ignore[arg-type]
            dataset=fake_dataset,  # type: ignore[arg-type]
            request=CreateDatasetEvaluationRequest(
                dataset_id=fake_dataset.id,
                episode_indices=[0],
                frame_stride=100,
                backend="openvino",
                device="cpu",
                variant="int8",
            ),
        )

    # While a model is being deleted, start_run must be rejected even with no active worker.
    manager._active.clear()
    manager._deleting_models.add(model_id)
    with pytest.raises(RuntimeError, match="being deleted"):
        manager.start_run(
            model=fake_model,  # type: ignore[arg-type]
            dataset=fake_dataset,  # type: ignore[arg-type]
            request=CreateDatasetEvaluationRequest(
                dataset_id=fake_dataset.id,
                episode_indices=[0],
                frame_stride=100,
                backend="openvino",
                device="cpu",
                variant="int8",
            ),
        )
    manager._deleting_models.discard(model_id)


def test_path_traversal_joint_alignment_per_frame_tasks_and_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from exceptions import ResourceNotFoundError
    from services.dataset_evaluation_service import _align_vector_names, _read_episode_rows, _resolve_under_root

    # Path traversal is rejected.
    with pytest.raises(ValueError, match="escapes dataset root"):
        _resolve_under_root(tmp_path, "../../etc/passwd")

    # Reordered joints are reindexed; incompatible names raise.
    vec = np.array([[10.0, 20.0]], dtype=np.float32)
    aligned, names = _align_vector_names(vec, ["j1", "j0"], ["j0", "j1"], kind="action")
    assert names == ["j0", "j1"]
    assert aligned.tolist() == [[20.0, 10.0]]
    with pytest.raises(ValueError, match="do not match"):
        _align_vector_names(vec, ["j0", "j2"], ["j0", "j1"], kind="action")
    with pytest.raises(ValueError, match="training schema"):
        _align_vector_names(vec, [], ["j0", "j1"], kind="action")

    # Per-frame task resolution from tasks.parquet + ignoring unused image-typed features.
    ds = tmp_path / "ds_multi_task"
    _make_fake_dataset(ds, num_frames=4, fps=30)
    info = json.loads((ds / "meta" / "info.json").read_text(encoding="utf-8"))
    info["features"]["observation.images.unused_parquet"] = {"dtype": "image", "shape": [48, 64, 3]}
    (ds / "meta" / "info.json").write_text(json.dumps(info), encoding="utf-8")
    pd.DataFrame({"task_index": [0, 1]}, index=["pick red", "place blue"]).to_parquet(ds / "meta" / "tasks.parquet")
    data_file = ds / "data" / "chunk-000" / "file-000.parquet"
    df = pd.read_parquet(data_file)
    df["task_index"] = [0, 0, 1, 1]
    df.to_parquet(data_file, index=False)

    _states, _actions, _tasks, frame_tasks, videos, image_only, _fps, _ak, _sk = _read_episode_rows(ds, 0)
    assert frame_tasks == ["pick red", "pick red", "place blue", "place blue"]
    assert "overview" in videos
    assert "unused_parquet" not in videos
    assert "unused_parquet" in image_only

    # delete_run validates model ownership before touching _active.
    monkeypatch.setattr("services.dataset_evaluation_service.evaluations_root", lambda mid=None: tmp_path / str(mid))
    manager = DatasetEvaluationManager()
    owner_model = uuid4()
    other_model = uuid4()
    active_run = uuid4()
    cancel_ev = threading.Event()
    manager._active[active_run] = (owner_model, SimpleNamespace(is_alive=lambda: True), cancel_ev)  # type: ignore[assignment]
    with pytest.raises(ResourceNotFoundError):
        manager.delete_run(other_model, active_run)
    assert not cancel_ev.is_set()
    assert active_run in manager._active


def test_load_run_file_rechecks_metadata_and_worker_clears_sources_on_attach_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_root = tmp_path / "cache"
    monkeypatch.setattr(
        "services.dataset_evaluation_service.get_settings",
        lambda: type("S", (), {"cache_dir": cache_root, "datasets_dir": tmp_path})(),
    )

    # Race check: _load_run_file re-reads metadata after seeing worker exit and preserves completed status.
    model_id = uuid4()
    run_id = uuid4()
    run_dir = cache_root / "evaluations" / str(model_id) / str(run_id)
    run_dir.mkdir(parents=True)
    meta_path = run_dir / "meta.json"
    base_run = DatasetEvaluationRun(
        id=run_id,
        model_id=model_id,
        project_id=uuid4(),
        dataset_id=uuid4(),
        dataset_name="DS",
        model_name="M",
        policy="pi05",
        backend="openvino",
        device="CPU",
        frame_stride=10,
        episode_indices=[0],
        status="running",
        created_at=datetime.now(UTC),
    )
    meta_path.write_text(base_run.model_dump_json(), encoding="utf-8")

    class _JustFinishedProc:
        def is_alive(self) -> bool:
            completed = base_run.model_copy(update={"status": "completed", "progress": 1.0})
            meta_path.write_text(completed.model_dump_json(), encoding="utf-8")
            return False

    manager = DatasetEvaluationManager()
    manager._active[run_id] = (model_id, _JustFinishedProc(), threading.Event())  # type: ignore[assignment]
    loaded = manager.get_run(model_id, run_id)
    assert loaded.status == "completed"

    # Worker clears advertised sources when attach() returns None, and validates dimensions before loading the model.
    dataset_dir = tmp_path / "dataset"
    _make_fake_dataset(dataset_dir, num_frames=4, fps=30)
    export_dir = tmp_path / "export"
    _make_fake_export(export_dir)
    # Wrong state dim -> fails BEFORE InferenceModel is ever instantiated.
    manifest = json.loads((export_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["model"]["input_features"][0]["init_args"]["shape"] = [99]
    (export_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    bad_run_id = uuid4()
    bad_dir = cache_root / "evaluations" / str(model_id) / str(bad_run_id)
    bad_dir.mkdir(parents=True)
    (bad_dir / "meta.json").write_text(
        base_run.model_copy(update={"id": bad_run_id, "status": "pending"}).model_dump_json(),
        encoding="utf-8",
    )
    with patch("physicalai.inference.InferenceModel", side_effect=AssertionError("should not load")) as mock_load:
        _run_evaluation_worker(str(bad_dir), str(export_dir), str(dataset_dir), threading.Event())  # type: ignore[arg-type]
        mock_load.assert_not_called()
    assert manager.get_run(model_id, bad_run_id).status == "failed"

    # Restore valid state dim and verify attach() -> None clears advertised introspection sources.
    manifest["model"]["input_features"][0]["init_args"]["shape"] = [2]
    (export_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    no_tap_run_id = uuid4()
    no_tap_dir = cache_root / "evaluations" / str(model_id) / str(no_tap_run_id)
    no_tap_dir.mkdir(parents=True)
    (no_tap_dir / "meta.json").write_text(
        base_run.model_copy(update={"id": no_tap_run_id, "status": "pending"}).model_dump_json(),
        encoding="utf-8",
    )

    fake_adapter = TorchAdapter()
    fake_adapter._policy = object()  # type: ignore[assignment]

    class _SimpleModel:
        adapter = fake_adapter

        def reset(self) -> None:
            pass

        def predict_action_chunk(self, obs: dict) -> np.ndarray:
            return np.zeros((4, 2), dtype=np.float32)

    caps = LibIntrospectionCapabilities(sources=["attention"], num_layers=2, num_heads=2, supports_modality=True)
    with (
        patch("physicalai.inference.InferenceModel", return_value=_SimpleModel()),
        patch("physicalai.introspection.capabilities_of", return_value=caps),
        patch("physicalai.introspection.attach", return_value=None),
        patch(
            "services.dataset_evaluation_service._sample_video_frames",
            side_effect=lambda _p, _s, _f, idxs, cancel_event=None: {
                i: np.zeros((48, 64, 3), dtype=np.uint8) for i in idxs
            },
        ),
    ):
        _run_evaluation_worker(str(no_tap_dir), str(export_dir), str(dataset_dir), threading.Event())  # type: ignore[arg-type]
    finished = manager.get_run(model_id, no_tap_run_id)
    assert finished.status == "completed"
    assert finished.introspection.sources == []
    assert finished.introspection.supports_modality is False
