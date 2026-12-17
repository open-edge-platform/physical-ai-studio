"""A cleaned copy is standalone, frame-aligned across streams, and only registered after successful finalization."""

import shutil
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import uuid4

import numpy as np
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from lerobot.datasets.io_utils import load_episodes, load_info, load_tasks, write_info
from lerobot.datasets.lerobot_dataset import LeRobotDataset

from api.dependencies import get_dataset_service, get_runtime_session_registry
from internal_datasets.lerobot.video_encoding_settings import VideoEncodingSettings
from main import app
from runtime_session.dataset import editing
from runtime_session.registry import RuntimeSessionRegistry
from schemas import Dataset
from schemas.dataset_review import KeptFrameRange
from services.dataset_review import get_kept_frame_ranges, save_episode_review
from settings import Settings
from tests.lerobot_datasets import FEATURES


@pytest.fixture(scope="module")
def recorded(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("source") / "dataset"
    camera = FEATURES["observation.images.camera"]
    ds = LeRobotDataset.create(
        repo_id="source",
        root=path,
        features={**FEATURES, "observation.images.wrist": camera},
        robot_type="test",
        fps=10,
        **VideoEncodingSettings(
            vcodec="libsvtav1", streaming_encoding=False, encoder_threads=1
        ).to_lerobot_write_kwargs(),
    )
    for episode in range(2):
        for frame in range(4):
            value = episode * 4 + frame
            ds.add_frame(
                {
                    "action": np.full(2, value, dtype=np.float32),
                    "observation.state": np.full(2, -value, dtype=np.float32),
                    "observation.images.camera": np.full((32, 32, 3), value * 25, dtype=np.uint8),
                    "observation.images.wrist": np.full((32, 32, 3), 240 - value * 25, dtype=np.uint8),
                    "task": f"task {value}",
                }
            )
        ds.save_episode(parallel_encoding=False)
    ds.finalize()
    ds.meta.info.splits = {"train": "0:1", "val": "1:2"}
    write_info(ds.meta.info, path)
    return path


@pytest.fixture
def dataset(recorded, tmp_path, monkeypatch):
    settings = Settings(DATA_DIR=str(tmp_path / "data"), STORAGE_DIR=str(tmp_path / "storage"))
    monkeypatch.setattr("schemas.dataset.get_settings", lambda: settings)
    monkeypatch.setattr("services.dataset_review.get_settings", lambda: settings)
    dataset = Dataset(name="Source", default_task="pick", project_id=uuid4(), environment_id=uuid4())
    shutil.copytree(recorded, dataset.path)
    service = AsyncMock()
    service.get_dataset_by_id.return_value = dataset
    service.create_dataset.side_effect = lambda new: new
    service.has_active_training_job.return_value = False
    app.dependency_overrides[get_dataset_service] = lambda: service
    app.dependency_overrides[get_runtime_session_registry] = RuntimeSessionRegistry
    yield dataset, service
    app.dependency_overrides.clear()


def _url(source):
    return f"/api/dataset/{source.id}/cleaned-copy"


def test_copy_rebuilds_aligned_v3_dataset_and_leaves_source_untouched(dataset):
    source, service = dataset
    root = Path(source.path)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    save_episode_review(source, 1, KeptFrameRange(start=1, end=3))

    client = TestClient(app)
    response = client.post(_url(source))
    assert response.status_code == 201, response.text
    copy = Dataset.model_validate(response.json())
    assert copy.id != source.id and copy.name == f"{source.name} (cleaned)"
    assert copy.model_dump(exclude={"id", "name"}) == source.model_dump(exclude={"id", "name"})
    service.create_dataset.assert_awaited_once_with(copy)
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before

    service.get_dataset_by_id.return_value = copy
    assert [ep["length"] for ep in client.get(f"/api/dataset/{copy.id}/episodes").json()] == [4, 2]
    assert client.get(f"/api/dataset/{copy.id}/download").status_code == 200

    dest = Path(copy.path)
    info = load_info(dest)
    assert (info.total_episodes, info.total_frames, info.total_tasks, info.fps, info.robot_type) == (
        2,
        6,
        6,
        10,
        "test",
    )
    assert info.splits == {"train": "0:1", "val": "1:2"}
    episodes = load_episodes(dest)
    assert list(episodes["dataset_from_index"]) == [0, 4]
    assert list(episodes["dataset_to_index"]) == [4, 6]
    rows = pq.read_table(next((dest / "data").rglob("*.parquet"))).to_pylist()
    assert [r["index"] for r in rows] == list(range(6))
    assert [r["frame_index"] for r in rows] == [0, 1, 2, 3, 0, 1]
    assert [r["timestamp"] for r in rows] == pytest.approx([0, 0.1, 0.2, 0.3, 0, 0.1])
    tasks = load_tasks(dest)
    ds = LeRobotDataset(str(copy.id), root=dest, video_backend="pyav")
    expected = [0, 1, 2, 3, 5, 6]
    for i, value in enumerate(expected):
        frame = ds[i]
        assert frame["task"] == tasks.index[rows[i]["task_index"]] == f"task {value}"
        assert frame["action"].tolist() == [value] * 2
        assert frame["observation.state"].tolist() == [-value] * 2
        assert frame["observation.images.camera"].mean().item() * 255 == pytest.approx(value * 25, abs=6)
        assert frame["observation.images.wrist"].mean().item() * 255 == pytest.approx(240 - value * 25, abs=6)
    np.testing.assert_allclose(ds.meta.stats["action"]["mean"], [np.mean(expected)] * 2)


def test_copy_and_source_deletions_are_refused_while_busy(dataset):
    source, service = dataset
    client = TestClient(app)
    with editing(source.id):
        assert client.post(_url(source)).status_code == 409
        assert client.delete(f"/api/dataset/{source.id}?remove_files=true").status_code == 409
        assert client.request("DELETE", f"/api/dataset/{source.id}/episodes", json=[0]).status_code == 409
    service.create_dataset.assert_not_awaited()


def test_copy_removes_partial_output_on_failure(dataset):
    source, service = dataset
    root = Path(source.path)
    next((root / "videos").rglob("*.mp4")).unlink()
    assert TestClient(app).post(_url(source)).status_code == 409
    service.create_dataset.assert_not_awaited()
    assert list(root.parent.iterdir()) == [root]


def test_registration_failure_removes_finished_copy(dataset):
    source, service = dataset
    root = Path(source.path)
    service.create_dataset.side_effect = RuntimeError("Registration failed")
    assert TestClient(app, raise_server_exceptions=False).post(_url(source)).status_code == 500
    service.create_dataset.assert_awaited_once()
    assert list(root.parent.iterdir()) == [root]


@pytest.mark.parametrize("trim, lengths", [(None, [4, 4]), (KeptFrameRange(start=2, end=3), [1, 4])])
def test_copy_without_reviews_or_with_one_kept_frame(dataset, trim, lengths):
    source, _ = dataset
    if trim is not None:
        save_episode_review(source, 0, trim)
    response = TestClient(app).post(_url(source))
    assert response.status_code == 201, response.text
    copy = Dataset.model_validate(response.json())
    assert list(load_episodes(Path(copy.path))["length"]) == lengths


def test_replace_in_place_overwrites_source_and_clears_reviews(dataset):
    source, service = dataset
    root = Path(source.path)
    save_episode_review(source, 1, KeptFrameRange(start=1, end=3))

    response = TestClient(app).post(f"{_url(source)}?replace=true")
    assert response.status_code == 201, response.text
    updated = Dataset.model_validate(response.json())
    assert updated.id == source.id
    service.create_dataset.assert_not_awaited()
    assert list(load_episodes(root)["length"]) == [4, 2]
    assert not get_kept_frame_ranges(source)
    assert list(root.parent.iterdir()) == [root]


def test_replace_in_place_refused_while_training_job_is_active(dataset):
    source, service = dataset
    root = Path(source.path)
    save_episode_review(source, 1, KeptFrameRange(start=1, end=3))
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    service.has_active_training_job.return_value = True

    response = TestClient(app).post(f"{_url(source)}?replace=true")
    assert response.status_code == 409
    assert "training job" in response.json()["message"].lower()
    assert get_kept_frame_ranges(source) == {1: (1, 3)}
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
