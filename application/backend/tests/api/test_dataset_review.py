import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from api.dataset import get_dataset_review
from api.dependencies import get_dataset_service, get_runtime_session_registry
from main import app
from runtime_session.registry import RuntimeSessionRegistry
from schemas.dataset import Dataset
from services.dataset_review import get_kept_frame_ranges
from settings import Settings


def _record(root: Path, tasks: list[str], states: list[np.ndarray]) -> None:
    info = root / "meta/info.json"
    info.parent.mkdir(parents=True, exist_ok=True)
    info.write_text(
        json.dumps(
            {"fps": 10, "features": {k: {"dtype": "float32", "shape": [2]} for k in ("action", "observation.state")}}
        )
    )
    metadata = root / "meta/episodes/chunk-000/file-000.parquet"
    metadata.parent.mkdir(parents=True, exist_ok=True)
    lengths = [len(state) for state in states]
    pq.write_table(
        pa.table({"episode_index": list(range(len(states))), "tasks": [[t] for t in tasks], "length": lengths}),
        metadata,
    )
    data = root / "data/chunk-000/file-000.parquet"
    data.parent.mkdir(parents=True, exist_ok=True)
    # The moving joint is on a much smaller scale than the noisy encoder; the commanded action is stationary.
    noise = np.random.default_rng(42).normal(0, 0.1, size=sum(lengths))
    pq.write_table(
        pa.table(
            {
                "episode_index": np.repeat(np.arange(len(states)), lengths),
                "frame_index": np.concatenate([np.arange(n) for n in lengths]),
                "observation.state": np.column_stack((noise, np.concatenate(states))).tolist(),
                "action": np.zeros((sum(lengths), 2)).tolist(),
            }
        ),
        data,
    )


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    settings = Settings(STORAGE_DIR=str(tmp_path))
    for module in ("schemas.dataset", "services.dataset_review"):
        monkeypatch.setattr(f"{module}.get_settings", lambda: settings)
    dataset = Dataset(id=uuid4(), default_task="pick", project_id=uuid4(), environment_id=uuid4())
    app.dependency_overrides[get_dataset_service] = lambda: AsyncMock(get_dataset_by_id=AsyncMock(return_value=dataset))
    app.dependency_overrides[get_runtime_session_registry] = RuntimeSessionRegistry
    yield dataset
    app.dependency_overrides.clear()


@pytest.mark.parametrize("named", [False, True])
def test_flags_are_grouped_by_task_and_trims_keep_margins_and_interior_pauses(dataset, monkeypatch, named):
    root = Path(dataset.path)
    ramp = np.arange(30) * 0.001
    # Genuine gripper step in state, long intentional interior dwell, then a smaller second step.
    slow = np.repeat([0, 0.1, 0.101], [30, 40, 35])
    _record(root, ["pick"] * 4 + ["place"], [ramp, ramp, ramp, slow, slow])
    if named:
        info_path = root / "meta/info.json"
        info = json.loads(info_path.read_text())
        info["features"]["observation.state"]["names"] = ["shoulder.pos", "gripper.pos"]
        info_path.write_text(json.dumps(info))
    client = TestClient(app)
    url = f"/api/dataset/{dataset.id}/review"
    reviews = client.get(url).json()
    unusual = reviews[3]
    reasons = {r["message"]: r["frame"] for r in unusual["reasons"]}
    assert any("long" in k for k in reasons)
    joint = "gripper.pos (state)" if named else "observation.state[1]"
    assert any(f"{joint} jump:" in k and v == 30 for k, v in reasons.items())
    assert any("Leading idle" in k for k in reasons)
    assert any("Trailing idle" in k for k in reasons)
    assert any("Idle during" in k for k in reasons)
    assert 0 < unusual["suggested_range"]["start"] <= 27 < 73 <= unusual["suggested_range"]["end"] < 105
    assert all("Unusually" not in r["message"] for r in reviews[4]["reasons"])
    assert all(not r["reviewed"] and r["kept_range"] is None for r in reviews)
    assert not get_kept_frame_ranges(dataset)
    monkeypatch.setattr(pq, "read_table", lambda *a, **k: pytest.fail("re-scanned unchanged episodes"))
    assert client.get(url).json() == reviews


async def test_overlapping_review_requests_share_the_scan_after_navigation(dataset, monkeypatch):
    started, finish = asyncio.Event(), asyncio.Event()
    calls = 0

    async def scan(*_args):
        nonlocal calls
        calls += 1
        started.set()
        await finish.wait()
        return []

    monkeypatch.setattr(asyncio, "to_thread", scan)
    service = AsyncMock(get_dataset_by_id=AsyncMock(return_value=dataset))
    registry = RuntimeSessionRegistry()
    first = asyncio.create_task(get_dataset_review(dataset.id, service, registry))
    await started.wait()
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    second = asyncio.create_task(get_dataset_review(dataset.id, service, registry))
    finish.set()
    assert await second == []
    assert calls == 1


def test_review_persists_without_editing_source_and_null_means_reviewed_in_full(dataset):
    root = Path(dataset.path)
    _record(root, ["pick", "pick"], [np.zeros(60), np.arange(40)])
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    client = TestClient(app)
    url = f"/api/dataset/{dataset.id}"
    reviews = client.get(f"{url}/review").json()
    assert reviews[0]["reasons"] and reviews[0]["suggested_range"] is None  # never suggest an empty trim
    kept = {"start": 2, "end": 40}
    saved = client.put(f"{url}/episodes/1/review", json={"kept_range": kept})
    assert saved.status_code == 200 and saved.json()["kept_range"] == kept
    assert client.get(f"{url}/review").json()[1]["reviewed"]
    assert get_kept_frame_ranges(dataset) == {1: (2, 40)}
    saved = client.put(f"{url}/episodes/1/review", json={"kept_range": None}).json()
    assert saved["kept_range"] is None and saved["reviewed"]
    assert not get_kept_frame_ranges(dataset)
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("start,end", [(-1, 1), (2, 2), (3, 2), (0, 41), (0.5, 2), (True, 4)])
def test_invalid_kept_ranges_rejected(dataset, start, end):
    _record(Path(dataset.path), ["pick"], [np.zeros(40)])
    response = TestClient(app).put(
        f"/api/dataset/{dataset.id}/episodes/0/review", json={"kept_range": {"start": start, "end": end}}
    )
    assert response.status_code == 400
    assert not get_kept_frame_ranges(dataset)


def test_appends_and_task_edits_invalidate_signals_not_unchanged_decisions(dataset):
    root = Path(dataset.path)
    client = TestClient(app)
    url = f"/api/dataset/{dataset.id}"
    assert client.get(f"{url}/review").json() == []
    assert client.put(f"{url}/episodes/0/review", json={"kept_range": None}).status_code == 404
    initial = np.zeros(40)
    _record(root, ["pick"], [initial])
    assert client.put(f"{url}/episodes/0/review", json={"kept_range": {"start": 2, "end": 20}}).status_code == 200
    for tasks in (["pick", "pick"], ["place", "pick"]):
        _record(root, tasks, [initial, np.arange(30)])
        reviews = client.get(f"{url}/review").json()
        assert len(reviews) == 2 and reviews[0]["reviewed"] and not reviews[1]["reviewed"]
        assert get_kept_frame_ranges(dataset) == {0: (2, 20)}
    _record(root, ["place"], [np.arange(40)])
    assert not get_kept_frame_ranges(dataset)  # index and length match but the frames have changed


def test_real_task_edit_preserves_review_and_delete_invalidates_reindexed_episode(dataset):
    from tests.lerobot_datasets import record_dataset

    record_dataset(Path(dataset.path), ["pick", "pick", "pick"])
    client = TestClient(app)
    url = f"/api/dataset/{dataset.id}"
    kept = {"start": 1, "end": 3}
    assert client.put(f"{url}/episodes/0/review", json={"kept_range": kept}).status_code == 200
    assert client.patch(f"{url}/episodes/0", json={"task": "place"}).status_code == 200
    assert get_kept_frame_ranges(dataset) == {0: (1, 3)}
    assert client.request("DELETE", f"{url}/episodes", json=[0]).status_code == 200
    assert not get_kept_frame_ranges(dataset)
    remaining = client.get(f"{url}/review").json()
    assert [ep["episode_index"] for ep in remaining] == [0, 1]
    assert not any(ep["reviewed"] for ep in remaining)


def test_flags_non_finite_ignores_shared_task_waits_and_quantized_dither(dataset):
    root = Path(dataset.path)
    # Four peers share a 3 s interior wait (like waiting on a conveyor); a fifth waits 8 s.
    shared_wait = np.concatenate([np.linspace(0, 50, 15), np.full(30, 50.0), np.linspace(50, 100, 15)])
    long_wait = np.concatenate([np.linspace(0, 50, 15), np.full(80, 50.0), np.linspace(50, 100, 15)])
    # Leading idle with 1-tick quantized dither (0.02° on a 100° range) should still be flagged as leading idle.
    dither_lead = np.concatenate([np.tile([0.0, 0.02], 15), np.linspace(0, 100, 30)])
    bad_nan = shared_wait.copy()
    bad_nan[12] = np.nan
    _record(root, ["conveyor"] * 5 + ["dither", "broken"], [shared_wait] * 4 + [long_wait, dither_lead, bad_nan])

    reviews = TestClient(app).get(f"/api/dataset/{dataset.id}/review").json()
    for i in range(4):
        assert all("Idle during" not in r["message"] for r in reviews[i]["reasons"])
    assert any("Idle during" in r["message"] for r in reviews[4]["reasons"])
    assert any("Leading idle" in r["message"] for r in reviews[5]["reasons"])
    assert reviews[6]["reasons"] == [{"message": "Non-finite sensor or action value", "frame": 12}]
