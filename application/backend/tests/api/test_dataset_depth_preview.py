"""The episode depth-preview endpoint serves a colorized, browser-playable video of one depth stream."""

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from api.dependencies import get_dataset_service, get_depth_preview_service
from internal_datasets.lerobot.depth_preview import DepthPreviewRequest
from internal_datasets.lerobot.lerobot_dataset import InternalLeRobotDataset
from main import app

DEPTH_KEY = "observation.images.top_depth"


class _StubDatasetService:
    async def get_dataset_by_id(self, dataset_id):
        return MagicMock()


@pytest.fixture
def preview_service() -> Iterator[MagicMock]:
    service = MagicMock()
    app.dependency_overrides[get_dataset_service] = _StubDatasetService
    app.dependency_overrides[get_depth_preview_service] = lambda: service
    yield service
    app.dependency_overrides.clear()


def _internal_dataset(request: DepthPreviewRequest | None) -> MagicMock:
    dataset = MagicMock(spec=InternalLeRobotDataset)
    dataset.get_depth_preview_request.return_value = request
    return dataset


def _url(episode: int = 0) -> str:
    return f"/api/dataset/{uuid4()}/episodes/{episode}/depth-preview?video_key={DEPTH_KEY}"


@pytest.mark.parametrize(("suffix", "media_type"), [(".webm", "video/webm"), (".mp4", "video/mp4")])
def test_the_preview_is_served_as_video(
    preview_service: MagicMock, tmp_path: Path, suffix: str, media_type: str
) -> None:
    preview = tmp_path / f"preview{suffix}"
    preview.write_bytes(b"\x1a\x45\xdf\xa3")
    preview_service.preview_path.return_value = preview
    request = DepthPreviewRequest(tmp_path / "file-000.mp4", start=0.5, end=1.0, fps=30)
    dataset = _internal_dataset(request)

    with patch("api.dataset.get_internal_read_dataset", return_value=dataset):
        response = TestClient(app).get(_url(episode=3))

    assert response.status_code == 200
    assert response.headers["content-type"] == media_type
    assert "no-cache" in response.headers["cache-control"]
    assert response.content == b"\x1a\x45\xdf\xa3"
    dataset.get_depth_preview_request.assert_called_once_with(3, DEPTH_KEY)
    preview_service.preview_path.assert_called_once_with(request)


def test_an_episode_without_that_depth_video_is_not_found(preview_service: MagicMock) -> None:
    with patch("api.dataset.get_internal_read_dataset", return_value=_internal_dataset(None)):
        response = TestClient(app).get(_url())

    assert response.status_code == 404
    preview_service.preview_path.assert_not_called()


def test_a_dataset_that_is_not_lerobot_is_not_found(preview_service: MagicMock) -> None:
    with patch("api.dataset.get_internal_read_dataset", return_value=object()):
        response = TestClient(app).get(_url())

    assert response.status_code == 404


def test_a_preview_that_cannot_be_rendered_is_unprocessable(preview_service: MagicMock, tmp_path: Path) -> None:
    preview_service.preview_path.side_effect = RuntimeError("No browser-playable video encoder")
    request = DepthPreviewRequest(tmp_path / "file-000.mp4", start=0.0, end=1.0, fps=30)

    with patch("api.dataset.get_internal_read_dataset", return_value=_internal_dataset(request)):
        response = TestClient(app).get(_url())

    assert response.status_code == 422
    assert "No browser-playable video encoder" in response.json()["detail"]


def test_the_video_key_is_required(preview_service: MagicMock) -> None:
    response = TestClient(app).get(f"/api/dataset/{uuid4()}/episodes/0/depth-preview")

    # Studio reports request validation errors as 400.
    assert response.status_code == 400
    preview_service.preview_path.assert_not_called()
