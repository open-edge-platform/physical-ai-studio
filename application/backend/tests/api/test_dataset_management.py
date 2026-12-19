from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from api.dependencies import get_dataset_service
from main import app
from schemas import Dataset


class _StubDatasetService:
    """Minimal stub for DatasetService covering the endpoints under test."""

    def __init__(self, dataset: Dataset) -> None:
        self._dataset = dataset
        # Capture call arguments for assertion
        self.update_dataset_calls: list[dict] = []
        self.delete_dataset_calls: list[dict] = []

    async def update_dataset(self, dataset_id: UUID, name: str, *, default_task: str | None = None) -> Dataset:
        self.update_dataset_calls.append({"dataset_id": dataset_id, "name": name, "default_task": default_task})
        return self._dataset.model_copy(
            update={"name": name, "default_task": self._dataset.default_task if default_task is None else default_task}
        )

    async def delete_dataset(self, dataset_id: UUID, remove_files: bool) -> None:
        self.delete_dataset_calls.append({"dataset_id": dataset_id, "remove_files": remove_files})


def _make_dataset() -> Dataset:
    return Dataset(
        id=uuid4(),
        name="Original Name",
        default_task="Pick and place",
        project_id=uuid4(),
    )


# ---------------------------------------------------------------------------
# PUT /api/dataset/{dataset_id}
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fields", "expected_task", "service_task"),
    [
        ({}, "Pick and place", None),
        ({"default_task": "  Sort blocks  "}, "Sort blocks", "Sort blocks"),
        ({"default_task": ""}, "", ""),
    ],
)
def test_update_dataset_returns_200_with_updated_payload(
    fields: dict[str, str], expected_task: str, service_task: str | None
) -> None:
    dataset = _make_dataset()
    stub = _StubDatasetService(dataset)
    app.dependency_overrides[get_dataset_service] = lambda: stub

    try:
        client = TestClient(app)
        response = client.put(
            f"/api/dataset/{dataset.id}",
            json={"name": " New Name ", **fields},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "New Name"
    assert body["default_task"] == expected_task
    assert body["id"] == str(dataset.id)

    assert stub.update_dataset_calls == [{"dataset_id": dataset.id, "name": "New Name", "default_task": service_task}]


# ---------------------------------------------------------------------------
# DELETE /api/dataset/{dataset_id}
# ---------------------------------------------------------------------------


def test_delete_dataset_returns_204_by_default() -> None:
    dataset = _make_dataset()
    stub = _StubDatasetService(dataset)
    app.dependency_overrides[get_dataset_service] = lambda: stub

    try:
        client = TestClient(app)
        response = client.delete(f"/api/dataset/{dataset.id}")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 204

    # Check that we don't remove files by default
    assert len(stub.delete_dataset_calls) == 1
    call = stub.delete_dataset_calls[0]
    assert call["dataset_id"] == dataset.id
    assert call["remove_files"] is False


def test_delete_dataset_returns_204_with_remove_files_query() -> None:
    dataset = _make_dataset()
    stub = _StubDatasetService(dataset)
    app.dependency_overrides[get_dataset_service] = lambda: stub

    try:
        client = TestClient(app)
        response = client.delete(f"/api/dataset/{dataset.id}?remove_files=true")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 204

    # Check how we called the datasert service
    assert len(stub.delete_dataset_calls) == 1
    call = stub.delete_dataset_calls[0]
    assert call["dataset_id"] == dataset.id
    assert call["remove_files"] is True
