from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from api.dependencies import get_robot_service, get_runtime_session_registry, get_simulation_manager
from main import app

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from uuid import UUID

    from runtime_session.registry import RuntimeSessionRegistry
    from schemas.robot import Robot

PROJECT_ID = uuid4()
ROBOT_ID = uuid4()


class _StubRobotService:
    async def update_robot(self, project_id: UUID, robot: Robot) -> Robot:
        assert project_id == PROJECT_ID
        return robot


class _NoSimulations:
    @asynccontextmanager
    async def updating_robot(self, project_id: UUID, robot_id: UUID) -> AsyncIterator[bool]:
        yield False


@pytest.fixture
def client(registry: RuntimeSessionRegistry) -> Iterator[TestClient]:
    app.dependency_overrides[get_runtime_session_registry] = lambda: registry
    app.dependency_overrides[get_robot_service] = _StubRobotService
    app.dependency_overrides[get_simulation_manager] = _NoSimulations
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def _save(client: TestClient, name: str) -> dict:
    body = {
        "id": str(ROBOT_ID),
        "name": name,
        "type": "SO101_Follower",
        "payload": {"connection_string": "", "serial_number": "A1"},
    }
    response = client.put(f"/api/projects/{PROJECT_ID}/robots/{ROBOT_ID}", json=body)
    assert response.status_code == 200
    return response.json()


def test_saving_a_robot_hands_it_to_the_session_that_uses_it(
    client: TestClient, registry: RuntimeSessionRegistry
) -> None:
    assert _save(client, "Free")["name"] == "Free"  # no session uses it: saved, and that is all

    session = AsyncMock()
    registry.claim_robots(session, {ROBOT_ID: "Follower"})
    _save(client, "In use")
    saved = session.apply_saved_robot.await_args.args[0]
    assert (saved.id, saved.name) == (ROBOT_ID, "In use")
