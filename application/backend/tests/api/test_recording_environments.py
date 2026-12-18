from collections.abc import AsyncIterator
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from db.engine import get_async_db_session
from db.schema import Base, DatasetDB, ProjectDB, ProjectEnvironmentDB
from main import app


@pytest.mark.asyncio
async def test_recording_environment_associations_are_unique_and_project_scoped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    sessions = async_sessionmaker(engine)
    project_id, other_project_id, dataset_id, environment_id, other_environment_id = (str(uuid4()) for _ in range(5))

    async def session_override() -> AsyncIterator[AsyncSession]:
        async with sessions() as session:
            yield session

    monkeypatch.setitem(app.dependency_overrides, get_async_db_session, session_override)
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with sessions.begin() as session:
            session.add_all([ProjectDB(id=project_id, name="Project"), ProjectDB(id=other_project_id, name="Other")])
            session.add(DatasetDB(id=dataset_id, project_id=project_id, name="Dataset", path="/dataset"))
            session.add_all(
                [
                    ProjectEnvironmentDB(id=environment_id, project_id=project_id, name="Rig"),
                    ProjectEnvironmentDB(id=other_environment_id, project_id=other_project_id, name="Other rig"),
                ]
            )

        path = f"/api/dataset/{dataset_id}/recording-environments"
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            assert (await client.get(path)).json() == []
            assert (await client.post(path, json={"environment_id": other_environment_id})).status_code == 404
            payload = {
                "environment_id": environment_id,
                "camera_mappings": [
                    {"dataset_camera_key": "observation.images.front", "environment_camera_id": str(uuid4())}
                ],
            }
            created = await client.post(path, json=payload)
            assert created.status_code == 201
            assert created.json() == {"id": created.json()["id"], "dataset_id": dataset_id, **payload}
            assert (await client.post(path, json=payload)).status_code == 409
            assert (await client.get(path)).json() == [created.json()]
    finally:
        await engine.dispose()
