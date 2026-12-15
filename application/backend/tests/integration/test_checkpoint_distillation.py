# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import multiprocessing as mp
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from api.dependencies import get_runtime_session_registry
from db.engine import get_async_db_session
from db.schema import Base, DatasetDB, ProjectDB, ProjectEnvironmentDB
from main import app
from repositories import SnapshotRepository
from runtime_session.registry import RuntimeSessionRegistry
from schemas import Model, Snapshot
from schemas.base_job import JobStatus
from schemas.job import LocalTrainJobPayload, TrainJob
from services.job_service import JobService
from services.model_metrics_service import ModelMetricsService
from services.model_service import ModelService
from services.training_service import TrainingService
from training.manifest import TrainingCheckpointEntry, TrainingManifest, load_training_manifest, write_training_manifest
from workers.training_worker import TrainingWorker

pytestmark = pytest.mark.anyio


@pytest.fixture
async def run(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)

    async def dependency():
        async with sessions() as session:
            yield session

    monkeypatch.setitem(app.dependency_overrides, get_async_db_session, dependency)
    monkeypatch.setitem(app.dependency_overrides, get_runtime_session_registry, RuntimeSessionRegistry)
    monkeypatch.setattr("workers.training_worker.get_async_db_session_ctx", asynccontextmanager(dependency))
    monkeypatch.setattr("workers.training_worker.get_settings", lambda: SimpleNamespace(cache_dir=tmp_path / "cache"))
    monkeypatch.setattr("services.training_targets.local.available_policy_classes", lambda: {"smolvla": None})
    monkeypatch.setattr("training.policy_catalog.is_local_policy_available", lambda _: True)
    root = tmp_path / "model"
    snapshot = Snapshot(dataset_id=uuid4(), path=str(tmp_path / "snapshot"))
    Path(snapshot.path).mkdir()
    project = uuid4()
    job = TrainJob(
        project_id=project,
        status=JobStatus.COMPLETED,
        payload=LocalTrainJobPayload(
            project_id=project,
            dataset_id=snapshot.dataset_id,
            policy="smolvla",
            model_name="test",
            batch_size=3,
        ),
    )
    model = Model(
        name="test",
        project_id=project,
        path=str(root),
        dataset_id=snapshot.dataset_id,
        snapshot_id=snapshot.id,
        train_job_id=job.id,
        policy="smolvla",
        properties={},
    )
    entries = []
    for name in ("step-10", "step-20"):
        directory = root / "checkpoints" / name
        directory.mkdir(parents=True)
        (directory / "model.ckpt").write_text(name)
        entries.append(TrainingCheckpointEntry(id=name, label=name, created_at=datetime.now(UTC)))
    write_training_manifest(root, TrainingManifest(default_checkpoint_id="step-20", checkpoints=entries))
    async with sessions() as session:
        session.add(ProjectDB(id=str(project), name="test"))
        environment = str(uuid4())
        session.add(ProjectEnvironmentDB(id=environment, project_id=str(project), name="Test rig"))
        session.add(
            DatasetDB(
                id=str(snapshot.dataset_id),
                project_id=str(project),
                environment_id=environment,
                name="Dataset",
                path=str(tmp_path / "dataset"),
            )
        )
        await SnapshotRepository(session).save(snapshot)
        await JobService(session).create_job(job)
        await ModelService(session).create_model(model)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield SimpleNamespace(
            client=client,
            sessions=sessions,
            model=model,
            root=root,
            snapshot=snapshot,
            url=f"/api/models/{model.id}/checkpoints/step-10",
        )
    await engine.dispose()


@pytest.mark.parametrize("outcome", ["completed", "canceled", "failed"])
async def test_distill_selected_milestone(run, monkeypatch, outcome):
    response = await run.client.post(f"{run.url}/distill", json={"epochs": 2})
    assert response.status_code == 202, response.text
    job_id = UUID(response.json()["id"])
    assert (await run.client.delete(run.url)).status_code == 409
    assert (await run.client.delete(f"/api/models/{run.model.id}")).status_code == 409
    assert (await run.client.post(f"{run.url}/distill", json={"epochs": 1})).status_code == 409
    cancel = mp.Event()

    def train(spec, *, dataset_root, cache_dir, **kwargs):
        assert dataset_root == run.snapshot.path
        assert spec.batch_size == 3 and spec.max_epochs == 2
        assert spec.run_options.distill_only
        assert spec.run_options.resume_from == run.root / "checkpoints/step-10/model.ckpt"
        (cache_dir / "version_0").mkdir(parents=True)
        (cache_dir / "version_0/metrics.csv").write_text("step,loss\n1,0.5\n")
        (cache_dir / "model.ckpt").write_text("distilled")
        if outcome == "canceled":
            cancel.set()
        elif outcome == "failed":
            raise RuntimeError("fit failed")

    monkeypatch.setattr("training.run_training_job", train)
    await TrainingWorker(job_id, mp.Event(), cancel, Queue()).run_loop()
    async with run.sessions() as session:
        job = await JobService(session).get_job_by_id(job_id)
        assert job.status == outcome, job.message
        assert len(await ModelService(session).get_model_list()) == 1
    manifest = load_training_manifest(run.root)
    assert manifest and manifest.default_checkpoint_id == "step-20"
    assert (run.root / "checkpoints/step-10/model.ckpt").read_text() == "step-10"
    if outcome != "completed":
        assert len(manifest.checkpoints) == 2
        return
    child = manifest.checkpoints[-1]
    assert child.method == "snapflow" and child.parent_checkpoint_id == "step-10"
    assert child.distillation_job_id == job_id
    async with run.sessions() as session:
        jobs = JobService(session)
        orphan = await jobs.update_job_status(job_id, JobStatus.RUNNING)
        assert (await TrainingService.recover_orphan_job(orphan, jobs)).status == JobStatus.COMPLETED
    assert child.resolve(run.root).weights.read_text() == "distilled"
    metrics = await ModelMetricsService.get_model_metrics_path(run.model, checkpoint_id=child.id)
    assert "1,0.5" in metrics.read_text()
    detail = (await run.client.get(f"/api/models/{run.model.id}")).json()
    assert {c["id"] for c in detail["checkpoints"] if c["can_distill"]} == {"step-10", "step-20"}
    url = f"/api/models/{run.model.id}/checkpoints/{child.id}/distill"
    assert (await run.client.post(url, json={"epochs": 1})).status_code == 409


async def test_generic_training_cannot_supply_distillation_source(run):
    response = await run.client.post(
        "/api/jobs:train",
        json={
            "training_target": "local",
            "policy": "smolvla",
            "model_name": "test",
            "dataset_id": str(run.model.dataset_id),
            "project_id": str(run.model.project_id),
            "distillation": {"model_id": str(run.model.id), "checkpoint_id": "step-10"},
        },
    )
    assert response.status_code == 400
    assert "checkpoint distillation endpoint" in response.text


async def test_requires_valid_epochs_and_original_snapshot(run):
    for epochs in (0, 1.5, 10001):
        assert (await run.client.post(f"{run.url}/distill", json={"epochs": epochs})).status_code == 400
    Path(run.snapshot.path).rmdir()
    assert (await run.client.post(f"{run.url}/distill", json={"epochs": 1})).status_code == 409
