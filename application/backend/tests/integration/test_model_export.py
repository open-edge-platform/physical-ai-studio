# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import multiprocessing as mp
import shutil
from contextlib import asynccontextmanager
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.sql.dml import Update

from api.dependencies import get_runtime_session_registry
from core.scheduler import Scheduler
from db.engine import get_async_db_session
from db.schema import Base, ProjectDB
from exceptions import DuplicateJobException
from main import app
from runtime_session.registry import RuntimeSessionRegistry
from schemas.base_job import JobStatus
from schemas.model import Model, ModelExportAction
from schemas.model_export import ExportPackage
from services.job_handlers import get_job_handler
from services.job_service import JobService
from services.model_export_service import ModelExportService
from services.model_service import ModelService
from workers.model_export_worker import ModelExportWorker

pytestmark = pytest.mark.anyio


@pytest.fixture
async def exports(tmp_path, monkeypatch):
    from physicalai.export import ExportablePolicyMixin

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test.db'}")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)

    @asynccontextmanager
    async def sessions():
        async with factory() as session:
            yield session

    async def dependency():
        async with sessions() as session:
            yield session

    models_dir = tmp_path / "models"
    root = models_dir / str(uuid4())
    original = root / "exports/openvino"
    original.mkdir(parents=True)
    (root / "model.ckpt").write_bytes(b"trusted checkpoint")
    (original / "model.xml").write_text("graph")
    (original / "model.bin").write_bytes(b"original weights")
    (original / "manifest.json").write_text(json.dumps({"model": {"artifacts": {"openvino": "model.xml"}}}))
    source = Model(name="Test", path=str(root), policy="act", project_id=uuid4(), properties={})
    loaded = []

    class FakePolicy(ExportablePolicyMixin):
        @staticmethod
        def get_supported_export_backends():
            return ["torch", "onnx"]

        @classmethod
        def load_from_checkpoint(cls, path, **kwargs):
            loaded.append((path, kwargs))
            return cls()

        def eval(self):
            return self

        def export(self, directory, backend):
            artifact = "model.pt" if backend == "torch" else "model.onnx"
            (directory / artifact).write_bytes(b"exported weights")
            (directory / "manifest.json").write_text(json.dumps({"model": {"artifacts": {backend: artifact}}}))

    monkeypatch.setattr("physicalai.policies.get_physicalai_policy_class", lambda _name: FakePolicy)
    monkeypatch.setattr("services.model_export_service.get_settings", lambda: SimpleNamespace(models_dir=models_dir))
    monkeypatch.setattr("workers.model_export_worker.get_async_db_session_ctx", sessions)
    monkeypatch.setitem(app.dependency_overrides, get_async_db_session, dependency)
    registry = RuntimeSessionRegistry()
    monkeypatch.setitem(app.dependency_overrides, get_runtime_session_registry, lambda: registry)
    async with sessions() as session:
        session.add(ProjectDB(id=str(source.project_id), name="Test"))
        await session.commit()
        await ModelService(session).create_model(source)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield SimpleNamespace(
            sessions=sessions,
            source=source,
            root=root,
            original=original,
            policy=FakePolicy,
            loaded=loaded,
            client=client,
            registry=registry,
            target=root / "exports/torch",
        )
    await engine.dispose()


async def submit(context):
    async with context.sessions() as session:
        return await ModelExportService(session).submit(context.source.id, ModelExportAction(backend="torch"))


def worker(job):
    return ModelExportWorker(job.id, mp.Event(), mp.Event(), MagicMock())


async def test_missing_backend_export_preserves_original_and_model_identity(exports):
    before = {path.name: path.read_bytes() for path in exports.original.iterdir()}
    detail = (await exports.client.get(f"/api/models/{exports.source.id}")).json()
    assert {item["backend"] for item in detail["available_actions"] if item["operation"] == "export"} == {
        "torch",
        "onnx",
    }
    response = await exports.client.post(f"/api/models/{exports.source.id}/exports/torch")
    assert response.status_code == 202
    assert response.json()["type"] == "model_export"
    async with exports.sessions() as session:
        job = await JobService(session).get_job_by_id(response.json()["id"])
    await worker(job).run_loop()
    assert exports.loaded == [(str(exports.root / "model.ckpt"), {"map_location": "cpu", "compile_model": False})]
    assert {path.name: path.read_bytes() for path in exports.original.iterdir()} == before
    assert ExportPackage(exports.target, "torch").artifact.read_bytes() == b"exported weights"
    assert ExportPackage(exports.target, "torch").info.job_id == job.id
    assert not ModelExportService.staging(job.id).exists()
    detail = (await exports.client.get(f"/api/models/{exports.source.id}")).json()
    assert detail["model"]["id"] == str(exports.source.id)
    assert {item["type"] for item in detail["exports"]} == {"torch", "openvino"}
    assert {item["backend"] for item in detail["available_actions"] if item["operation"] == "export"} == {"onnx"}
    assert (await exports.client.post(f"/api/models/{exports.source.id}/exports/torch")).status_code == 409


@pytest.mark.parametrize("reason", ["checkpoint", "dependencies", "backend", "unsupported", "existing"])
async def test_unavailable_exports_are_not_offered_or_queued(exports, monkeypatch, reason):
    backend = "torch"
    if reason == "checkpoint":
        (exports.root / "model.ckpt").unlink()
    elif reason == "dependencies":
        monkeypatch.setattr("training.policy_catalog.missing_policy_dependencies", lambda _name: ["missing"])
    elif reason == "backend":
        monkeypatch.setattr("services.model_service.find_spec", lambda _name: None)
    elif reason == "unsupported":
        backend = "executorch"
    else:
        backend = "openvino"
    assert backend not in {
        action.backend for action in ModelService.get_export_actions(exports.source) if action.operation == "export"
    }
    assert (await exports.client.post(f"/api/models/{exports.source.id}/exports/{backend}")).status_code == 409


@pytest.mark.parametrize("supported", [[], ["torch"], ["onnx"]])
async def test_export_actions_follow_policy_capabilities(exports, monkeypatch, supported):
    monkeypatch.setattr(exports.policy, "get_supported_export_backends", staticmethod(lambda: supported))
    monkeypatch.setattr("services.model_service.find_spec", lambda _name: object())
    detail = (await exports.client.get(f"/api/models/{exports.source.id}")).json()
    assert {item["backend"] for item in detail["available_actions"] if item["operation"] == "export"} == set(supported)
    for backend in {"torch", "onnx", "executorch"} - set(supported):
        assert (await exports.client.post(f"/api/models/{exports.source.id}/exports/{backend}")).status_code == 409
    # Existing packages remain readable even when the policy no longer exports that format.
    assert ExportPackage.for_model(exports.root, "openvino").is_complete


@pytest.mark.parametrize("backend", ["unknown", "../torch", "/torch", ""])
def test_export_package_rejects_unknown_backend_names(tmp_path, backend):
    with pytest.raises(ValueError, match="Unknown export backend"):
        ExportPackage.for_model(tmp_path, backend)


async def test_concurrent_submissions_reserve_only_one_export(exports):
    results = await asyncio.gather(
        *(exports.client.post(f"/api/models/{exports.source.id}/exports/torch") for _ in range(3))
    )
    assert sorted(result.status_code for result in results) == [202, 409, 409]


@pytest.mark.parametrize("phase", ["queued", "before_export", "during_export", "failure"])
async def test_cancellation_and_failure_never_publish_and_can_retry(exports, monkeypatch, phase):
    job = await submit(exports)
    process = worker(job)
    if phase == "queued":
        async with exports.sessions() as session:
            await JobService(session).interrupt_job(job.id, MagicMock())
    elif phase == "before_export":
        process.cancel_event.set()
    else:
        export = exports.policy.export

        def interrupted(self, *args, **kwargs):
            export(self, *args, **kwargs)
            if phase == "failure":
                raise RuntimeError("export failed")
            process.cancel_event.set()

        monkeypatch.setattr(exports.policy, "export", interrupted)
    await process.run_loop()
    assert not exports.target.exists()
    assert not ModelExportService.staging(job.id).exists()
    async with exports.sessions() as session:
        assert (await JobService(session).get_job_by_id(job.id)).status == (
            JobStatus.FAILED if phase == "failure" else JobStatus.CANCELED
        )
    assert (await submit(exports)).id != job.id


async def test_completed_job_recovers_publication_without_changing_reads(exports, monkeypatch):
    job = await submit(exports)
    with monkeypatch.context() as patcher:
        patcher.setattr(ModelExportService, "publish", MagicMock(side_effect=RuntimeError("exited")))
        await worker(job).run_loop()
    assert not exports.target.exists()
    async with exports.sessions() as session:
        completed = await JobService(session).get_job_by_id(job.id)
        assert completed.status == JobStatus.COMPLETED
        with pytest.raises(DuplicateJobException):
            await submit(exports)
        handler = get_job_handler(job.type)
        assert handler.needs_exit_recovery(job, completed)
        await handler.recover(completed, JobService(session))
        assert not handler.needs_exit_recovery(job, completed)
    assert (exports.target / "model.pt").exists()
    ModelExportService.publish(exports.source, job.id, "torch")


def publication(statement):
    return (
        isinstance(statement, Update)
        and statement.table.name == "jobs"
        and statement.compile().params.get("status") == JobStatus.COMPLETED
    )


async def test_persisted_cancellation_wins_even_without_process_signal(exports, monkeypatch):
    job = await submit(exports)
    execute = AsyncSession.execute
    publishing, release = asyncio.Event(), asyncio.Event()

    async def pause(self, statement, *args, **kwargs):
        if publication(statement):
            publishing.set()
            await release.wait()
        return await execute(self, statement, *args, **kwargs)

    monkeypatch.setattr(AsyncSession, "execute", pause)
    task = asyncio.create_task(worker(job).run_loop())
    try:
        await asyncio.wait_for(publishing.wait(), 5)
        async with exports.sessions() as session:
            await JobService(session).interrupt_job(job.id, MagicMock())
    finally:
        release.set()
        await asyncio.wait_for(task, 5)
    assert not exports.target.exists()


@pytest.mark.parametrize("committed", [False, True])
async def test_commit_failures_keep_only_committed_output_recoverable(exports, monkeypatch, committed):
    job = await submit(exports)
    execute, commit = AsyncSession.execute, AsyncSession.commit

    async def track(self, statement, *args, **kwargs):
        if publication(statement):
            self.info["publishing"] = True
        return await execute(self, statement, *args, **kwargs)

    async def fail(self):
        if self.info.get("publishing") and not committed:
            raise RuntimeError("Commit failed")
        await commit(self)
        if self.info.get("publishing"):
            raise RuntimeError("Connection lost after commit")

    with monkeypatch.context() as patcher:
        patcher.setattr(AsyncSession, "execute", track)
        patcher.setattr(AsyncSession, "commit", fail)
        await worker(job).run_loop()
    assert not exports.target.exists()
    assert ModelExportService.staging(job.id).exists() == committed
    async with exports.sessions() as session:
        current = await JobService(session).get_job_by_id(job.id)
        assert current.status == (JobStatus.COMPLETED if committed else JobStatus.FAILED)
        if committed:
            await get_job_handler(job.type).recover(current, JobService(session))
            assert (exports.target / "model.pt").exists()


async def test_uncommitted_submission_releases_reservation(exports, monkeypatch):
    with monkeypatch.context() as patcher:
        patcher.setattr(AsyncSession, "commit", AsyncMock(side_effect=RuntimeError("failed")))
        with pytest.raises(RuntimeError, match="failed"):
            await submit(exports)
    assert (await submit(exports)).payload.model_id == exports.source.id


async def test_model_deletion_is_blocked_by_active_export(exports):
    await submit(exports)
    assert (await exports.client.delete(f"/api/models/{exports.source.id}")).status_code == 409
    assert exports.root.exists()


@pytest.mark.parametrize("original_exists", [False, True])
async def test_reexport_uses_the_distilled_checkpoint(exports, original_exists):
    distilled = exports.root / "snapflow-model.ckpt"
    distilled.write_bytes(b"distilled weights")
    if not original_exists:
        (exports.root / "model.ckpt").unlink()
    assert ModelExportAction(backend="torch") in ModelService.get_export_actions(exports.source)
    job = await submit(exports)
    await worker(job).run_loop()
    assert exports.loaded == [(str(distilled), {"map_location": "cpu", "compile_model": False})]
    assert ExportPackage(exports.target, "torch").is_complete


async def test_distilled_checkpoint_symlinks_are_rejected(exports, tmp_path):
    from schemas.job import ModelExportJob, ModelExportJobPayload

    outside = tmp_path / "outside.ckpt"
    outside.write_bytes(b"untrusted weights")
    (exports.root / "snapflow-model.ckpt").symlink_to(outside)
    assert all(action.operation != "export" for action in ModelService.get_export_actions(exports.source))
    assert (await exports.client.post(f"/api/models/{exports.source.id}/exports/torch")).status_code == 409
    job = ModelExportJob(
        project_id=exports.source.project_id,
        payload=ModelExportJobPayload(model_id=exports.source.id, backend="torch"),
    )
    with pytest.raises(ValueError, match="symbolic links"):
        ModelExportService.export_checkpoint(exports.source, ModelExportService.staging(job.id), job)
    assert exports.loaded == []


@pytest.mark.parametrize("contents", ["empty", "partial", "invalid_manifest", "missing_artifact"])
async def test_incomplete_training_exports_can_be_retried(exports, contents):
    exports.target.mkdir()
    if contents == "partial":
        (exports.target / "partial.pt").write_bytes(b"partial")
    elif contents == "invalid_manifest":
        (exports.target / "manifest.json").write_text("{")
    elif contents == "missing_artifact":
        (exports.target / "manifest.json").write_text(json.dumps({"model": {"artifacts": {"torch": "model.pt"}}}))
    assert ModelExportAction(backend="torch") in ModelService.get_export_actions(exports.source)
    detail = (await exports.client.get(f"/api/models/{exports.source.id}")).json()
    assert "torch" not in detail["model"]["available_backends"]
    assert "torch" in {item["type"] for item in detail["exports"]}
    assert "torch" in {item["backend"] for item in detail["available_actions"]}
    job = await submit(exports)
    await worker(job).run_loop()
    assert ExportPackage(exports.target, "torch").info.job_id == job.id
    assert {path.name for path in exports.target.iterdir()} == {"model.pt", "manifest.json"}


def test_publication_never_overwrites_a_valid_export(exports):
    from schemas.job import ModelExportJob, ModelExportJobPayload

    job = ModelExportJob(
        project_id=exports.source.project_id,
        payload=ModelExportJobPayload(model_id=exports.source.id, backend="torch"),
    )
    staging = ModelExportService.staging(job.id)
    ModelExportService.export_checkpoint(exports.source, staging, job)
    exports.target.mkdir()
    (exports.target / "model.pt").write_bytes(b"existing weights")
    (exports.target / "manifest.json").write_text(json.dumps({"model": {"artifacts": {"torch": "model.pt"}}}))
    with pytest.raises(FileExistsError):
        ModelExportService.publish(exports.source, job.id, "torch")
    assert (exports.target / "model.pt").read_bytes() == b"existing weights"
    assert staging.exists()


async def test_invalid_staging_does_not_remove_incomplete_output(exports):
    job = await submit(exports)
    exports.target.mkdir()
    partial = exports.target / "partial.pt"
    partial.write_bytes(b"partial weights")
    with pytest.raises(FileNotFoundError):
        ModelExportService.publish(exports.source, job.id, "torch")
    assert partial.read_bytes() == b"partial weights"


async def test_publication_rejects_links_inside_incomplete_output(exports, tmp_path):
    job = await submit(exports)
    staging = ModelExportService.staging(job.id)
    ModelExportService.export_checkpoint(exports.source, staging, job)
    exports.target.mkdir()
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"outside weights")
    (exports.target / "partial.pt").symlink_to(outside)
    with pytest.raises(ValueError, match="symbolic links"):
        ModelExportService.publish(exports.source, job.id, "torch")
    assert outside.read_bytes() == b"outside weights"
    assert staging.exists()


async def test_canceled_retry_leaves_incomplete_output_untouched(exports):
    exports.target.mkdir()
    partial = exports.target / "partial.pt"
    partial.write_bytes(b"partial weights")
    job = await submit(exports)
    process = worker(job)
    process.cancel_event.set()
    await process.run_loop()
    assert partial.read_bytes() == b"partial weights"
    assert (await submit(exports)).id != job.id


async def test_retrying_an_incomplete_original_preserves_existing_variants(exports):
    variant = exports.target / "variants/int8"
    variant.mkdir(parents=True)
    (variant / "model.pt").write_bytes(b"compressed weights")
    (variant / "manifest.json").write_text(json.dumps({"model": {"artifacts": {"torch": "model.pt"}}}))
    before = {path.name: path.read_bytes() for path in variant.iterdir()}
    job = await submit(exports)
    await worker(job).run_loop()
    assert ExportPackage(exports.target, "torch").info.job_id == job.id
    assert {path.name: path.read_bytes() for path in variant.iterdir()} == before


@pytest.mark.parametrize("phase", ["cleanup", "artifact", "manifest"])
@pytest.mark.parametrize("recovery_succeeds", [False, True])
async def test_publication_failures_never_discard_retained_variants(exports, monkeypatch, phase, recovery_succeeds):
    variant = exports.target / "variants/int8"
    variant.mkdir(parents=True)
    (variant / "model.pt").write_bytes(b"compressed weights")
    (variant / "manifest.json").write_text(json.dumps({"model": {"artifacts": {"torch": "model.pt"}}}))
    before = {path.name: path.read_bytes() for path in variant.iterdir()}
    incomplete = exports.target / "incomplete"
    incomplete.mkdir()
    (incomplete / "partial.pt").write_bytes(b"partial weights")
    job = await submit(exports)
    staging = ModelExportService.staging(job.id)

    def assert_retained():
        assert {path.name: path.read_bytes() for path in variant.iterdir()} == before
        assert ModelService.resolve_export(exports.source, "torch", "int8") == variant

    copy, remove = shutil.copy2, shutil.rmtree

    def fail_copy(source, target, *args, **kwargs):
        if Path(source) == staging / ("manifest.json" if phase == "manifest" else "model.pt"):
            assert not (exports.target / "manifest.json").exists()
            raise OSError("publication interrupted")
        return copy(source, target, *args, **kwargs)

    def fail_remove(path, *args, **kwargs):
        if Path(path) == incomplete:
            raise OSError("publication interrupted")
        return remove(path, *args, **kwargs)

    async def recover():
        async with exports.sessions() as session:
            service = JobService(session)
            completed = await service.get_job_by_id(job.id)
            assert completed.status == JobStatus.COMPLETED
            return await get_job_handler(job.type).recover(completed, service)

    with monkeypatch.context() as patcher:
        if phase == "cleanup":
            patcher.setattr(shutil, "rmtree", fail_remove)
        else:
            patcher.setattr(shutil, "copy2", fail_copy)
        await worker(job).run_loop()
        assert_retained()
        assert ExportPackage(staging, "torch").is_complete
        assert not ExportPackage(exports.target, "torch").is_complete
        if not recovery_succeeds:
            failed = await recover()
            assert failed.status == JobStatus.FAILED
            assert "publication interrupted" in failed.message
            assert_retained()
            assert not staging.exists()
    if recovery_succeeds:
        await recover()
        ModelExportService.publish(exports.source, job.id, "torch")  # Publication stays idempotent.
        assert ExportPackage(exports.target, "torch").info.job_id == job.id
    else:
        retry = await submit(exports)
        await worker(retry).run_loop()
        assert ExportPackage(exports.target, "torch").info.job_id == retry.id
    assert_retained()
    assert not staging.exists()


@pytest.mark.parametrize("winner", ["delete", "export"])
async def test_model_deletion_and_export_submission_are_serialized(exports, monkeypatch, winner):
    execute = AsyncSession.execute
    reserved, attempted, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    operation = ContextVar("operation")

    async def pause(self, statement, *args, **kwargs):
        if isinstance(statement, Update) and statement.table.name == "models":
            if operation.get() == winner:
                result = await execute(self, statement, *args, **kwargs)
                reserved.set()
                await release.wait()
                return result
            attempted.set()
        return await execute(self, statement, *args, **kwargs)

    monkeypatch.setattr(AsyncSession, "execute", pause)
    url = f"/api/models/{exports.source.id}"

    async def request(action):
        operation.set(action)
        if action == "delete":
            return await exports.client.delete(url)
        return await exports.client.post(f"{url}/exports/torch")

    loser = "export" if winner == "delete" else "delete"
    first = asyncio.create_task(request(winner), name=winner)
    second = None
    try:
        await asyncio.wait_for(reserved.wait(), 5)
        second = asyncio.create_task(request(loser), name=loser)
        await asyncio.wait_for(attempted.wait(), 5)
    finally:
        release.set()
        results = await asyncio.wait_for(asyncio.gather(first, *([second] if second else [])), 5)
    assert [result.status_code for result in results] == ([200, 404] if winner == "delete" else [202, 409])
    assert exports.root.exists() == (winner == "export")


async def test_model_deletion_waits_for_committed_export_publication(exports, monkeypatch):
    job = await submit(exports)
    with monkeypatch.context() as patcher:
        patcher.setattr(ModelExportService, "publish", MagicMock(side_effect=RuntimeError("exited")))
        await worker(job).run_loop()
    assert (await exports.client.delete(f"/api/models/{exports.source.id}")).status_code == 409
    assert exports.root.exists()
    async with exports.sessions() as session:
        service = JobService(session)
        completed = await service.get_job_by_id(job.id)
        assert completed.status == JobStatus.COMPLETED
        await get_job_handler(job.type).recover(completed, service)
    assert (await exports.client.delete(f"/api/models/{exports.source.id}")).status_code == 200
    assert not exports.root.exists()


@pytest.mark.parametrize("phase", ["startup", "reap"])
async def test_failed_publication_recovery_cleans_staging_and_allows_retry(exports, monkeypatch, tmp_path, phase):
    job = await submit(exports)
    with monkeypatch.context() as patcher:
        patcher.setattr(ModelExportService, "publish", MagicMock(side_effect=RuntimeError("exited")))
        await worker(job).run_loop()
    exports.target.mkdir()
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"outside weights")
    (exports.target / "partial.pt").symlink_to(outside)
    monkeypatch.setattr("core.scheduler.get_async_db_session_ctx", exports.sessions)
    monkeypatch.setattr("core.scheduler.mp.Queue", MagicMock())
    scheduler = Scheduler()
    if phase == "reap":
        process = MagicMock()
        process.pid = None
        process.is_alive.return_value = False
        scheduler.processes["local"] = (process, job)
        await scheduler._reap_processes()
    else:
        await scheduler._recover_jobs()
    assert not scheduler.processes
    async with exports.sessions() as session:
        service = JobService(session)
        failed = await service.get_job_by_id(job.id)
        assert failed.status == JobStatus.FAILED
        assert "publication failed" in failed.message
        assert not get_job_handler(job.type).needs_exit_recovery(job, failed)
    staging = ModelExportService.staging(job.id)
    assert not staging.exists()
    assert not (staging.parent / "quarantine").exists()
    assert outside.read_bytes() == b"outside weights"
    detail = (await exports.client.get(f"/api/models/{exports.source.id}")).json()
    assert "torch" in {item["type"] for item in detail["exports"]}
    assert "torch" not in detail["model"]["available_backends"]
    (exports.target / "partial.pt").unlink()
    retry = await submit(exports)
    start = MagicMock()
    monkeypatch.setattr(scheduler, "_start_job", start)
    await scheduler._schedule_jobs()
    assert start.call_args.args[0] == "local"
    assert start.call_args.args[1].id == retry.id
    await worker(retry).run_loop()
    assert ExportPackage(exports.target, "torch").info.job_id == retry.id


async def test_removal_preserves_checkpoint_history_and_other_backends_and_allows_reexport(exports):
    await worker(await submit(exports)).run_loop()
    history = exports.root / "version_0/metrics.csv"
    history.parent.mkdir()
    history.write_bytes(b"history")
    url = f"/api/models/{exports.source.id}/exports/torch"
    assert (await exports.client.delete(url)).status_code == 204
    assert (await exports.client.delete(url)).status_code == 404
    assert not exports.target.exists()
    assert (exports.root / "model.ckpt").read_bytes() == b"trusted checkpoint"
    assert history.read_bytes() == b"history"
    assert (exports.original / "model.bin").read_bytes() == b"original weights"
    detail = (await exports.client.get(f"/api/models/{exports.source.id}")).json()
    assert "torch" not in detail["model"]["available_backends"]
    assert "torch" in {action["backend"] for action in detail["available_actions"]}
    await worker(await submit(exports)).run_loop()
    assert (exports.target / "model.pt").read_bytes() == b"exported weights"


@pytest.mark.parametrize("status", [JobStatus.PENDING, JobStatus.RUNNING, JobStatus.COMPLETED])
async def test_removal_rejects_active_or_unpublished_export_jobs(exports, status):
    job = await submit(exports)
    async with exports.sessions() as session:
        await JobService(session).update_job_status(job.id, status)
    if status == JobStatus.COMPLETED:
        ModelExportService.staging(job.id).mkdir(parents=True)
    response = await exports.client.delete(f"/api/models/{exports.source.id}/exports/openvino")
    assert response.status_code == 409
    assert (exports.original / "model.bin").exists()


async def test_removal_rejects_inference_readers(exports):
    with exports.registry.reading_model_export(exports.source.id, "openvino"):
        response = await exports.client.delete(f"/api/models/{exports.source.id}/exports/openvino")
    assert response.status_code == 409
    assert exports.original.exists()


async def test_removal_validates_all_paths_before_deleting_anything(exports, tmp_path):
    outside = tmp_path / "precious.bin"
    outside.write_bytes(b"keep")
    (exports.original / "unsafe").symlink_to(outside)
    response = await exports.client.delete(f"/api/models/{exports.source.id}/exports/openvino")
    assert response.status_code == 409
    assert outside.read_bytes() == b"keep"
    assert (exports.original / "model.bin").exists()


async def test_removal_and_submission_serialize_filesystem_decisions(exports):
    await worker(await submit(exports)).run_loop()
    submitted, removed = await asyncio.gather(
        exports.client.post(f"/api/models/{exports.source.id}/exports/torch"),
        exports.client.delete(f"/api/models/{exports.source.id}/exports/torch"),
    )
    assert (submitted.status_code, removed.status_code) in {(409, 204), (202, 204)}
    assert not exports.target.exists()


@pytest.mark.parametrize("manifest", ["{", '{"schema_version": 2}'])
async def test_invalid_manifest_does_not_fall_back_to_legacy_weights(exports, manifest):
    (exports.root / "training-manifest.json").write_text(manifest)
    response = await exports.client.get(f"/api/models/{exports.source.id}")
    assert response.status_code == 409
    assert "training-manifest.json" in response.text
    assert (await exports.client.post(f"/api/models/{exports.source.id}/exports/torch")).status_code == 409


async def test_checkpoint_scoped_export_download_and_delete(exports):
    from datetime import UTC, datetime

    from training.manifest import TrainingCheckpointEntry, TrainingManifest, write_training_manifest

    now = datetime.now(UTC)
    shutil.rmtree(exports.root / "exports")
    (exports.root / "model.ckpt").unlink()
    for checkpoint_id in ("pct-50", "final"):
        ckpt_dir = exports.root / "checkpoints" / checkpoint_id
        ckpt_dir.mkdir(parents=True)
        (ckpt_dir / "model.ckpt").write_bytes(f"weights-{checkpoint_id}".encode())
    write_training_manifest(
        exports.root,
        TrainingManifest(
            default_checkpoint_id="final",
            checkpoints=[
                TrainingCheckpointEntry(id="pct-50", label="50%", kind="milestone", step=50, created_at=now),
                TrainingCheckpointEntry(id="final", label="Final", kind="final", step=100, created_at=now),
            ],
        ),
    )

    response = await exports.client.post(
        f"/api/models/{exports.source.id}/exports/torch", params={"checkpoint_id": "pct-50"}
    )
    assert response.status_code == 202
    job_id = response.json()["id"]
    async with exports.sessions() as session:
        job = await JobService(session).get_job_by_id(job_id)
    await worker(job).run_loop()

    assert (exports.root / "checkpoints/pct-50/exports/torch/model.pt").is_file()
    assert not (exports.root / "checkpoints/final/exports/torch").exists()
    assert (
        await exports.client.get(
            f"/api/models/{exports.source.id}/exports/torch/download", params={"checkpoint_id": "pct-50"}
        )
    ).status_code == 200
    assert (await exports.client.get(f"/api/models/{exports.source.id}/exports/torch/download")).status_code == 404

    assert (await exports.client.delete(f"/api/models/{exports.source.id}/checkpoints/unknown")).status_code == 404
    assert (await exports.client.delete(f"/api/models/{exports.source.id}/checkpoints/final")).status_code == 409
    with exports.registry.reading_model_export(exports.source.id, "torch", checkpoint_id="pct-50"):
        assert (await exports.client.delete(f"/api/models/{exports.source.id}/checkpoints/pct-50")).status_code == 409
    assert (await exports.client.delete(f"/api/models/{exports.source.id}/checkpoints/pct-50")).status_code == 204
    assert not (exports.root / "checkpoints/pct-50").exists()


async def test_checkpoint_scoped_export_recovery_publishes_to_requested_checkpoint(exports):
    from datetime import UTC, datetime

    from training.manifest import TrainingCheckpointEntry, TrainingManifest, write_training_manifest

    now = datetime.now(UTC)
    shutil.rmtree(exports.root / "exports")
    (exports.root / "model.ckpt").unlink()
    for checkpoint_id in ("pct-50", "final"):
        ckpt_dir = exports.root / "checkpoints" / checkpoint_id
        ckpt_dir.mkdir(parents=True)
        (ckpt_dir / "model.ckpt").write_bytes(f"weights-{checkpoint_id}".encode())
    write_training_manifest(
        exports.root,
        TrainingManifest(
            default_checkpoint_id="final",
            checkpoints=[
                TrainingCheckpointEntry(id="pct-50", label="50%", kind="milestone", step=50, created_at=now),
                TrainingCheckpointEntry(id="final", label="Final", kind="final", step=100, created_at=now),
            ],
        ),
    )

    async with exports.sessions() as session:
        job = await ModelExportService(session).submit(
            exports.source.id,
            ModelExportAction(backend="torch", operation="export"),
            checkpoint_id="pct-50",
        )
        ModelExportService.export_checkpoint(exports.source, ModelExportService.staging(job.id), job)
        completed = await JobService(session).update_job_status(job.id, JobStatus.COMPLETED)
        recovered = await get_job_handler(completed.type).recover(completed, JobService(session))

    assert recovered.status == JobStatus.COMPLETED
    assert (exports.root / "checkpoints/pct-50/exports/torch/model.pt").is_file()
    assert not (exports.root / "checkpoints/final/exports/torch").exists()
