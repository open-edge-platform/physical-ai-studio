# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from db.schema import JobDB, ModelDB
from exceptions import DuplicateJobException, InsufficientDiskSpaceError, InvalidResourceError
from repositories.mappers import JobMapper
from schemas.job import Job, ModelExportJob, ModelExportJobPayload
from schemas.model import Model, ModelExportAction
from schemas.model_export import ExportPackage, VariantId, VariantInfo
from services.model_service import ModelService
from settings import get_settings
from utils.filesystem import FileTree


class ModelExportService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def submit(
        self,
        model_id: UUID,
        action: ModelExportAction,
        *,
        checkpoint_id: str | None = None,
    ) -> ModelExportJob:
        from training.manifest import resolve_checkpoint_id

        try:
            # Acquire the database write lock before checking for concurrent submissions.
            await self.session.execute(update(ModelDB).where(ModelDB.id == str(model_id)).values(id=ModelDB.id))
            model = await ModelService(self.session).get_model_by_id(model_id)
            try:
                resolved_checkpoint_id = resolve_checkpoint_id(Path(model.path), checkpoint_id)
            except ValueError as exc:
                raise InvalidResourceError("Model", str(exc)) from exc
            payload = ModelExportJobPayload(
                model_id=model_id,
                checkpoint_id=resolved_checkpoint_id,
                backend=action.backend,
                operation=action.operation,
            )
            if action not in ModelService.get_export_actions(model, checkpoint_id=resolved_checkpoint_id):
                raise InvalidResourceError("Model", "This export is unavailable, unsupported, or already exists")
            jobs = await self.session.execute(
                select(JobDB.id, JobDB.status).where(
                    JobDB.type == "model_export",
                    JobDB.status.in_(("pending", "running", "completed")),
                    func.json_extract(JobDB.payload, "$.model_id") == str(model.id),
                )
            )
            pending = any(status != "completed" or self.staging(UUID(job_id)).exists() for job_id, status in jobs)
            target = ExportPackage.for_model(
                Path(model.path), payload.backend, payload.target_variant, checkpoint_id=resolved_checkpoint_id
            )
            if pending or target.is_complete:
                raise DuplicateJobException("An export already exists or is being created")
            job = ModelExportJob(
                project_id=model.project_id,
                payload=payload,
                message=f"Creating {payload.backend} {payload.target_variant} export",
            )
            self.session.add(JobMapper.to_schema(job))
            await self.session.commit()
        except Exception:
            await self.session.rollback()
            raise
        return job

    @staticmethod
    def compress(model: Model, destination: Path, job_id: UUID, *, checkpoint_id: str | None = None) -> None:
        from physicalai.export.hooks import compress_weights_openvino_int8_sym

        source = ExportPackage(
            ModelService.resolve_export(model, "openvino", checkpoint_id=checkpoint_id),
            "openvino",
        )
        required_bytes = sum(path.stat().st_size for path in source.files)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(destination.parent).free < required_bytes * 3:
            raise InsufficientDiskSpaceError("Not enough disk space to create the INT8 export")
        destination.mkdir()
        for path in source.files:
            target = destination / path.relative_to(source.directory)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        compress_weights_openvino_int8_sym(str(ExportPackage(destination, "openvino").artifact))
        manifest = ExportPackage(destination, "openvino").manifest
        manifest.setdefault("studio", {})["variant"] = VariantInfo(
            id="int8", weight_compression="int8_sym", created_at=datetime.now(UTC), job_id=job_id
        ).model_dump(mode="json")
        (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def staging(job_id: UUID) -> Path:
        return FileTree(get_settings().models_dir).resolve(Path("export_jobs") / str(job_id))

    @staticmethod
    def export_checkpoint(model: Model, destination: Path, job: ModelExportJob) -> None:
        from physicalai.export import ExportablePolicyMixin
        from physicalai.policies import get_physicalai_policy_class

        from services.training_backends.local import resolve_hf_token
        from training.job import _hf_token_env, resolve_checkpoint

        model_path = Path(model.path)
        checkpoint = FileTree(model_path).resolve(
            resolve_checkpoint(model_path, job.payload.checkpoint_id).relative_to(model_path)
        )
        destination.mkdir(parents=True)
        with _hf_token_env(resolve_hf_token()):
            policy = get_physicalai_policy_class(model.policy).load_from_checkpoint(
                str(checkpoint), map_location="cpu", compile_model=False
            )
            if not isinstance(policy, ExportablePolicyMixin):
                raise InvalidResourceError("Model", "Policy does not support export")
            policy.eval()
            # Export workers are isolated processes; keep ONNX sidecars inside their staging tree.
            with tempfile.TemporaryDirectory(prefix="export-", dir=destination) as temporary:
                previous = tempfile.tempdir
                try:
                    tempfile.tempdir = temporary
                    policy.export(destination, backend=job.payload.backend.value)
                finally:
                    tempfile.tempdir = previous
        manifest = ExportPackage(destination, job.payload.backend).manifest
        manifest.setdefault("studio", {})["variant"] = VariantInfo(
            id="original", created_at=datetime.now(UTC), job_id=job.id
        ).model_dump(mode="json")
        (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def publish(
        model: Model,
        job_id: UUID,
        backend: str,
        variant: VariantId = "original",
        *,
        checkpoint_id: str | None = None,
    ) -> None:
        """Publish an already-committed package without moving retained variants into job staging."""
        staging = ModelExportService.staging(job_id)
        destination = ExportPackage.for_model(Path(model.path), backend, variant, checkpoint_id=checkpoint_id)
        if destination.is_complete:
            if destination.info.job_id != job_id:
                raise FileExistsError("An export from another job already exists")
            shutil.rmtree(staging, ignore_errors=True)
            return
        if ExportPackage(staging, backend, variant).info.job_id != job_id:
            raise ValueError("The staged export does not belong to this job")
        if destination.directory.exists():
            # Failed training exports can leave partial output. Never follow links while removing it.
            tuple(FileTree(destination.directory).files())
            variants = destination.directory / "variants"
            if variant == "original" and variants.is_dir():
                # Retained packages must survive even if publication and recovery both fail.
                for child in destination.directory.iterdir():
                    if child == variants:
                        continue
                    if child.is_dir():
                        shutil.rmtree(child)
                    else:
                        child.unlink()
                # Keep staging complete for recovery; publish the manifest only after every artifact.
                files = ExportPackage(staging, backend).files
                for path in sorted(files, key=lambda path: path == staging / "manifest.json"):
                    target = destination.directory / path.relative_to(staging)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, target)
                shutil.rmtree(staging)
                return
            shutil.rmtree(destination.directory)
        destination.directory.parent.mkdir(parents=True, exist_ok=True)
        staging.rename(destination.directory)

    async def cleanup(self, job: Job) -> None:
        if not isinstance(job, ModelExportJob):
            raise TypeError("Export cleanup requires a model export job")
        shutil.rmtree(self.staging(job.id), ignore_errors=True)
