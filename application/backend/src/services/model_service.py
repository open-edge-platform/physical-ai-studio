import shutil
from datetime import UTC, datetime
from importlib.util import find_spec
from pathlib import Path
from uuid import UUID

import yaml
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from db.schema import JobDB, ModelDB
from exceptions import InvalidResourceError, ResourceInUseError, ResourceNotFoundError, ResourceType
from repositories import ModelRepository, SnapshotRepository
from schemas.job import ExportBackend, TrainJob
from schemas.model import (
    BackendExportDetail,
    BackendIOSpec,
    ExportVariantDetail,
    Model,
    ModelCheckpointDetail,
    ModelExportAction,
    TrainingSummary,
)
from schemas.model_export import ExportPackage, VariantId
from training.manifest import (
    CHECKPOINT_NAME,
    load_training_manifest,
    resolve_checkpoint_dir,
    resolve_checkpoint_file,
    validate_checkpoint_id,
    write_training_manifest,
)
from utils.filesystem import FileTree


class ModelService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.repo = ModelRepository(session)

    async def get_model_list(self) -> list[Model]:
        return await self.repo.get_all()

    async def get_model_by_id(self, model_id: UUID) -> Model:
        model = await self.repo.get_by_id(model_id)
        if model is None:
            raise ResourceNotFoundError(ResourceType.MODEL, str(model_id))

        return model

    async def create_model(self, model: Model) -> Model:
        return await self.repo.save(model)

    async def update_model(self, model: Model, update: dict) -> Model:
        return await self.repo.update(model, update)

    async def delete_model(self, model: Model) -> None:
        from services.model_export_service import ModelExportService

        # Reserve the same database write lock as export submission until the model row is deleted.
        await self.session.execute(update(ModelDB).where(ModelDB.id == str(model.id)).values(id=ModelDB.id))
        jobs = await self.session.execute(
            select(JobDB.id, JobDB.status).where(
                JobDB.type == "model_export",
                JobDB.status.in_(("pending", "running", "completed")),
                func.json_extract(JobDB.payload, "$.model_id") == str(model.id),
            )
        )
        if any(status != "completed" or ModelExportService.staging(UUID(job_id)).exists() for job_id, status in jobs):
            await self.session.rollback()
            raise ResourceInUseError(ResourceType.MODEL, str(model.id))
        snapshot_repo = SnapshotRepository(self.session)
        await self.repo.delete_by_id(model.id)

        if model.snapshot_id is not None:
            await snapshot_repo.delete_by_id(model.snapshot_id)

        model_path = Path(model.path).expanduser()
        shutil.rmtree(model_path)

    async def get_project_models(self, project_id: UUID) -> list[Model]:
        return await self.repo.get_project_models(project_id)

    async def delete_export(
        self,
        model_id: UUID,
        backend: str,
        variant: VariantId | None = None,
        *,
        checkpoint_id: str | None = None,
    ) -> None:
        """Remove one export or an entire backend for a checkpoint, keeping weights and training data."""
        from services.model_export_service import ModelExportService

        try:
            # Serialize removal with export submissions and publication decisions.
            await self.session.execute(update(ModelDB).where(ModelDB.id == str(model_id)).values(id=ModelDB.id))
            model = await self.get_model_by_id(model_id)
            jobs = await self.session.execute(
                select(JobDB.id, JobDB.status).where(
                    JobDB.type == "model_export",
                    JobDB.status.in_(("pending", "running", "completed")),
                    func.json_extract(JobDB.payload, "$.model_id") == str(model_id),
                )
            )
            if any(
                status != "completed" or ModelExportService.staging(UUID(job_id)).exists() for job_id, status in jobs
            ):
                raise ResourceInUseError(
                    ResourceType.MODEL, model_id, "Wait for this model's export jobs to finish before removing files."
                )
            package = ExportPackage.for_model(
                Path(model.path), backend, variant or "original", checkpoint_id=checkpoint_id
            )
            if not package.directory.is_dir():
                raise ResourceNotFoundError(ResourceType.MODEL, f"{model_id}/{backend}/{variant or 'all'}")
            if variant == "original":
                files = package.files
                if not files:
                    raise ResourceNotFoundError(ResourceType.MODEL, f"{model_id}/{backend}/original")
                for path in files:
                    path.unlink()
            else:
                _ = tuple(FileTree(package.directory).files())
                shutil.rmtree(package.directory)
            backend_directory = ExportPackage.for_model(
                Path(model.path), backend, checkpoint_id=checkpoint_id
            ).directory
            FileTree(backend_directory).prune_empty_directories()
            await self.session.commit()
        except ValueError as exc:
            await self.session.rollback()
            raise InvalidResourceError("Model", str(exc)) from exc
        except Exception:
            await self.session.rollback()
            raise

    @staticmethod
    def get_backend_details(model: Model, *, checkpoint_id: str | None = None) -> list[BackendExportDetail]:
        """Compute per-backend export details for one checkpoint (default checkpoint when omitted)."""
        try:
            checkpoint_dir = resolve_checkpoint_dir(Path(model.path), checkpoint_id)
        except (OSError, ValueError):
            return []
        exports_dir = checkpoint_dir / "exports"
        if not exports_dir.is_dir():
            return []
        grouped: dict[str, list[ExportVariantDetail]] = {}
        for (backend, variant), directory in sorted(model.export_packages(checkpoint_id).items()):
            package = ExportPackage(directory, backend, variant)
            grouped.setdefault(backend, []).append(
                ExportVariantDetail(
                    **package.info.model_dump(),
                    size_bytes=sum(path.stat().st_size for path in package.files),
                    file_count=len(package.files),
                    exported_at=package.info.created_at
                    or datetime.fromtimestamp((directory / "manifest.json").stat().st_mtime, tz=UTC),
                    io_spec=BackendIOSpec.from_manifest(package.manifest),
                )
            )
        details = []
        for backend_dir in sorted(exports_dir.iterdir()):
            detail = BackendExportDetail.from_backend_dir(backend_dir)
            if detail is None:
                continue
            variants = grouped.get(backend_dir.name, [])
            variants.sort(key=lambda variant: variant.id != "original")
            details.append(detail.model_copy(update={"variants": variants}))
        return details

    @staticmethod
    def resolve_export(
        model: Model,
        backend: str,
        variant: VariantId = "original",
        *,
        checkpoint_id: str | None = None,
    ) -> Path:
        directory = model.export_packages(checkpoint_id).get((backend, variant))
        if directory is None:
            raise ResourceNotFoundError(ResourceType.MODEL, f"{model.id}/{backend}/{variant}")
        return directory

    @staticmethod
    def get_export_actions(model: Model, *, checkpoint_id: str | None = None) -> list[ModelExportAction]:
        packages = model.export_packages(checkpoint_id)
        actions = []
        original = packages.get(("openvino", "original"))
        if (
            original is not None
            and ("openvino", "int8") not in packages
            and ExportPackage(original, "openvino").info.weight_compression is None
        ):
            actions.append(ModelExportAction(backend=ExportBackend.OPENVINO, operation="int8_sym"))
        try:
            model_path = Path(model.path)
            checkpoint = resolve_checkpoint_file(model_path, checkpoint_id)
            checkpoint = FileTree(model_path).resolve(checkpoint.relative_to(model_path))
            if not checkpoint.is_file():
                return actions
            from physicalai.export import ExportablePolicyMixin
            from physicalai.policies import get_physicalai_policy_class

            from training.policy_catalog import missing_policy_dependencies

            if missing_policy_dependencies(model.policy):
                return actions
            policy = get_physicalai_policy_class(model.policy)
            if not issubclass(policy, ExportablePolicyMixin):
                return actions
            supported = policy.get_supported_export_backends()
        except (ImportError, ValueError, OSError):
            return actions
        for backend in ExportBackend:
            destination = ExportPackage.for_model(Path(model.path), backend, checkpoint_id=checkpoint_id)
            if backend in supported and not destination.is_complete and find_spec(backend.value) is not None:
                actions.append(ModelExportAction(backend=backend, operation="export"))
        return actions

    @staticmethod
    def get_default_checkpoint_id(model: Model) -> str | None:
        """Return the manifest's default checkpoint id, or ``None`` for legacy models."""
        manifest = load_training_manifest(Path(model.path))
        return manifest.default_checkpoint_id if manifest is not None else None

    @classmethod
    def get_checkpoints(cls, model: Model) -> list[ModelCheckpointDetail]:
        """List checkpoints registered in ``training-manifest.json`` along with their exports and actions."""
        model_path = Path(model.path)
        manifest = load_training_manifest(model_path)
        if manifest is None:
            return []

        kind_order = {"milestone": 0, "teacher": 1, "final": 2}
        items: list[ModelCheckpointDetail] = []
        for entry in manifest.checkpoints:
            try:
                checkpoint_dir = resolve_checkpoint_dir(model_path, entry.id)
                checkpoint_file = checkpoint_dir / CHECKPOINT_NAME
                if checkpoint_file.is_symlink() or not checkpoint_file.is_file():
                    continue
                size_bytes = checkpoint_file.stat().st_size
            except (OSError, ValueError):
                continue
            items.append(
                ModelCheckpointDetail(
                    id=entry.id,
                    label=entry.label,
                    kind=entry.kind,
                    is_default=entry.id == manifest.default_checkpoint_id,
                    epoch=entry.epoch,
                    step=entry.step,
                    percentage=entry.percentage,
                    snapflow=entry.snapflow,
                    size_bytes=size_bytes,
                    created_at=entry.created_at,
                    exports=cls.get_backend_details(model, checkpoint_id=entry.id),
                    available_actions=cls.get_export_actions(model, checkpoint_id=entry.id),
                )
            )
        items.sort(key=lambda item: (kind_order.get(item.kind, 0), item.step or 0, item.epoch or 0, item.id))
        return items

    async def delete_checkpoint(self, model_id: UUID, checkpoint_id: str) -> None:
        """Delete one non-default checkpoint directory (weights and exports) from a model."""
        from services.model_export_service import ModelExportService

        try:
            await self.session.execute(update(ModelDB).where(ModelDB.id == str(model_id)).values(id=ModelDB.id))
            model = await self.get_model_by_id(model_id)
            jobs = await self.session.execute(
                select(JobDB.id, JobDB.status).where(
                    JobDB.type == "model_export",
                    JobDB.status.in_(("pending", "running", "completed")),
                    func.json_extract(JobDB.payload, "$.model_id") == str(model_id),
                )
            )
            if any(
                status != "completed" or ModelExportService.staging(UUID(job_id)).exists() for job_id, status in jobs
            ):
                raise ResourceInUseError(
                    ResourceType.MODEL, model_id, "Wait for this model's export jobs to finish before removing files."
                )

            validated_id = validate_checkpoint_id(checkpoint_id)
            model_path = Path(model.path)
            manifest = load_training_manifest(model_path)
            if manifest is None or manifest.get_checkpoint(validated_id) is None:
                raise ResourceNotFoundError(ResourceType.MODEL, f"{model_id}/checkpoints/{validated_id}")
            if validated_id == manifest.default_checkpoint_id:
                raise InvalidResourceError("Model", "Cannot delete the default checkpoint")

            checkpoint_dir = resolve_checkpoint_dir(model_path, validated_id)
            if checkpoint_dir.is_dir():
                _ = tuple(FileTree(checkpoint_dir).files())
                shutil.rmtree(checkpoint_dir)
            updated = manifest.model_copy(
                update={"checkpoints": [entry for entry in manifest.checkpoints if entry.id != validated_id]}
            )
            write_training_manifest(model_path, updated)
            await self.session.commit()
        except ValueError as exc:
            await self.session.rollback()
            raise InvalidResourceError("Model", str(exc)) from exc
        except Exception:
            await self.session.rollback()
            raise

    @staticmethod
    def get_hparams(model: Model) -> dict | None:
        """Read training hyperparameters from the model directory.

        Looks for ``version_0/hparams.yaml`` (written by Lightning's CSVLogger).
        """
        hparams_path = Path(model.path) / "version_0" / "hparams.yaml"
        if not hparams_path.is_file():
            return None
        with hparams_path.open() as f:
            return yaml.safe_load(f)

    @staticmethod
    def get_training_summary(training_job: TrainJob | None) -> TrainingSummary | None:
        """Extract a summary of training configuration from a training job.

        This merges fields from the job's payload (batch size, precision, etc.)
        with computed values like training duration.
        """
        if training_job is None:
            return None

        payload = training_job.payload
        device_type = str(payload.device.type) if payload.device is not None else None
        lora_enabled = payload.lora_enabled
        snapflow_distill_epochs = payload.snapflow_distill_epochs if payload.snapflow_enabled else None

        return TrainingSummary(
            max_epochs=payload.max_epochs,
            max_steps=payload.max_steps,
            batch_size=payload.batch_size,
            precision=str(payload.precision),
            compile_model=payload.compile_model,
            augment_images=payload.augment_images,
            val_split=payload.val_split,
            auto_scale_batch_size=payload.auto_scale_batch_size,
            num_workers=payload.num_workers,
            device_type=device_type,
            lora_enabled=lora_enabled,
            lora_rank=payload.lora_rank if lora_enabled else None,
            lora_alpha=payload.lora_alpha if lora_enabled else None,
            lora_dropout=payload.lora_dropout if lora_enabled else None,
            lora_use_dora=payload.lora_use_dora if lora_enabled else None,
            snapflow_enabled=payload.snapflow_enabled,
            snapflow_distill_epochs=snapflow_distill_epochs,
            extra_checkpoints=None if payload.extra_checkpoints.is_empty else payload.extra_checkpoints,
        )
