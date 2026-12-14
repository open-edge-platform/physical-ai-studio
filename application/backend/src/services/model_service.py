import asyncio
import csv
import math
import re
import shutil
import threading
from datetime import UTC, datetime
from importlib.util import find_spec
from pathlib import Path
from uuid import UUID, uuid4

import yaml
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from db.schema import JobDB, ModelDB
from exceptions import (
    InsufficientDiskSpaceError,
    InvalidResourceError,
    ResourceInUseError,
    ResourceNotFoundError,
    ResourceType,
)
from repositories import ModelRepository, SnapshotRepository
from schemas.job import ExportBackend, TrainJob
from schemas.model import (
    SNAPFLOW_PROPERTY,
    BackendExportDetail,
    BackendIOSpec,
    ExportVariantDetail,
    Model,
    ModelCheckpointInfo,
    ModelExportAction,
    TrainingSummary,
)
from schemas.model_export import ExportPackage, VariantId
from settings import get_settings
from training.job import CHECKPOINT_NAME, CHECKPOINTS_DIRNAME, SNAPFLOW_CHECKPOINT_PREFIX
from utils.filesystem import FileTree

_CHECKPOINT_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.ckpt$")
_COPY_CHUNK_BYTES = 8 * 1024 * 1024
_PCT_CHECKPOINT_RE = re.compile(
    rf"^(?:{re.escape(SNAPFLOW_CHECKPOINT_PREFIX)})?pct-(\d+)-epoch-(\d+)-step-(\d+)\.ckpt$"
)
_EPOCH_CHECKPOINT_RE = re.compile(rf"^(?:{re.escape(SNAPFLOW_CHECKPOINT_PREFIX)})?epoch-(\d+)-step-(\d+)\.ckpt$")
_STEP_CHECKPOINT_RE = re.compile(rf"^(?:{re.escape(SNAPFLOW_CHECKPOINT_PREFIX)})?step-(\d+)-epoch-(\d+)\.ckpt$")


class _CopyCancelledError(Exception):
    """Internal signal raised when an in-flight checkpoint copy is cancelled."""


def _copy_file_cancellable(source: Path, destination: Path, cancel_event: threading.Event) -> None:
    """Copy ``source`` to ``destination`` in chunks, aborting promptly when cancelled."""
    with source.open("rb") as src, destination.open("wb") as dst:
        while True:
            if cancel_event.is_set():
                raise _CopyCancelledError
            chunk = src.read(_COPY_CHUNK_BYTES)
            if not chunk:
                break
            dst.write(chunk)
    shutil.copystat(source, destination)


def _copy_metrics_up_to_step(
    source: Path,
    destination: Path,
    max_step: int,
    cancel_event: threading.Event,
) -> None:
    """Copy a Lightning ``metrics.csv`` keeping only rows with ``step <= max_step``."""
    with source.open(encoding="utf-8", newline="") as src:
        reader = csv.reader(src)
        header = next(reader, None)
        if not header or "step" not in header:
            return
        step_index = header.index("step")
        rows: list[list[str]] = []
        for row in reader:
            if cancel_event.is_set():
                raise _CopyCancelledError
            if step_index >= len(row):
                continue
            raw_step = row[step_index].strip()
            if not raw_step:
                continue
            try:
                step = float(raw_step)
            except ValueError:
                continue
            if math.isfinite(step) and step <= max_step:
                rows.append(row)
    if not rows:
        return
    if cancel_event.is_set():
        raise _CopyCancelledError
    destination.parent.mkdir(exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as dst:
        writer = csv.writer(dst)
        writer.writerow(header)
        writer.writerows(rows)


def _copy_promoted_files(
    checkpoint_path: Path,
    source_logs: Path,
    target_dir: Path,
    checkpoint_step: int | None,
    cancel_event: threading.Event,
    state_lock: threading.Lock,
    copy_finished: list[bool],
) -> None:
    """Copy a milestone checkpoint and truncated logs into ``target_dir`` on a worker thread."""
    try:
        target_dir.mkdir(parents=True, exist_ok=False)
        _copy_file_cancellable(checkpoint_path, target_dir / CHECKPOINT_NAME, cancel_event)
        if source_logs.is_dir():
            target_logs = target_dir / "version_0"
            hparams = source_logs / "hparams.yaml"
            if hparams.is_file() and not hparams.is_symlink():
                target_logs.mkdir(exist_ok=True)
                _copy_file_cancellable(hparams, target_logs / "hparams.yaml", cancel_event)
            metrics = source_logs / "metrics.csv"
            if checkpoint_step is not None and metrics.is_file() and not metrics.is_symlink():
                _copy_metrics_up_to_step(metrics, target_logs / "metrics.csv", checkpoint_step, cancel_event)
        with state_lock:
            if cancel_event.is_set():
                raise _CopyCancelledError
            copy_finished[0] = True
    except BaseException:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise


def _checkpoint_info(path: Path) -> ModelCheckpointInfo:
    """Build display metadata for a milestone checkpoint file."""
    filename = path.name
    epoch: int | None = None
    step: int | None = None
    percentage: int | None = None
    label = path.stem

    if match := _PCT_CHECKPOINT_RE.match(filename):
        percentage, epoch, step = int(match.group(1)), int(match.group(2)), int(match.group(3))
        label = f"{percentage}% (epoch {epoch}, step {step})"
    elif match := _EPOCH_CHECKPOINT_RE.match(filename):
        epoch, step = int(match.group(1)), int(match.group(2))
        label = f"Epoch {epoch} (step {step})"
    elif match := _STEP_CHECKPOINT_RE.match(filename):
        step, epoch = int(match.group(1)), int(match.group(2))
        label = f"Step {step} (epoch {epoch})"

    stat = path.stat()
    return ModelCheckpointInfo(
        filename=filename,
        label=label,
        epoch=epoch,
        step=step,
        percentage=percentage,
        size_bytes=stat.st_size,
        created_at=datetime.fromtimestamp(stat.st_mtime, tz=UTC),
    )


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

    async def delete_export(self, model_id: UUID, backend: str, variant: VariantId | None = None) -> None:
        """Remove one export or an entire backend, keeping checkpoint and training data."""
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
            package = ExportPackage.for_model(Path(model.path), backend, variant or "original")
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
            backend_directory = ExportPackage.for_model(Path(model.path), backend).directory
            FileTree(backend_directory).prune_empty_directories()
            await self.session.commit()
        except ValueError as exc:
            await self.session.rollback()
            raise InvalidResourceError("Model", str(exc)) from exc
        except Exception:
            await self.session.rollback()
            raise

    @staticmethod
    def get_backend_details(model: Model) -> list[BackendExportDetail]:
        """Compute per-backend export details from the filesystem."""
        exports_dir = Path(model.path) / "exports"
        if not exports_dir.is_dir():
            return []
        grouped: dict[str, list[ExportVariantDetail]] = {}
        for (backend, variant), directory in sorted(model.export_packages().items()):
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
    def resolve_export(model: Model, backend: str, variant: VariantId = "original") -> Path:
        directory = model.export_packages().get((backend, variant))
        if directory is None:
            raise ResourceNotFoundError(ResourceType.MODEL, f"{model.id}/{backend}/{variant}")
        return directory

    @staticmethod
    def get_export_actions(model: Model) -> list[ModelExportAction]:
        packages = model.export_packages()
        actions = []
        original = packages.get(("openvino", "original"))
        if (
            original is not None
            and ("openvino", "int8") not in packages
            and ExportPackage(original, "openvino").info.weight_compression is None
        ):
            actions.append(ModelExportAction(backend=ExportBackend.OPENVINO, operation="int8_sym"))
        try:
            from training.job import resolve_checkpoint

            model_path = Path(model.path)
            checkpoint = FileTree(model_path).resolve(resolve_checkpoint(model_path).relative_to(model_path))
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
            destination = ExportPackage.for_model(Path(model.path), backend)
            if backend in supported and not destination.is_complete and find_spec(backend.value) is not None:
                actions.append(ModelExportAction(backend=backend, operation="export"))
        return actions

    @staticmethod
    def _resolve_checkpoint_file(model: Model, filename: str) -> tuple[Path, Path]:
        """Validate and resolve a milestone checkpoint file inside ``model.path / checkpoints``."""
        if not _CHECKPOINT_FILENAME_RE.match(filename):
            raise InvalidResourceError("Model", f"Invalid checkpoint filename: {filename!r}")
        try:
            checkpoints_dir = FileTree(Path(model.path)).resolve(Path(CHECKPOINTS_DIRNAME))
            checkpoint_path = FileTree(checkpoints_dir).resolve(Path(filename))
        except ValueError as exc:
            raise InvalidResourceError("Model", str(exc)) from exc
        if not checkpoint_path.is_file():
            raise ResourceNotFoundError(ResourceType.MODEL, f"{model.id}/checkpoints/{filename}")
        return checkpoints_dir, checkpoint_path

    @staticmethod
    def get_checkpoints(model: Model) -> list[ModelCheckpointInfo]:
        """List optional milestone checkpoints stored inside a model directory."""
        try:
            checkpoints_dir = FileTree(Path(model.path)).resolve(Path(CHECKPOINTS_DIRNAME))
        except ValueError:
            return []
        if not checkpoints_dir.is_dir():
            return []
        items: list[ModelCheckpointInfo] = []
        for path in checkpoints_dir.iterdir():
            if path.is_symlink() or not path.is_file() or not _CHECKPOINT_FILENAME_RE.match(path.name):
                continue
            try:
                items.append(_checkpoint_info(path))
            except OSError:
                continue
        items.sort(key=lambda item: (item.step or 0, item.epoch or 0, item.filename))
        return items

    async def promote_checkpoint(self, model_id: UUID, filename: str) -> Model:
        """Promote a saved milestone checkpoint into its own standalone Model entry.

        Copies the milestone checkpoint as ``model.ckpt`` (plus training logs and
        hparams when present) into a new model directory without modifying the
        source model or sharing its snapshot/training-job ownership.
        """
        source = await self.get_model_by_id(model_id)
        _, checkpoint_path = self._resolve_checkpoint_file(source, filename)
        info = _checkpoint_info(checkpoint_path)

        models_dir = get_settings().models_dir
        models_dir.mkdir(parents=True, exist_ok=True)
        required_bytes = info.size_bytes * 2
        if shutil.disk_usage(models_dir).free < required_bytes:
            raise InsufficientDiskSpaceError("Not enough disk space to create a model from this checkpoint")

        new_id = uuid4()
        target_dir = FileTree(models_dir).resolve(Path(str(new_id)))
        cancel_event = threading.Event()
        state_lock = threading.Lock()
        copy_finished = [False]
        try:
            await asyncio.to_thread(
                _copy_promoted_files,
                checkpoint_path,
                Path(source.path) / "version_0",
                target_dir,
                info.step,
                cancel_event,
                state_lock,
                copy_finished,
            )

            properties = dict(source.properties)
            if SNAPFLOW_PROPERTY in properties:
                properties[SNAPFLOW_PROPERTY] = filename.startswith(SNAPFLOW_CHECKPOINT_PREFIX)
            properties["source_checkpoint"] = filename

            suffix = f" ({info.label})"
            max_base = max(1, 255 - len(suffix))
            name = f"{source.name[:max_base]}{suffix}"[:255]

            promoted = Model(
                id=new_id,
                name=name,
                path=str(target_dir),
                policy=source.policy,
                properties=properties,
                project_id=source.project_id,
                dataset_id=source.dataset_id,
                snapshot_id=None,
                train_job_id=None,
                parent_model_id=source.id,
                version=source.version,
            )
            return await self.repo.save(promoted)
        except BaseException:
            with state_lock:
                cancel_event.set()
                should_cleanup = copy_finished[0]
            if should_cleanup:
                shutil.rmtree(target_dir, ignore_errors=True)
            raise

    async def delete_checkpoint(self, model_id: UUID, filename: str) -> None:
        """Delete one optional milestone checkpoint from a model directory."""
        source = await self.get_model_by_id(model_id)
        checkpoints_dir, checkpoint_path = self._resolve_checkpoint_file(source, filename)
        checkpoint_path.unlink()
        FileTree(checkpoints_dir).prune_empty_directories()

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
