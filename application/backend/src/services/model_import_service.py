import asyncio
import json
import shutil
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID, uuid4

from exceptions import InvalidArchiveError
from schemas import Model, TrainJob
from schemas.base_job import JobStatus
from schemas.dataset import Dataset
from schemas.job import LocalTrainJobPayload
from schemas.model_export import VARIANT_IDS
from settings import get_settings
from utils.model_manifest import EXPORT_BACKENDS, manifest_artifact, manifest_policy

# Imported models must retain the checkpoint needed to resume training. Logger
# artifacts are optional and deployment exports may target any supported backend.
_REQUIRED_FILES = ("model.ckpt",)


class ModelReader(Protocol):
    """Abstract reader for model files (ZIP archive or directory)."""

    def file_exists(self, path: str) -> bool:
        """Check if a file exists at the given relative path."""
        ...

    def read_json(self, path: str) -> dict[str, Any] | None:
        """Read and parse a JSON file. Returns None if not found or invalid."""
        ...


class DirectoryModelReader:
    """ModelReader implementation backed by a filesystem directory."""

    def __init__(self, root: Path) -> None:
        self._root = root

    def file_exists(self, path: str) -> bool:
        return (self._root / path).is_file()

    def read_json(self, path: str) -> dict[str, Any] | None:
        file_path = self._root / path
        if not file_path.is_file():
            return None
        try:
            with file_path.open(encoding="utf-8") as fobj:
                data = json.load(fobj)
        except (OSError, ValueError):
            return None
        if isinstance(data, dict):
            return data
        return None


class ModelImportService:
    def __init__(
        self,
        get_dataset: Callable[[UUID], Awaitable[Dataset]],
        persist_import: Callable[[TrainJob, Model], Awaitable[Model]],
    ) -> None:
        self._get_dataset = get_dataset
        self._persist_import = persist_import

    async def import_model_directory(
        self,
        *,
        source_dir: Path,
        project_id: UUID,
        dataset_id: UUID,
        model_name: str,
        move: bool = False,
        base_model_id: UUID | None = None,
        version: int = 1,
    ) -> Model:
        """Import a full model directory or a deployment ``exports`` directory."""
        if not source_dir.exists() or not source_dir.is_dir():
            raise InvalidArchiveError(f"Model directory does not exist: {source_dir}")

        settings = get_settings()
        dataset = await self._get_dataset(dataset_id)
        if dataset.project_id != project_id:
            raise InvalidArchiveError("Dataset does not belong to the specified project")

        model_dir = settings.models_dir / str(uuid4())

        reader = DirectoryModelReader(source_dir)
        source_is_exports_dir = self._is_exports_directory(reader)
        policy = self._inspect_model(reader, source_is_exports_dir=source_is_exports_dir)

        try:
            destination = model_dir / "exports" if source_is_exports_dir else model_dir
            if move:
                destination.parent.mkdir(parents=True, exist_ok=True)
                await asyncio.to_thread(shutil.move, str(source_dir), str(destination))
            else:
                await asyncio.to_thread(shutil.copytree, source_dir, destination)

            return await self._finalize_import(
                model_dir=model_dir,
                dataset=dataset,
                model_name=model_name,
                policy=policy,
                base_model_id=base_model_id,
                version=version,
            )
        except Exception:
            shutil.rmtree(model_dir, ignore_errors=True)
            raise

    async def _finalize_import(
        self,
        *,
        model_dir: Path,
        dataset: Dataset,
        model_name: str,
        policy: str,
        base_model_id: UUID | None,
        version: int,
    ) -> Model:
        """Create job, and model record after files are in place."""
        project_id = dataset.project_id
        dataset_id = dataset.id

        job = TrainJob(
            project_id=project_id,
            payload=LocalTrainJobPayload(
                project_id=project_id,
                dataset_id=dataset_id,
                policy=policy,
                model_name=model_name,
                max_steps=100,
                batch_size=1,
                auto_scale_batch_size=False,
                base_model_id=base_model_id,
                val_split=0.1,
                device=None,
            ),
            status=JobStatus.COMPLETED,
            message="Model import completed",
        )
        model = Model(
            id=UUID(model_dir.name),
            project_id=project_id,
            dataset_id=dataset_id,
            path=str(model_dir),
            name=model_name,
            # Imported models don't have a snapshot: the provided dataset may differ
            # from what was actually used for training (possibly on another machine).
            snapshot_id=None,
            policy=policy,
            properties={},
            train_job_id=job.id,
            parent_model_id=base_model_id,
            version=version,
            created_at=None,
        )
        return await self._persist_import(job, model)

    def _is_exports_directory(self, reader: ModelReader) -> bool:
        """Return whether the reader is rooted at an ``exports`` directory."""
        return any(
            reader.file_exists(f"{directory}/manifest.json")
            for backend in EXPORT_BACKENDS
            for directory in self._package_directories(backend)
        )

    @staticmethod
    def _package_directories(backend: str) -> list[str]:
        return [backend, *[f"{backend}/variants/{variant}" for variant in sorted(VARIANT_IDS - {"original"})]]

    def _inspect_model(self, reader: ModelReader, *, source_is_exports_dir: bool) -> str:
        """Validate model structure and infer policy (supports both checkpoint-tree and legacy layouts)."""
        from training.manifest import CHECKPOINT_NAME, CHECKPOINTS_DIRNAME, TRAINING_MANIFEST_NAME, TrainingManifest

        exports_prefix = ""
        if not source_is_exports_dir:
            if reader.file_exists(TRAINING_MANIFEST_NAME):
                manifest_data = reader.read_json(TRAINING_MANIFEST_NAME)
                if manifest_data is None:
                    raise InvalidArchiveError(f"Invalid '{TRAINING_MANIFEST_NAME}'")
                try:
                    training_manifest = TrainingManifest.model_validate(manifest_data)
                except ValueError as exc:
                    raise InvalidArchiveError(f"Invalid '{TRAINING_MANIFEST_NAME}': {exc}") from exc
                default_id = training_manifest.default_checkpoint_id
                required_checkpoint = f"{CHECKPOINTS_DIRNAME}/{default_id}/{CHECKPOINT_NAME}"
                if not reader.file_exists(required_checkpoint):
                    raise InvalidArchiveError(f"Model is missing required file '{required_checkpoint}'")
                exports_prefix = f"{CHECKPOINTS_DIRNAME}/{default_id}/exports/"
            else:
                for required in _REQUIRED_FILES:
                    if not reader.file_exists(required):
                        raise InvalidArchiveError(f"Model is missing required file '{required}'")
                exports_prefix = "exports/"

        packages = (
            (backend, directory) for backend in EXPORT_BACKENDS for directory in self._package_directories(backend)
        )
        for backend, directory in packages:
            manifest_path = f"{exports_prefix}{directory}/manifest.json"
            if not reader.file_exists(manifest_path):
                continue
            manifest = self._read_manifest(reader, manifest_path)
            try:
                self._validate_backend_artifact(
                    manifest,
                    reader,
                    backend,
                    manifest_path,
                )
                return manifest_policy(manifest, manifest_path)
            except ValueError as exc:
                raise InvalidArchiveError(str(exc)) from exc

        raise InvalidArchiveError("Model is missing a supported export manifest under 'exports/'")

    def _read_manifest(self, reader: ModelReader, path: str) -> dict[str, Any]:
        """Read and validate a manifest JSON file."""
        data = reader.read_json(path)
        if data is None:
            raise InvalidArchiveError(f"Model is missing required file '{path}'")
        if data.get("format") != "policy_package":
            raise InvalidArchiveError(f"Manifest '{path}' must declare format='policy_package'")
        return data

    def _validate_backend_artifact(
        self,
        manifest: dict[str, Any],
        reader: ModelReader,
        backend: str,
        manifest_path: str,
    ) -> None:
        """Validate that a manifest references an existing backend artifact."""
        artifact = manifest_artifact(manifest, backend, manifest_path)
        artifact_path = (Path(manifest_path).parent / artifact).as_posix()
        if not reader.file_exists(artifact_path):
            raise InvalidArchiveError(f"Manifest '{manifest_path}' references missing {backend} artifact '{artifact}'")
