import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from fastapi.exceptions import HTTPException
from fastapi.responses import FileResponse
from physicalai.config import Config
from physicalai.export.backends import ExportBackend
from pydantic import BaseModel, StringConstraints
from sse_starlette import EventSourceResponse
from starlette import status
from starlette.background import BackgroundTask

from api.dependencies import (
    AsyncSessionDep,
    EnvironmentServiceDep,
    get_dataset_service,
    get_job_service,
    get_model_download_service,
    get_model_metrics_service,
    get_model_service,
    get_robot_catalog_service,
    get_robot_client_factory,
    get_robot_manager_service,
    get_runtime_session_registry,
)
from api.robot_simulation import resolve_export_cameras
from api.utils import safe_archive_name
from exceptions import ResourceNotFoundError, ResourceType
from internal_datasets.utils import get_internal_read_dataset
from robots.robot_client_factory import RobotClientFactory
from runtime_session.registry import RuntimeSessionRegistry
from schemas import Model, ModelDetailResponse
from schemas.job import ModelExportJob, TrainJob
from schemas.job_response import JobResponse
from schemas.model import ModelExportAction
from schemas.model_export import ExportPackage, VariantId, VariantRequest
from schemas.runtime_session import ExecutionConfig
from services import DatasetService, JobService, ModelDownloadService, ModelMetricsService, ModelService
from services.environment_service import EnvironmentService
from services.model_export_service import ModelExportService
from services.runtime_export import (
    RUNTIME_FPS,
    build_runtime_config,
    policy_source_fragment,
    rtc_launcher_source,
    runtime_config_change_me,
    runtime_export_readme,
)

router = APIRouter(prefix="/api/models", tags=["Models"])


async def _runtime_recipe_texts(  # noqa: PLR0913 - the download endpoint's dependencies
    *,
    model: Model,
    environment_id: UUID,
    backend: ExportBackend,
    device: str,
    task: str | None,
    environment_service: EnvironmentService,
    robot_client_factory: RobotClientFactory,
    request: Request,
    variant: VariantId = "original",
    execution: ExecutionConfig | None = None,
) -> tuple[str, str]:
    """Build runtime.yaml and README for a model download that includes a recipe."""
    if backend.value not in model.available_backends:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Backend '{backend.value}' is not available for this model.",
        )

    environment = await environment_service.get_environment_by_id(model.project_id, environment_id)
    if len(environment.robots) != 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Runtime export requires exactly one follower robot",
        )

    try:
        package = ExportPackage(ModelService.resolve_export(model, backend.value, variant), backend.value, variant)
        if execution is not None and execution.mode == "rtc" and not package.info.rtc_enabled:
            raise ValueError("RTC execution requires an RTC-capable export")
        fragment = policy_source_fragment(
            export_dir=f"./exports/{backend.value}",
            backend=backend.value,
            device=device,
            task=(task.strip() or None) if task else None,
            execution=execution,
            chunk_size=package.chunk_size,
        )
        document = await build_runtime_config(
            follower=environment.robots[0].robot,
            leader=None,
            cameras=await resolve_export_cameras(
                request, environment_service.session, model.project_id, environment.cameras
            ),
            robot_factory=robot_client_factory,
            fps=RUNTIME_FPS,
            allow_stored_port=True,
            action_source=fragment,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    unresolved = runtime_config_change_me(document)
    comments = "".join(f"# CHANGE_ME: replace machine-specific device path {path}\n" for path in unresolved)
    return comments + Config.from_dict(document).to_yaml(), runtime_export_readme(document, unresolved=unresolved)


@router.get("/{model_id}")
async def get_model_by_id(
    model_id: UUID,
    model_service: Annotated[ModelService, Depends(get_model_service)],
    job_service: Annotated[JobService, Depends(get_job_service)],
) -> ModelDetailResponse:
    """Get model by id with per-backend export details and training job info."""
    model = await model_service.get_model_by_id(model_id)
    exports = model_service.get_backend_details(model)
    hparams = model_service.get_hparams(model)

    training_job: TrainJob | None = None
    if model.train_job_id is not None:
        job = await job_service.get_job_by_id(model.train_job_id)
        training_job = job if isinstance(job, TrainJob) else None

    training_summary = model_service.get_training_summary(training_job)

    return ModelDetailResponse(
        model=model,
        exports=exports,
        training_summary=training_summary,
        hparams=hparams,
        available_actions=ModelService.get_export_actions(model),
    )


@router.post("/{model_id}/optimize", status_code=status.HTTP_202_ACCEPTED, response_model=JobResponse)
async def optimize_model(model_id: UUID, session: AsyncSessionDep) -> ModelExportJob:
    """Queue symmetric INT8 weight compression of the original OpenVINO export."""
    return await ModelExportService(session).submit(
        model_id, ModelExportAction(backend="openvino", operation="int8_sym")
    )


@router.post("/{model_id}/exports/{backend}", status_code=status.HTTP_202_ACCEPTED, response_model=JobResponse)
async def export_model_backend(model_id: UUID, backend: ExportBackend, session: AsyncSessionDep) -> ModelExportJob:
    """Export the stored checkpoint to a missing supported backend."""
    return await ModelExportService(session).submit(
        model_id, ModelExportAction.model_validate({"backend": backend.value, "operation": "export"})
    )


@router.post("/{model_id}/exports/{backend}/variants", status_code=status.HTTP_202_ACCEPTED, response_model=JobResponse)
async def create_model_variant(
    model_id: UUID, backend: ExportBackend, payload: VariantRequest, session: AsyncSessionDep
) -> ModelExportJob:
    """Create an RTC-capable or INT8 format without changing its source export."""
    if backend != ExportBackend.OPENVINO:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="RTC and INT8 formats require OpenVINO")
    return await ModelExportService(session).submit(
        model_id, ModelExportAction(backend=backend, **payload.model_dump())
    )


@router.delete("/{model_id}/exports/{backend}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_model_backend(
    model_id: UUID,
    backend: ExportBackend,
    session: AsyncSessionDep,
    registry: Annotated[RuntimeSessionRegistry, Depends(get_runtime_session_registry)],
) -> None:
    """Remove a backend and all its variants without removing the checkpoint."""
    with registry.deleting_model_export(model_id, backend.value):
        await ModelService(session).delete_export(model_id, backend.value)


@router.delete("/{model_id}/exports/{backend}/variants/{variant}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_model_variant(
    model_id: UUID,
    backend: ExportBackend,
    variant: VariantId,
    session: AsyncSessionDep,
    registry: Annotated[RuntimeSessionRegistry, Depends(get_runtime_session_registry)],
) -> None:
    """Remove just one export, preserving the backend's other variants."""
    with registry.deleting_model_export(model_id, backend.value, variant):
        await ModelService(session).delete_export(model_id, backend.value, variant)


class ModelNameUpdate(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


@router.patch("/{model_id}")
async def update_model(
    model_id: UUID,
    payload: ModelNameUpdate,
    model_service: Annotated[ModelService, Depends(get_model_service)],
) -> Model:
    """Update a model's display name without changing its files or training history."""
    model = await model_service.get_model_by_id(model_id)
    return await model_service.update_model(model, payload.model_dump())


@router.get("/{model_id}/tasks")
async def get_tasks_of_model(
    model_id: UUID,
    model_service: Annotated[ModelService, Depends(get_model_service)],
    dataset_service: Annotated[DatasetService, Depends(get_dataset_service)],
) -> list[str]:
    """Get availabe tasks for model."""
    model = await model_service.get_model_by_id(model_id)
    if model.dataset_id is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model has no dataset associated.")
    dataset = await dataset_service.get_dataset_by_id(model.dataset_id)
    return get_internal_read_dataset(dataset).get_tasks()


@router.get("/{model_id}/download")
async def model_download_endpoint(
    model_id: UUID,
    model_service: Annotated[ModelService, Depends(get_model_service)],
    model_download_service: Annotated[ModelDownloadService, Depends(get_model_download_service)],
    include_snapshot: bool = False,
) -> FileResponse:
    """Download model folder as a zip archive.

    By default the dataset snapshot that was used for training is excluded
    from the archive.  Pass ``include_snapshot=true`` to include it.
    """
    model = await model_service.get_model_by_id(model_id)
    model_path = Path(model.path).resolve()

    if not model_path.exists() or not model_path.is_dir():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model path not found.")

    archive_path = await asyncio.to_thread(
        model_download_service.create_model_archive,
        model_path,
        include_snapshot=include_snapshot,
    )
    filename = f"{safe_archive_name(model.name, fallback='model')}.zip"
    return FileResponse(
        archive_path,
        media_type="application/zip",
        filename=filename,
        background=BackgroundTask(archive_path.unlink, missing_ok=True),
    )


@router.get("/{model_id}/exports/{backend}/download")
async def download_model_backend(  # noqa: PLR0913
    request: Request,
    model_id: UUID,
    backend: ExportBackend,
    model_service: Annotated[ModelService, Depends(get_model_service)],
    model_download_service: Annotated[ModelDownloadService, Depends(get_model_download_service)],
    environment_service: EnvironmentServiceDep,
    environment_id: UUID | None = None,
    device: str | None = None,
    task: str | None = None,
    variant: VariantId = "original",
    execution_mode: Literal["sync", "async", "rtc"] = "sync",
    execution_horizon: Annotated[int, Query(ge=1)] = 1,
    max_guidance_weight: Annotated[float, Query(ge=0, allow_inf_nan=False)] = 5.0,
) -> FileResponse:
    """Download a single backend export as a zip archive.

    Pass ``environment_id`` and ``device`` to include ``runtime.yaml`` and a
    README so the zip runs with ``physicalai run``. Weights stay under
    ``exports/<backend>/`` so the recipe's ``export_dir`` resolves.
    """
    model = await model_service.get_model_by_id(model_id)
    if backend.value not in model.available_backends:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Backend '{backend.value}' is not available for this model.",
        )

    export_dir = ModelService.resolve_export(model, backend.value, variant)
    if not export_dir.is_dir():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Export directory for backend '{backend.value}' not found on disk.",
        )

    if environment_id is None:
        archive_path = await asyncio.to_thread(model_download_service.create_backend_archive, export_dir, backend.value)
        filename = f"{safe_archive_name(model.name, fallback='model')}_{backend.value}.zip"
    else:
        if device is None or not device.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Runtime export requires device",
            )
        # Resolve hardware only when building a recipe. FastAPI would otherwise
        # require a live robot manager for weights-only downloads too.
        factory_override = request.app.dependency_overrides.get(get_robot_client_factory)
        if factory_override is not None:
            robot_client_factory = factory_override()
        else:
            robot_client_factory = get_robot_client_factory(
                get_robot_manager_service(request),
                get_robot_catalog_service(),
            )
        runtime_yaml, readme = await _runtime_recipe_texts(
            model=model,
            environment_id=environment_id,
            backend=backend,
            device=device,
            task=task,
            environment_service=environment_service,
            robot_client_factory=robot_client_factory,
            request=request,
            variant=variant,
            execution=ExecutionConfig(
                mode=execution_mode, execution_horizon=execution_horizon, max_guidance_weight=max_guidance_weight
            ),
        )
        archive_path = await asyncio.to_thread(
            model_download_service.create_runtime_export,
            export_dir,
            backend.value,
            runtime_yaml=runtime_yaml,
            readme=readme,
            rtc_launcher=rtc_launcher_source() if execution_mode == "rtc" else None,
        )
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        filename = f"studio-runtime-{safe_archive_name(model.name, fallback='model')}-{stamp}.zip"

    return FileResponse(
        archive_path,
        media_type="application/zip",
        filename=filename,
        background=BackgroundTask(archive_path.unlink, missing_ok=True),
    )


@router.get("/{model_id}/metrics")
async def stream_metrics(
    model_id: UUID,
    model_service: Annotated[ModelService, Depends(get_model_service)],
    model_metrics_service: Annotated[ModelMetricsService, Depends(get_model_metrics_service)],
) -> EventSourceResponse:
    """Get an EventSourceResponse from the metrics of a model."""
    model = await model_service.get_model_by_id(model_id)
    metrics_path = await model_metrics_service.get_model_metrics_path(model)
    if metrics_path.exists():
        return EventSourceResponse(model_metrics_service.tail_csv_file(metrics_path))
    return EventSourceResponse(model_metrics_service.empty_metrics_stream())


@router.delete("/{model_id}")
async def remove_model(
    model_id: UUID,
    model_service: Annotated[ModelService, Depends(get_model_service)],
) -> None:
    """Fetch all projects."""
    model = await model_service.get_model_by_id(model_id)
    if model is None:
        raise ResourceNotFoundError(ResourceType.MODEL, model_id)
    await model_service.delete_model(model)
