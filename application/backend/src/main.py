# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import Response
from starlette.middleware.base import RequestResponseEndpoint

from api.camera import router as camera_router
from api.camera_catalog import router as camera_catalog_router
from api.dataset import router as dataset_router
from api.dataset_cleaned_copy import router as dataset_cleaned_copy_router
from api.dataset_import import router as imports_router
from api.dependencies import HealthServiceDep
from api.environments import router as project_environments_router
from api.hardware import router as hardware_router
from api.job import router as job_router
from api.logs import router as logs_router
from api.models import router as models_router
from api.plugins import router as plugins_router
from api.policies import router as policies_router
from api.project import router as project_router
from api.project_camera import router as project_cameras_router
from api.remote_servers import router as remote_servers_router
from api.remote_trainers import router as remote_trainers_router
from api.robot_catalog import router as robot_catalog_router
from api.robot_observations import router as robot_observations_router
from api.robot_setup import router as robot_setup_router
from api.robot_simulation import router as robot_simulation_router
from api.robot_zero_calibration import router as robot_zero_calibration_router
from api.robots import router as project_robots_router
from api.runtime_sessions import router as runtime_sessions_router
from api.runtime_ws import router as runtime_ws_router
from api.settings import router as settings_router
from api.simulation import router as simulation_router
from api.simulation_proxy import router as simulation_proxy_router
from api.system import system_router
from api.webui import SPAStaticFiles
from core.lifecycle import lifespan
from exception_handlers import register_application_exception_handlers
from middleware.upload_size_guard import upload_size_guard_middleware
from settings import get_settings
from utils.multiprocessing import ensure_spawn_start_method

settings = get_settings()
app = FastAPI(
    title=settings.app_name,
    openapi_url=settings.openapi_url,
    version=settings.version,
    description=settings.description,
    lifespan=lifespan,
)

app.include_router(project_router)
app.include_router(project_robots_router)
app.include_router(robot_catalog_router)
app.include_router(project_cameras_router)
app.include_router(robot_setup_router)
app.include_router(robot_zero_calibration_router)
app.include_router(robot_observations_router)
app.include_router(runtime_ws_router)
app.include_router(runtime_sessions_router)
app.include_router(project_environments_router)
app.include_router(hardware_router)
app.include_router(camera_router)
app.include_router(camera_catalog_router)
app.include_router(dataset_router)
app.include_router(dataset_cleaned_copy_router)
app.include_router(remote_trainers_router)
app.include_router(remote_servers_router)
app.include_router(settings_router)
app.include_router(simulation_router)
app.include_router(robot_simulation_router)
app.include_router(simulation_proxy_router)
app.include_router(models_router)
app.include_router(policies_router)
app.include_router(plugins_router)
app.include_router(job_router)
app.include_router(imports_router)
app.include_router(logs_router)
app.include_router(system_router)

register_application_exception_handlers(app)


@app.middleware("http")
async def _upload_size_guard(request: Request, call_next: RequestResponseEndpoint) -> Response:
    return await upload_size_guard_middleware(request, call_next)


@app.get("/api/health")
async def health_check(response: Response, health_service: HealthServiceDep) -> dict[str, str | bool]:
    """Health check endpoint."""
    response.headers["Cache-Control"] = "no-store"
    health_service.refresh_plugin_restart_required()
    return {
        "status": "healthy",
        "instance_id": health_service.instance_id,
        "restart_required": health_service.plugin_restart_required,
    }


# In docker deployment, the UI is built and served statically
if (
    settings.static_files_dir
    and Path(settings.static_files_dir).is_dir()
    and (Path(settings.static_files_dir) / "index.html").exists()
):
    static_files = SPAStaticFiles(directory=Path(settings.static_files_dir), html=True)

    app.mount("/", static_files, name="webui")

if __name__ == "__main__":
    ensure_spawn_start_method()
    uvicorn_port = int(os.environ.get("HTTP_SERVER_PORT", settings.port))
    uvicorn.run(app, host=settings.host, port=uvicorn_port)
