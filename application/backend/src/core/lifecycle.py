import asyncio
import os
import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from loguru import logger

from api.dependencies import get_robot_catalog_service
from core.logging import setup_logging, setup_uvicorn_logging
from core.security import get_ssh_feature_availability
from db import get_async_db_session_ctx
from runtime_session.registry import RuntimeSessionRegistry
from runtime_session.store import sweep_stale_blocks
from schemas.remote_trainer import SshConnection
from services import remote_trainer_tunnel_manager
from services.camera_claims import CameraClaimRegistry
from services.event_processor import EventProcessor
from services.health_service import HealthService
from services.remote_trainer_service import RemoteTrainerService
from services.simulation_manager import SimulationManager
from settings import get_settings
from training.ddp import reap_orphaned_ddp_jobs
from training.ddp_entry import LOCAL_DDP_ENTRY_MODULE
from utils.multiprocessing import ensure_spawn_start_method
from utils.serial_robot_tools import RobotConnectionManager

from .scheduler import Scheduler


def _restart_argv_candidates() -> list[list[str]]:
    """Build candidate argv lists for re-executing the current server process."""
    candidates: list[list[str]] = []

    orig_argv = list(getattr(sys, "orig_argv", []) or [])
    if orig_argv and orig_argv[0]:
        candidates.append(orig_argv)

    python_argv = [sys.executable, *sys.argv]
    if python_argv[0] and python_argv not in candidates:
        candidates.append(python_argv)

    return candidates


def _restart_process() -> None:
    """Replace this process image after graceful application shutdown."""
    for argv in _restart_argv_candidates():
        executable = argv[0]
        try:
            if os.path.sep in executable:
                os.execv(executable, argv)  # noqa: S606  # nosec B606 - re-exec current process
            else:
                os.execvp(executable, argv)  # noqa: S606  # nosec B606 - re-execs this process with its own argv, not external input
        except OSError:
            logger.exception("Restart exec failed for argv={}", argv)


async def _start_remote_trainer_tunnels() -> None:
    """Best-effort background startup of configured SSH tunnels."""
    try:
        async with get_async_db_session_ctx() as session:
            remote_trainers = await RemoteTrainerService(session).list_remote_trainers()
        await remote_trainer_tunnel_manager.start_all(remote_trainers)
        if get_ssh_feature_availability().active:
            for trainer in remote_trainers:
                if isinstance(trainer.connection, SshConnection):
                    RemoteTrainerService._start_persistent_trainer_in_background(trainer, None)
    except Exception:
        logger.exception("Failed to start configured remote-trainer SSH tunnels")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """FastAPI lifespan context manager"""
    # Startup
    setup_logging()
    setup_uvicorn_logging()

    settings = get_settings()
    app.state.settings = settings
    app.state.health_service = HealthService()

    # Camera settings pinned by live runtime sessions in this API process.
    # In-memory on purpose: see CameraClaimRegistry. Keyed by fingerprint so
    # aliased project rows for the same physical device share one pin.
    app.state.camera_claim_registry = CameraClaimRegistry()
    app.state.runtime_session_registry = RuntimeSessionRegistry()

    # The one simulation Studio starts for a simulated robot. Owned by this
    # process, not a session worker, so it outlives sessions; stopped below.
    app.state.simulation_manager = SimulationManager(get_robot_catalog_service().registry)

    # Fail the SSH remote-trainer feature closed if it is bound to a
    # non-loopback address: the feature has no authentication model, so a
    # network-exposed instance would let anyone who can reach the API execute
    # code as root on every registered server. This never touches local or
    # direct-URL training - only routes/dependencies gated behind
    # `require_ssh_feature_active` (see `api.dependencies`) are affected.
    ssh_feature_availability = get_ssh_feature_availability()
    app.state.ssh_feature_availability = ssh_feature_availability
    if ssh_feature_availability.network_exposed:
        logger.critical(
            "SSH remote-trainer feature disabled at startup: {}. Bind the backend to a loopback "
            "address (127.0.0.1 or ::1) to use it.",
            ssh_feature_availability.reason,
        )

    logger.info(f"Starting {settings.app_name} application...")
    ensure_spawn_start_method()
    # No session is live yet, so any session block in shared memory is left over from a crash.
    sweep_stale_blocks()
    # No local DDP job is live yet, so any leftover torchrun ranks from a crash should release their GPUs.
    reap_orphaned_ddp_jobs(settings.cache_dir / "ddp", entry_module=LOCAL_DDP_ENTRY_MODULE)
    app_scheduler = Scheduler()
    app_scheduler.start_workers()

    app.state.scheduler = app_scheduler
    app.state.event_processor = EventProcessor(app_scheduler.event_queue)
    logger.info("Application startup completed")

    # Initialize RobotHardwareManager
    app.state.robot_manager = RobotConnectionManager()
    await app.state.robot_manager.find_robots()

    # Open the standing SSH tunnel for every configured direct trainer that
    # wants one. Backgrounded: SSH connect attempts can take seconds per
    # trainer and must not delay the server accepting requests.
    app.state.remote_trainer_tunnel_startup_task = asyncio.create_task(_start_remote_trainer_tunnels())

    yield

    # Shutdown
    logger.info(f"Shutting down {settings.app_name} application...")
    app.state.remote_trainer_tunnel_startup_task.cancel()
    await remote_trainer_tunnel_manager.stop_all()
    await app.state.simulation_manager.shutdown()

    # We might want to shutdown the hardware manager too, though releasing workers should handle it.
    # But a global cleanup is safe.
    # Ideally RobotHardwareManager would have a shutdown_all method too.
    # For now, we assume active workers unregistering will trigger releases.

    await app.state.runtime_session_registry.close_all()
    # Keep draining worker events while shutdown waits for child processes to exit.
    await asyncio.to_thread(app_scheduler.shutdown)
    app.state.event_processor.shutdown()
    logger.info("Application shutdown completed")

    if app.state.health_service.plugin_restart_required:
        _restart_process()
