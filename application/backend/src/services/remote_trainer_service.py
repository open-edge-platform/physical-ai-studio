import asyncio
import errno
import socket
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from time import perf_counter
from uuid import UUID, uuid4

import httpx
from loguru import logger
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from core.security import get_ssh_feature_availability
from db.schema import JobDB
from exceptions import (
    InvalidResourceError,
    ResourceAlreadyExistsError,
    ResourceInUseError,
    ResourceNotFoundError,
    ResourceType,
    SshAgentRequiredError,
    SshAuthenticationError,
    SshConnectionError,
    SshFeatureDisabledError,
    SshHostKeyMismatchError,
    SshHostKeyUnknownError,
)
from repositories.remote_trainer_repo import RemoteTrainerRepository
from schemas.base_job import JobStatus, JobType
from schemas.hardware import DeviceInfo, DeviceType, StorageInfo
from schemas.remote_trainer import (
    AwsBatchConnection,
    HealthStatus,
    ModalConnection,
    RemoteTrainer,
    RemoteTrainerConnectionMode,
    RemoteTrainerCreate,
    RemoteTrainerHealth,
    RemoteTrainerUpdate,
    SshConnection,
)
from services import remote_trainer_tunnel_manager
from services.aws_batch import batch_policy_catalog, probe_aws_batch
from services.modal.cleanup import cleanup_modal_target
from services.modal.deployment import forget_modal_deployment, modal_deployment_health
from services.modal.training import modal_policy_catalog, probe_modal, require_modal_loopback
from services.ssh import host_installer, persistent_trainer
from services.ssh.transport import SshTransport
from training.policy_catalog import PolicyCatalog

_HEALTH_CHECK_TIMEOUT_S = 5.0

# RemoteTrainerService is instantiated fresh per request (see
# api.dependencies.get_remote_trainer_service), so an instance-level cache
# can't prevent concurrent requests for the same trainer (multiple browser
# tabs/components polling at once) from each issuing their own /health,
# /devices, /storage round trip. Coalesce those into one in-flight probe per
# trainer, shared across requests via this module-level table.
_inflight_checks: dict[UUID, asyncio.Task[RemoteTrainerHealth]] = {}

# Background trainer-container launches (see `_start_persistent_trainer_in_background`),
# kept referenced so asyncio never garbage-collects a task mid-flight.
_background_launches: dict[UUID, asyncio.Task[None]] = {}
# Installation/reboot state is process-local; persist jobs if setup must survive Studio restarts.
_background_installs: dict[UUID, asyncio.Task[None]] = {}
# One process-wide lock serializes brief setup/job submissions; use per-trainer locks if contention matters.
_setup_lock = asyncio.Lock()
# Serialize local-port selection through tunnel binding across requests in this process.
_port_allocation_lock = asyncio.Lock()


def _local_port_conflict(port: int | None) -> ResourceAlreadyExistsError:
    return ResourceAlreadyExistsError(
        "Local port",
        f"{port} is already in use on this Studio host. "
        "Choose another local port under Advanced settings or leave it blank to assign one automatically.",
    )


class RemoteTrainerService:
    """Manage configured remote trainer endpoints."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.repo = RemoteTrainerRepository(session)

    async def list_remote_trainers(self) -> list[RemoteTrainer]:
        """Return configured endpoints ordered by their creation time."""
        return await self.repo.list_ordered()

    async def get_remote_trainer(self, remote_trainer_id: UUID) -> RemoteTrainer:
        """Return one configured endpoint or raise a not-found error."""
        remote_trainer = await self.repo.get_by_id(remote_trainer_id)
        if remote_trainer is None:
            raise ResourceNotFoundError(ResourceType.REMOTE_TRAINER, str(remote_trainer_id))
        return remote_trainer

    async def get_policy_catalog(self, remote_trainer_id: UUID) -> PolicyCatalog:
        """Ask the registered trainer what its own Python environment can train."""
        trainer = await self.get_remote_trainer(remote_trainer_id)
        if isinstance(trainer.connection, AwsBatchConnection):
            return batch_policy_catalog(trainer.connection)
        if isinstance(trainer.connection, ModalConnection):
            return modal_policy_catalog()
        try:
            async with httpx.AsyncClient(timeout=10, follow_redirects=False, trust_env=False) as client:
                response = await client.get(f"{str(trainer.url).rstrip('/')}/policies")
                response.raise_for_status()
                return PolicyCatalog.model_validate(response.json())
        except (httpx.HTTPError, ValueError) as exc:
            raise InvalidResourceError("remote trainer", "Cannot verify available policies") from exc

    async def check_remote_trainer(self, remote_trainer_id: UUID) -> RemoteTrainerHealth:
        """Check a configured trainer's liveness and available compute devices.

        Concurrent callers (multiple browser tabs, or the trainers table and a
        training dialog both polling the same trainer) share one in-flight
        probe instead of each triggering their own /health, /devices,
        /storage round trip against the trainer.
        """
        remote_trainer = await self.get_remote_trainer(remote_trainer_id)
        task = _inflight_checks.get(remote_trainer_id)
        if task is None:
            task = asyncio.ensure_future(self._probe_remote_trainer(remote_trainer_id, remote_trainer))
            _inflight_checks[remote_trainer_id] = task

            def _clear_inflight(done: asyncio.Task[RemoteTrainerHealth], trainer_id: UUID = remote_trainer_id) -> None:
                if _inflight_checks.get(trainer_id) is done:
                    del _inflight_checks[trainer_id]

            task.add_done_callback(_clear_inflight)
        return await task

    @staticmethod
    async def _probe_remote_trainer(remote_trainer_id: UUID, remote_trainer: RemoteTrainer) -> RemoteTrainerHealth:
        """Probe a trainer's /health, /devices, /storage once and build its health report.

        If this trainer's persistent container is still being launched in the
        background (see `RemoteTrainerService._start_persistent_trainer_in_background`),
        nothing is listening on the tunnel yet - dialing it would just read as
        a generic "unreachable" failure. Reporting the actual in-progress phase
        instead skips a probe that cannot succeed and tells the user their save
        is working, not broken.
        """
        checked_at = datetime.now(UTC)
        if isinstance(remote_trainer.connection, AwsBatchConnection):
            return await probe_aws_batch(remote_trainer_id, remote_trainer.connection, checked_at)
        if isinstance(remote_trainer.connection, ModalConnection):
            deployment = modal_deployment_health(remote_trainer_id)
            if deployment is not None:
                return deployment
            return await probe_modal(remote_trainer_id, remote_trainer.connection, checked_at)
        launch_phase = persistent_trainer.get_launch_phase(remote_trainer_id)
        if launch_phase is not None:
            return RemoteTrainerHealth(
                remote_trainer_id=remote_trainer_id,
                status="starting",
                checked_at=checked_at,
                latency_ms=None,
                devices=[],
                storage=None,
                reason_code=launch_phase,
            )
        if launch_failure := persistent_trainer.get_launch_failure(remote_trainer_id):
            return RemoteTrainerHealth(
                remote_trainer_id=remote_trainer_id,
                status="degraded",
                checked_at=checked_at,
                latency_ms=None,
                devices=[],
                storage=None,
                reason_code=launch_failure,
            )
        started = perf_counter()
        status, reason_code, devices, storage, capabilities = await RemoteTrainerService._probe_http(
            str(remote_trainer.url)
        )

        status, reason_code = RemoteTrainerService._require_managed_accelerator(
            remote_trainer, status, reason_code, devices
        )

        if status != "unreachable":
            persistent_trainer.mark_reachable(remote_trainer_id)
        elif persistent_trainer.is_within_startup_grace_period(remote_trainer_id):
            # A trainer whose launch attempt began recently is given the
            # benefit of the doubt: it may simply still be pulling its image
            # or warming up its own health endpoint, not genuinely broken.
            status, reason_code = "starting", "Waiting for the trainer container to come online"

        return RemoteTrainerHealth(
            remote_trainer_id=remote_trainer_id,
            status=status,
            checked_at=checked_at,
            latency_ms=round((perf_counter() - started) * 1000),
            devices=devices,
            storage=storage,
            reason_code=reason_code,
            capabilities=capabilities,
            issues=[] if status in {"healthy", "degraded"} else None,
        )

    @staticmethod
    async def _probe_http(
        url: str,
    ) -> tuple[HealthStatus, str | None, list[DeviceInfo], StorageInfo | None, list[str]]:
        """Hit /health, /devices and /storage on an HTTP trainer.

        Also returns the optional features the trainer lists in its /health
        ``capabilities``; a trainer image that predates the field reports none.
        """
        base_url = url.rstrip("/")
        timeout = httpx.Timeout(_HEALTH_CHECK_TIMEOUT_S)
        status: HealthStatus = "healthy"
        reason_code: str | None = None
        devices: list[DeviceInfo] = []
        storage: StorageInfo | None = None
        capabilities: list[str] = []

        try:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=False, trust_env=False) as client:
                health_response = await client.get(f"{base_url}/health")
                health_response.raise_for_status()
                health_payload = health_response.json()
                if not isinstance(health_payload, dict) or health_payload.get("status") != "healthy":
                    status, reason_code = "degraded", "unhealthy"
                else:
                    reported = health_payload.get("capabilities")
                    if isinstance(reported, list):
                        capabilities = [item for item in reported if isinstance(item, str)]
                    devices_response = await client.get(f"{base_url}/devices")
                    devices_response.raise_for_status()
                    devices_payload = devices_response.json()
                    if not isinstance(devices_payload, list):
                        status, reason_code = "degraded", "invalid_devices_response"
                    else:
                        validated_devices = [DeviceInfo.model_validate(device) for device in devices_payload]
                        devices = [
                            device for device in validated_devices if device.type in {DeviceType.XPU, DeviceType.CUDA}
                        ]
                        storage = await RemoteTrainerService._fetch_storage(client, base_url)
        except httpx.TimeoutException:
            status, reason_code = "unreachable", "timeout"
        except httpx.HTTPStatusError:
            status, reason_code = "unreachable", "http_error"
        except httpx.HTTPError:
            status, reason_code = "unreachable", "connection_failed"
        except (ValidationError, ValueError):
            status, reason_code = "degraded", "invalid_devices_response"
        return status, reason_code, devices, storage, capabilities

    @staticmethod
    def _require_managed_accelerator(
        remote_trainer: RemoteTrainer,
        status: HealthStatus,
        reason_code: str | None,
        devices: list[DeviceInfo],
    ) -> tuple[HealthStatus, str | None]:
        if status == "healthy" and isinstance(remote_trainer.connection, SshConnection) and not devices:
            return "degraded", "container_accelerator_unavailable"
        return status, reason_code

    @staticmethod
    async def _fetch_storage(client: httpx.AsyncClient, base_url: str) -> StorageInfo | None:
        """Best-effort fetch of the trainer's available storage."""
        try:
            storage_response = await client.get(f"{base_url}/storage")
            storage_response.raise_for_status()
            return StorageInfo.model_validate(storage_response.json())
        except (httpx.HTTPError, ValidationError, ValueError):
            return None

    async def _assign_local_port(self, config: RemoteTrainerCreate) -> RemoteTrainerCreate:
        """Choose an available loopback port before persisting the trainer."""
        connection = config.connection
        if not isinstance(connection, SshConnection) or connection.ssh_local_port is not None:
            return config
        reserved = {
            trainer.connection.ssh_local_port
            for trainer in await self.repo.list_ordered()
            if isinstance(trainer.connection, SshConnection)
        }
        while True:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            if port not in reserved:
                return config.model_copy(update={"connection": connection.model_copy(update={"ssh_local_port": port})})

    async def _ensure_unique_connection(self, remote_trainer: RemoteTrainer) -> None:
        """Reject a second trainer on the same URL, or two managed containers on one host port."""
        connection = remote_trainer.connection
        for existing in await self.repo.list_ordered():
            if existing.id == remote_trainer.id:
                continue
            if isinstance(connection, SshConnection):
                other = existing.connection
                if (
                    isinstance(other, SshConnection)
                    and other.ssh_remote_port == connection.ssh_remote_port
                    and other.ssh_host_alias == connection.ssh_host_alias
                    and other.ssh_connection == connection.ssh_connection
                ):
                    raise ResourceAlreadyExistsError(
                        "Remote trainer",
                        f"Remote port {connection.ssh_remote_port} is already used on this SSH host. "
                        "Choose a different remote port under Advanced settings.",
                    )
            elif remote_trainer.url is not None and existing.url == remote_trainer.url:
                raise ResourceAlreadyExistsError("Remote trainer", "A trainer with this URL is already configured.")

    async def _validate_connection_update(self, previous: RemoteTrainer, current: RemoteTrainer) -> None:
        if previous.connection == current.connection:
            return
        self._require_ssh_feature_if_tunneled(current.connection.connection_mode)
        if isinstance(previous.connection, SshConnection) or isinstance(current.connection, SshConnection):
            await self._require_no_active_jobs(previous.id)
        await self._ensure_unique_connection(current)

    async def _require_no_active_jobs(self, remote_trainer_id: UUID) -> None:
        result = await self.session.execute(
            select(JobDB.id)
            .where(
                JobDB.type == JobType.TRAINING,
                JobDB.status.in_((JobStatus.PENDING, JobStatus.RUNNING)),
                func.json_extract(JobDB.payload, "$.remote_trainer_id") == str(remote_trainer_id),
            )
            .limit(1)
        )
        if result.scalar_one_or_none() is not None:
            raise ResourceInUseError(ResourceType.REMOTE_TRAINER, remote_trainer_id)

    @staticmethod
    @asynccontextmanager
    async def allow_job_submission(remote_trainer_id: UUID | None) -> AsyncIterator[None]:
        """Keep setup checks and job persistence atomic for managed trainers."""
        if remote_trainer_id is None:
            yield
            return
        async with _setup_lock:
            if remote_trainer_id in _background_installs or persistent_trainer.get_launch_failure(
                remote_trainer_id
            ) in {
                "reboot_required",
                "relogin_required",
                "reboot_blocked_active_containers",
                "nvidia_driver_unavailable",
            }:
                raise ResourceInUseError(ResourceType.REMOTE_TRAINER, remote_trainer_id)
            yield

    @staticmethod
    async def _cancel_launch(remote_trainer_id: UUID) -> None:
        task = _background_launches.pop(remote_trainer_id, None)
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    @staticmethod
    def _start_persistent_trainer_in_background(
        remote_trainer: RemoteTrainer, accepted_host_key_fingerprint: str | None
    ) -> None:
        """Launch the trainer container without blocking the save request on it.

        Resolving/pulling the trainer image and starting the container can take
        minutes (a multi-gigabyte pull on first use); a caller saving a trainer
        must not hang waiting for that. This fires the launch in the background
        and only logs a failure - `sync_tunnel` still runs (and is awaited)
        synchronously, since it is fast and is what the caller actually needs
        confirmed before the save response returns.
        """
        if not isinstance(remote_trainer.connection, SshConnection):
            return

        async def _start() -> None:
            try:
                await persistent_trainer.start(remote_trainer, accepted_host_key_fingerprint)
            except Exception:
                logger.exception(
                    "Failed to start the persistent trainer container for '{}'; the SSH tunnel is open, but no "
                    "container is listening on the other end yet. Edit and save the trainer again to retry.",
                    remote_trainer.name,
                )

        task = asyncio.create_task(_start())
        _background_launches[remote_trainer.id] = task

        def _clear(done: asyncio.Task[None]) -> None:
            if _background_launches.get(remote_trainer.id) is done:
                _background_launches.pop(remote_trainer.id, None)

        task.add_done_callback(_clear)

    async def create_remote_trainer(
        self,
        config: RemoteTrainerCreate,
        accepted_host_key_fingerprint: str | None = None,
        install_prerequisites: bool = False,
    ) -> RemoteTrainer:
        """Persist a trainer endpoint, optionally installing prerequisites before launching it."""
        if install_prerequisites and not isinstance(config.connection, SshConnection):
            raise InvalidResourceError("remote_trainer", "Prerequisite installation requires an SSH trainer")
        if isinstance(config.connection, ModalConnection):
            require_modal_loopback()
        self._require_ssh_feature_if_tunneled(config.connection.connection_mode)
        auto_port = isinstance(config.connection, SshConnection) and config.connection.ssh_local_port is None
        async with _port_allocation_lock:
            for attempt in range(3):
                assigned = await self._assign_local_port(config)
                remote_trainer = RemoteTrainer(id=uuid4(), **assigned.model_dump())
                await self._ensure_unique_connection(remote_trainer)
                try:
                    saved = await self.repo.save(remote_trainer)
                except IntegrityError as error:
                    await self.session.rollback()
                    await self._ensure_unique_connection(remote_trainer)
                    if auto_port and attempt < 2:
                        continue
                    if isinstance(assigned.connection, SshConnection):
                        raise _local_port_conflict(assigned.connection.ssh_local_port) from error
                    raise ResourceAlreadyExistsError(
                        "Remote trainer",
                        "A trainer with this URL is already configured.",
                    ) from error
                try:
                    await remote_trainer_tunnel_manager.sync_tunnel(saved, accepted_host_key_fingerprint)
                    break
                except Exception as error:
                    await self.repo.delete_by_id(saved.id)
                    if (
                        isinstance(error, OSError)
                        and error.errno == errno.EADDRINUSE
                        and isinstance(saved.connection, SshConnection)
                    ):
                        if auto_port and attempt < 2:
                            continue
                        raise _local_port_conflict(saved.connection.ssh_local_port) from error
                    raise
        if install_prerequisites:
            await self.install_remote_trainer(saved.id)
        else:
            self._start_persistent_trainer_in_background(saved, accepted_host_key_fingerprint)
        return saved

    @staticmethod
    async def _install_ssh_prerequisites(trainer: RemoteTrainer) -> str:
        target = persistent_trainer._ssh_target(trainer)
        async with SshTransport(target) as transport:
            outcome = await host_installer.install(transport)
        if outcome == "relogin_required":
            # New SSH logins inherit group changes; the install session cannot.
            async with SshTransport(target) as transport:
                return await host_installer.install(transport, check_only=True)
        return outcome

    async def install_remote_trainer(self, remote_trainer_id: UUID) -> None:
        """Start a user-requested prerequisite installation; report progress via health."""
        trainer = await self.get_remote_trainer(remote_trainer_id)
        if trainer.connection_mode is not RemoteTrainerConnectionMode.SSH:
            raise InvalidResourceError("remote_trainer", "Prerequisite installation requires an SSH trainer")
        self._require_ssh_feature_if_tunneled(trainer.connection_mode)

        async def _install() -> None:
            try:
                outcome = await self._install_ssh_prerequisites(trainer)
                if outcome == "ready":
                    await persistent_trainer.start(trainer)
                else:
                    persistent_trainer.set_install_failure(remote_trainer_id, outcome)
            except (SshHostKeyMismatchError, SshHostKeyUnknownError):
                persistent_trainer.set_install_failure(remote_trainer_id, "ssh_install_host_key_failed")
                logger.exception("SSH host key validation failed for trainer '{}'", trainer.name)
            except (SshAuthenticationError, SshAgentRequiredError):
                persistent_trainer.set_install_failure(remote_trainer_id, "ssh_install_auth_failed")
                logger.exception("SSH authentication failed for trainer '{}'", trainer.name)
            except SshConnectionError:
                persistent_trainer.set_install_failure(remote_trainer_id, "ssh_install_connection_failed")
                logger.exception("SSH connection or transfer failed for trainer '{}'", trainer.name)
            except Exception:
                persistent_trainer.set_install_failure(remote_trainer_id, "installation_failed")
                logger.exception("Failed to install prerequisites for SSH trainer '{}'", trainer.name)
            finally:
                persistent_trainer.set_install_phase(remote_trainer_id, None)
                if _background_installs.get(remote_trainer_id) is asyncio.current_task():
                    _background_installs.pop(remote_trainer_id, None)

        async with _setup_lock:
            if remote_trainer_id in _background_installs:
                raise ResourceInUseError(ResourceType.REMOTE_TRAINER, remote_trainer_id)
            await self._require_no_active_jobs(remote_trainer_id)
            await self._cancel_launch(remote_trainer_id)
            persistent_trainer.set_install_failure(remote_trainer_id, None)
            persistent_trainer.set_install_phase(remote_trainer_id, "Installing host prerequisites")
            _background_installs[remote_trainer_id] = asyncio.create_task(_install())

    async def reboot_installed_host(self, remote_trainer_id: UUID) -> None:  # noqa: PLR0915 - safety checks stay together.
        """Reboot only after driver installation explicitly requested it and the user confirms."""
        trainer = await self.get_remote_trainer(remote_trainer_id)
        self._require_ssh_feature_if_tunneled(trainer.connection_mode)

        async def _reboot() -> None:  # noqa: PLR0912 - reboot safety checks stay in one workflow.
            try:
                target = persistent_trainer._ssh_target(trainer)
                async with SshTransport(target) as transport:
                    containers = await transport.run_command(
                        ["sh", "-c", 'if [ "$(id -u)" -eq 0 ]; then docker ps -q; else sudo -n docker ps -q; fi']
                    )
                    if not containers.ok:
                        persistent_trainer.set_install_failure(remote_trainer_id, "docker_unavailable")
                        return
                    if containers.stdout.strip():
                        persistent_trainer.set_install_failure(remote_trainer_id, "reboot_blocked_active_containers")
                        return
                    before = await transport.run_command(["cat", "/proc/sys/kernel/random/boot_id"])
                    if not before.ok:
                        raise RuntimeError("Could not read remote boot ID")
                    try:
                        reboot = await transport.run_command(["sudo", "-n", "reboot"])
                        if not reboot.ok:
                            persistent_trainer.set_install_failure(remote_trainer_id, "reboot_failed")
                            return
                    except SshConnectionError:
                        # A successful reboot often drops the SSH channel before it reports an exit status.
                        pass
                for _ in range(300):
                    await asyncio.sleep(2)
                    try:
                        async with SshTransport(target) as transport:
                            after = await transport.run_command(["cat", "/proc/sys/kernel/random/boot_id"])
                            if not after.ok or after.first_line() == before.first_line():
                                continue
                            persistent_trainer.set_install_phase(remote_trainer_id, "Verifying installed prerequisites")
                            outcome = await host_installer.install(transport)
                            break
                    except SshConnectionError:
                        pass  # The host is expected to be offline while rebooting.
                else:
                    persistent_trainer.set_install_failure(remote_trainer_id, "reboot_failed")
                    return
                if outcome == "relogin_required":
                    outcome = await self._install_ssh_prerequisites(trainer)
                if outcome == "ready":
                    await persistent_trainer.start(trainer)
                else:
                    persistent_trainer.set_install_failure(remote_trainer_id, outcome)
            except Exception:
                persistent_trainer.set_install_failure(remote_trainer_id, "reboot_failed")
                logger.exception("Could not reboot SSH trainer '{}' after installation", trainer.name)
            finally:
                persistent_trainer.set_install_phase(remote_trainer_id, None)
                if _background_installs.get(remote_trainer_id) is asyncio.current_task():
                    _background_installs.pop(remote_trainer_id, None)

        async with _setup_lock:
            if (
                trainer.connection_mode is not RemoteTrainerConnectionMode.SSH
                or persistent_trainer.get_launch_failure(remote_trainer_id)
                not in {"reboot_required", "reboot_blocked_active_containers", "nvidia_driver_unavailable"}
                or remote_trainer_id in _background_installs
            ):
                raise InvalidResourceError("remote_trainer", "No rebootable host setup state is available")
            await self._require_no_active_jobs(remote_trainer_id)
            persistent_trainer.set_install_phase(remote_trainer_id, "Waiting for SSH host to reboot")
            _background_installs[remote_trainer_id] = asyncio.create_task(_reboot())

    async def update_remote_trainer(  # noqa: PLR0912 - handle explicit local-port conflicts on save and bind
        self,
        remote_trainer_id: UUID,
        update: RemoteTrainerUpdate,
        accepted_host_key_fingerprint: str | None = None,
    ) -> RemoteTrainer:
        """Update a remote trainer endpoint."""
        remote_trainer = await self.repo.get_by_id(remote_trainer_id)
        if remote_trainer is None:
            raise ResourceNotFoundError(ResourceType.REMOTE_TRAINER, str(remote_trainer_id))
        if isinstance(remote_trainer.connection, ModalConnection) or isinstance(update.connection, ModalConnection):
            require_modal_loopback()
        deployment = modal_deployment_health(remote_trainer_id)
        if remote_trainer_id in _background_installs or (deployment and deployment.status == "starting"):
            raise ResourceInUseError(ResourceType.REMOTE_TRAINER, remote_trainer_id)
        async with _port_allocation_lock:
            for attempt in range(3):
                data: dict = {}
                if update.name is not None:
                    data["name"] = update.name
                if update.connection is not None:
                    data["connection"] = update.connection.model_dump()
                config = RemoteTrainerCreate.model_validate({**remote_trainer.model_dump(), **data})
                auto_port = isinstance(config.connection, SshConnection) and config.connection.ssh_local_port is None
                assigned = await self._assign_local_port(config)
                validated = RemoteTrainer(id=remote_trainer.id, **assigned.model_dump())
                if update.connection is not None or auto_port:
                    data["connection"] = validated.connection.model_dump()
                connection_changed = validated.connection != remote_trainer.connection
                await self._validate_connection_update(remote_trainer, validated)
                try:
                    saved = await self.repo.update(remote_trainer, data)
                except IntegrityError as error:
                    await self.session.rollback()
                    await self._ensure_unique_connection(validated)
                    if auto_port and attempt < 2:
                        continue
                    if isinstance(validated.connection, SshConnection):
                        raise _local_port_conflict(validated.connection.ssh_local_port) from error
                    raise ResourceAlreadyExistsError(
                        "Remote trainer",
                        "A trainer with this URL is already configured.",
                    ) from error
                try:
                    await remote_trainer_tunnel_manager.sync_tunnel(saved, accepted_host_key_fingerprint)
                    break
                except Exception as error:
                    await self.repo.update(saved, remote_trainer.model_dump(include={"name", "connection"}))
                    if (
                        isinstance(error, OSError)
                        and error.errno == errno.EADDRINUSE
                        and isinstance(saved.connection, SshConnection)
                    ):
                        if auto_port and attempt < 2:
                            continue
                        await remote_trainer_tunnel_manager.sync_tunnel(remote_trainer)
                        raise _local_port_conflict(saved.connection.ssh_local_port) from error
                    raise
        if connection_changed and isinstance(remote_trainer.connection, SshConnection):
            await self._cancel_launch(remote_trainer_id)
            await self._stop_replaced_container(remote_trainer, saved.connection)
        forget_modal_deployment(remote_trainer_id)
        self._start_persistent_trainer_in_background(saved, accepted_host_key_fingerprint)
        return saved

    @staticmethod
    async def _stop_replaced_container(remote_trainer: RemoteTrainer, current: object) -> None:
        """Tear down the old SSH container when the new connection no longer matches it."""
        previous = remote_trainer.connection
        if not isinstance(previous, SshConnection):
            return
        if not isinstance(current, SshConnection):
            await persistent_trainer.stop(remote_trainer, remove_volume=True)
            return
        host_changed = (
            previous.ssh_host_alias != current.ssh_host_alias or previous.ssh_connection != current.ssh_connection
        )
        if host_changed or previous.ssh_remote_port != current.ssh_remote_port:
            await persistent_trainer.stop(remote_trainer, remove_volume=host_changed)

    async def _delete_modal_trainer(
        self,
        remote_trainer: RemoteTrainer,
        connection: ModalConnection,
        signal_cancel: Callable[[UUID], None] | None,
    ) -> None:
        from schemas.job import ModalJobReference
        from services.job_service import JobService

        job_service = JobService(self.session)
        call_ids: list[str] = []
        # Prevent a new submission from being saved between cancellation and target removal.
        async with _setup_lock:
            try:
                jobs = await job_service.repo.get_all(
                    expressions=[
                        JobDB.type == JobType.TRAINING,
                        JobDB.status.in_((JobStatus.PENDING, JobStatus.RUNNING, JobStatus.FAILED)),
                        func.json_extract(JobDB.payload, "$.remote_trainer_id") == str(remote_trainer.id),
                    ]
                )
            except Exception:
                logger.exception("Could not find jobs for deleted Modal trainer {}", remote_trainer.id)
                await self.session.rollback()
                jobs = []
            for job in jobs:
                reference = getattr(job.payload, "remote_job_id", None)
                if isinstance(reference, ModalJobReference):
                    call_ids.append(reference.id)
                if job.status not in {JobStatus.PENDING, JobStatus.RUNNING}:
                    continue
                try:
                    await job_service.update_remote_job_state(job.id, cancel_requested=True)
                    await job_service.interrupt_job(job.id, signal_cancel or (lambda _: None))
                except Exception:
                    logger.exception("Could not request cancellation of Modal job {}", job.id)
                    await self.session.rollback()
            await self.repo.delete_by_id(remote_trainer.id)
        try:
            await cleanup_modal_target(remote_trainer.id, connection, call_ids)
        except Exception:
            logger.exception("Modal cleanup failed after removing trainer {} locally", remote_trainer.id)

    async def delete_remote_trainer(
        self,
        remote_trainer_id: UUID,
        *,
        forget_locally: bool = False,
        signal_cancel: Callable[[UUID], None] | None = None,
    ) -> None:
        """Delete a trainer, attempting all Modal cleanup even when cloud resources are unreachable."""
        remote_trainer = await self.repo.get_by_id(remote_trainer_id)
        if remote_trainer is None:
            raise ResourceNotFoundError(ResourceType.REMOTE_TRAINER, str(remote_trainer_id))
        if isinstance(remote_trainer.connection, ModalConnection):
            require_modal_loopback()
            await self._delete_modal_trainer(remote_trainer, remote_trainer.connection, signal_cancel)
            return
        deployment = modal_deployment_health(remote_trainer_id)
        if remote_trainer_id in _background_installs or (deployment and deployment.status == "starting"):
            raise ResourceInUseError(ResourceType.REMOTE_TRAINER, remote_trainer_id)
        if isinstance(remote_trainer.connection, SshConnection):
            await self._require_no_active_jobs(remote_trainer_id)
        await self._cancel_launch(remote_trainer_id)
        if forget_locally:
            persistent_trainer.clear_launch_state(remote_trainer_id)
        else:
            await persistent_trainer.stop(remote_trainer)
        await remote_trainer_tunnel_manager.stop_tunnel(remote_trainer_id)
        await self.repo.delete_by_id(remote_trainer_id)
        forget_modal_deployment(remote_trainer_id)

    @staticmethod
    def _require_ssh_feature_if_tunneled(connection_mode: RemoteTrainerConnectionMode) -> None:
        """Fail closed if a caller is saving tunnel config the feature can't currently honor."""
        if connection_mode is not RemoteTrainerConnectionMode.SSH:
            return
        availability = get_ssh_feature_availability()
        if not availability.active:
            raise SshFeatureDisabledError(availability.reason)
