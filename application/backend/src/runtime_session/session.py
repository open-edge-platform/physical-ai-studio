"""A runtime session: what one websocket has loaded, and the workers running it.

The session lives in the API process and belongs to the websocket that opened
it: the socket holds it with ``async with``, and leaving that block releases
everything it loaded, in reverse. Like the workers, it is a part on the bus:
while it runs it serves its own commands (loading, unloading and switching
control, see ``command_key``) and publishes its state and errors on
``evt/session``. The socket only forwards between the two.

Its optional parts are loaded and unloaded independently, each in its own
:class:`Slot`: the environment (see ``runtime_session/environment.py``), the
control driving the follower, and the dataset being recorded (see
``runtime_session/dataset.py``), plus the store they share. The session adds
what is about the session itself: its claims on the devices, and deciding what
a part's failure means for the others. The parts report their status on
``evt/status/<part>`` themselves, and the session listens (see ``_listen``);
it reports a control's for it, as a control is a thread in this process; a
control serves its own commands on the session's bus while it runs. The socket
forwards all of them.

See the "RuntimeSession API" section of docs/feature_plans/runtime-inhousing-plan.md.
"""

from __future__ import annotations

import asyncio
import datetime
import time
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self, cast
from uuid import UUID, uuid4

import anyio
import numpy as np
from loguru import logger
from pydantic import BaseModel

from exceptions import BaseException as AppBaseException
from exceptions import IncompatiblePartsError, RuntimeSessionCommandError
from internal_datasets.mutations.recording_mutation import (
    RecordingCleanupError,
    RecordingNotSavedError,
    RecordingOutcomeUnknownError,
    UnconfirmedCleanupError,
    UnusedCacheCleanupError,
)
from runtime_session.autopilot_recording import AutopilotRecording
from runtime_session.bus import (
    DEADLINE,
    EVENTS,
    Bus,
    BusRequestError,
    NoResponderError,
    command_key,
    publish_status,
    status_key,
)
from runtime_session.controls import build_control
from runtime_session.controls.base import CHANGED as CONTROL_CHANGED
from runtime_session.controls.model import check_execution
from runtime_session.dataset import COMPONENT as DATASET
from runtime_session.dataset import Recording, dataset_spec
from runtime_session.environment import COMPONENT as ENVIRONMENT
from runtime_session.environment import RELOAD, Environment, check_robot_role, describe_environment
from runtime_session.model import COMPONENT as MODEL
from runtime_session.model import ProcessModel, model_inputs
from runtime_session.rerun import RerunObserver
from runtime_session.slot import Slot
from runtime_session.store import ACTION, STATE, FeatureSpecMismatchError, Mismatch, Store
from schemas.model_export import VariantId
from schemas.runtime_session import (
    AutopilotControlConfig,
    CommandDone,
    DiscardEpisodeCommand,
    ErrorMessage,
    LoadDatasetCommand,
    LoadEnvironmentCommand,
    LoadModelCommand,
    ModelControlConfig,
    ReloadEnvironment,
    ReloadEnvironmentCommand,
    RuntimeSessionInfo,
    SessionEnvironment,
    SessionState,
    SetControlCommand,
    StartAutopilotRecordingCommand,
    StartEpisodeCommand,
    StateMessage,
    StatusMessage,
    StopAutopilotRecordingCommand,
    TeleopControlConfig,
    UnloadDatasetCommand,
    UnloadEnvironmentCommand,
    UnloadModelCommand,
)
from services.camera_claims import CameraClaim, settings_from_camera
from settings import get_settings
from workers import dataset_worker as dataset_rpc
from workers.base import WorkerStartupError
from workers.dataset_worker import RecordingStatus
from workers.robot_worker import PREPARE_HOME, RobotRecipe, RobotWorker

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
    from uuid import UUID

    import httpx
    from physicalai.robot import Robot

    from robots.robot_client_factory import RobotClientFactory
    from runtime_session.autopilot_recording import AutopilotControl
    from runtime_session.controls import Control
    from runtime_session.environment import EnvironmentDescription
    from runtime_session.registry import RuntimeSessionRegistry
    from runtime_session.store import FeatureSpec
    from schemas.dataset import Dataset
    from schemas.environment import EnvironmentWithRelations
    from schemas.model import Model
    from schemas.robot import ReadableRobot
    from schemas.runtime_session import ControlConfig, EnvironmentDraft
    from services.camera_claims import CameraClaimRegistry
    from workers.base import ThreadWorker

_RELOAD_S = 120.0
"""A backstop: each device has its own ready timeout."""

_RELEASE_S = 10.0
"""How long a load waits for a closing session to disconnect the devices it held."""

_PARK_S = RobotWorker.stop_timeout_s + 5.0
"""How long a load waits for a closing session that holds one of its robots, which may park first."""

_COMMAND_WAIT_S = 600.0
"""How long a command passed on to a worker may take: as long as the socket waits for any command."""

_CONTROL = "control"
"""What the session reports a control as: a control is a thread in the session, not on the bus itself."""

_HOME_SPEED = 15.0
"""Maximum approach speed in driver units per second."""

_HOME_MIN_S = 2.0
"""Minimum duration of a move home."""

_MANUAL_EPISODE_COMMANDS = frozenset({"start_episode", "save_episode", "discard_episode"})
"""A client's commands to the dataset worker that autopilot recording refuses while it runs."""


@dataclass(frozen=True, slots=True)
class SimulationEndpoint:
    """A simulation Studio started and supervises, as its ``ready`` event reported it."""

    http_url: str
    run: str
    """Which start of the simulation this is (``simulation_run``); a new start is a new run."""


@dataclass(frozen=True, slots=True)
class Resolvers:
    """Look up what a command names, in the session's project; supplied by whoever opens the session."""

    environment: Callable[[EnvironmentDraft], Awaitable[EnvironmentWithRelations]]
    dataset: Callable[[UUID], Awaitable[Dataset]]
    model: Callable[[UUID], Awaitable[Model]]
    simulation: Callable[[UUID], SimulationEndpoint | None] | None = None
    """The simulation Studio started for a robot, while it runs; autopilot recording records only that one."""


@dataclass(frozen=True, slots=True)
class LoadedEnvironment:
    environment: Environment
    robot_type: str
    """The follower's type, which a new dataset records."""


class RuntimeSession:
    def __init__(
        self,
        *,
        project_id: UUID,
        project_name: str,
        registry: RuntimeSessionRegistry,
        camera_claims: CameraClaimRegistry,
        robot_factory: RobotClientFactory,
        resolve: Resolvers,
        autopilot_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.id = uuid4().hex
        self.project_id = project_id
        self.project_name = project_name
        self.started_at = datetime.datetime.now(tz=datetime.UTC)
        self.closed = asyncio.Event()
        self.finished = asyncio.Event()
        """Set once a closed session has let go of everything it held."""
        self._resolve = resolve
        self._registry = registry
        self._camera_claims = camera_claims
        self._robot_factory = robot_factory
        self._lock = asyncio.Lock()
        self._control_request = 0
        self._environment: Slot[LoadedEnvironment] = Slot("environment")
        self._control: Slot[Control] = Slot("control")
        """Uses the environment's store and leader, so it is unloaded before the environment."""
        self._dataset: Slot[Recording] = Slot("dataset")
        """Records the store, so it is unloaded before the store is replaced."""
        self._model: Slot[ProcessModel] = Slot("model")
        """Reads the store's frames, so it is unloaded before the store is replaced; a model control borrows it."""
        self._draft: EnvironmentDraft | None = None
        """What the loaded environment was loaded from, to look it up again on a reload; ``None`` for rows."""
        self._generation = 0
        """Counts the loads and unloads of environments, so work for one never touches the next."""
        self._simulations: dict[UUID, tuple[str, str]] = {}
        """Where each robot's simulation was last reported running, and which run (``follow_simulation``)."""
        self._followed: tuple[int, str, str] | None = None
        """The generation, run and address the environment last followed a simulation to, once each."""
        self._connected_runs: dict[UUID, str] = {}
        """Which run of each robot's simulation the environment's devices last connected to."""
        self._autopilot: AutopilotRecording | None = None
        """Autopilot recording while it runs; its control drives the follower meanwhile."""
        self._autopilot_shown: AutopilotRecording | None = None
        """The running or last autopilot recording, whose state the session reports."""
        self._autopilot_transport = autopilot_transport
        """How autopilot recording reaches the simulation; tests replace it."""
        self._background: set[asyncio.Task[None]] = set()
        self._store: Store | None = None
        """Joints and frames, for the environment's devices and the dataset. Outlives a reloaded
        environment while the spec stays the same, so the dataset recording from it stays loaded."""
        self._bus: Bus | None = None
        """Hosted for the session's lifetime; its parts join it."""
        self._observer: RerunObserver | None = None

    async def __aenter__(self) -> Self:
        self._bus = Bus.host(self.id)
        self._serve_commands(self._bus)
        self._listen(self._bus)
        self._registry.add(self)
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self._teardown("socket closed", notify=False)

    async def stop(self) -> None:
        """Close the session from outside its socket; the socket gets ``session_closed`` and closes."""
        await self._teardown("stopped", notify=True)

    async def _teardown(self, reason: str, *, notify: bool) -> None:
        """Unload everything and unregister. Runs once, whichever of the socket and a stop gets here first."""
        if self.closed.is_set():
            return
        self.closed.set()
        with anyio.CancelScope(shield=True):
            try:
                async with self._lock:
                    await self._stop_autopilot("The session closed.")
                    await self._control.unload()
                    await self._model.unload()
                    await self._dataset.unload()
                    await self._environment.unload()
                    self._drop_store()
            finally:
                self._registry.remove(self)
                if notify:
                    self._emit(
                        ErrorMessage(
                            component="session",
                            message="The runtime session was closed.",
                            error_code="session_closed",
                            session_alive=False,
                        )
                    )
                if self._bus is not None:
                    self._bus.close()
                logger.info("Session {} closed ({})", self.id, reason)
                self.finished.set()

    def _serve_commands(self, bus: Bus) -> None:
        """Serve the commands that change what the session holds; workers serve their own."""
        commands: dict[str, tuple[type[BaseModel], Callable[[Any], Awaitable[None]]]] = {
            "load_environment": (
                LoadEnvironmentCommand,
                lambda command: self._load_draft(command.environment, unload_incompatible=command.unload_incompatible),
            ),
            "unload_environment": (UnloadEnvironmentCommand, lambda _command: self.unload_environment()),
            "reload_environment": (ReloadEnvironmentCommand, lambda _command: self.reload_environment()),
            "set_control": (SetControlCommand, lambda command: self.set_control(command.control, home=command.home)),
            "start_autopilot_recording": (StartAutopilotRecordingCommand, self.start_autopilot_recording),
            "stop_autopilot_recording": (
                StopAutopilotRecordingCommand,
                lambda _command: self.stop_autopilot_recording(),
            ),
            "load_dataset": (
                LoadDatasetCommand,
                lambda command: self._load_dataset_by_id(command.dataset_id, command.fps),
            ),
            "load_model": (LoadModelCommand, self._load_model_command),
            "unload_model": (UnloadModelCommand, lambda _command: self.unload_model()),
        }
        for name, (model, run) in commands.items():
            bus.serve(command_key(name), model, _as_command(name, run))
        # The dataset worker serves the other episode commands; whether to start one needs what the session knows.
        bus.serve(command_key("start_episode"), StartEpisodeCommand, self.start_episode)
        bus.serve(command_key("unload_dataset"), UnloadDatasetCommand, self._unload_dataset_command)

    def _listen(self, bus: Bus) -> None:
        """Deal with what the parts report about themselves on the bus."""
        bus.listen(status_key(ENVIRONMENT), StatusMessage, self._on_environment)
        bus.listen(status_key(_CONTROL), StatusMessage, self._on_control)
        # A control changed what it does through one of its commands; it already holds the new config.
        bus.listen(CONTROL_CHANGED, dict, lambda _config: self._emit(StateMessage(data=self.state())))
        bus.listen(status_key(DATASET), StatusMessage, self._on_dataset)
        bus.listen(status_key(MODEL), StatusMessage, self._on_model)
        bus.listen(dataset_rpc.EVENTS, RecordingStatus, self._on_recording)

    async def _load_draft(self, draft: EnvironmentDraft, *, unload_incompatible: bool) -> None:
        environment = await self._resolve.environment(draft)
        await self.load_environment(environment, unload_incompatible=unload_incompatible, draft=draft)
        # The simulation may have started elsewhere while the draft was being looked up.
        await self._follow()

    async def _load_dataset_by_id(self, dataset_id: UUID, fps: int | None) -> None:
        await self.load_dataset(await self._resolve.dataset(dataset_id), fps)

    async def _load_model_command(self, command: LoadModelCommand) -> None:
        await self.load_model(
            await self._resolve.model(command.model_id), command.backend, command.device, command.variant
        )

    @property
    def label(self) -> str:
        """How errors name this session to a user."""
        if (environment := self.environment) is not None:
            return f"the runtime session for {environment.name!r} (project {self.project_name!r})"
        return f"a runtime session in project {self.project_name!r}"

    @property
    def bus(self) -> Bus:
        """The session's bus: commands go onto it, and its events come off it."""
        if self._bus is None:
            raise RuntimeSessionCommandError("The session is not open.", error_code="session_closed")
        return self._bus

    @property
    def environment(self) -> SessionEnvironment | None:
        loaded = self._environment.value
        return loaded.environment.state if loaded is not None else None

    @property
    def store(self) -> Store | None:
        return self._store

    @property
    def leader(self) -> Robot | None:
        """The environment's leader, connected, for controls to borrow."""
        loaded = self._environment.value
        return loaded.environment.leader if loaded is not None else None

    def state(self) -> SessionState:
        control, dataset, model = self._control.value, self._dataset.value, self._model.value
        return SessionState(
            session_id=self.id,
            rerun_url=self._observer.viewer_url if self._observer is not None and self._observer.is_alive() else None,
            environment=self.environment,
            control=control.config if control else None,
            dataset=dataset.state() if dataset else None,
            model=model.state() if model else None,
            autopilot_recording=self._autopilot_shown.state if self._autopilot_shown is not None else None,
        )

    def info(self) -> RuntimeSessionInfo:
        environment = self.environment
        return RuntimeSessionInfo(
            session_id=self.id,
            project_id=self.project_id,
            project_name=self.project_name,
            started_at=self.started_at,
            environment_name=environment.name if environment else None,
            robot_ids=[robot for robot in (environment.robot_id, environment.leader_id) if robot]
            if environment
            else [],
            camera_ids=[camera.camera_id for camera in environment.cameras] if environment else [],
        )

    async def load_environment(
        self,
        environment: EnvironmentWithRelations,
        *,
        unload_incompatible: bool = False,
        draft: EnvironmentDraft | None = None,
    ) -> None:
        """Connect the environment's robot, leader and cameras, replacing a loaded one.

        An environment with the same spec reuses the store, and the dataset stays loaded. With
        another spec the store is replaced, and a loaded dataset is loaded again on it when it
        still fits. If a device fails to connect, the environment is loaded anyway, failed: its
        status says why, and it can be reloaded.

        Raises:
            RuntimeSessionCommandError: The session is closed.
            IncompatiblePartsError: A loaded dataset does not fit the new environment and
                ``unload_incompatible`` is not set; nothing changed.
            DeviceInUseError: Another session holds one of its robots.
            CameraSettingsConflictError: Another session uses a camera at other settings.
        """
        async with self._lock:
            if self.closed.is_set():
                raise RuntimeSessionCommandError("The session is closed.", error_code="session_closed")
            # Described before anything is unloaded: building drivers touches no device, and a
            # refusal must leave the session as it was.
            description = await describe_environment(environment, self._robot_factory)
            reuse_store = self._store is not None and self._store.spec == description.spec
            dataset = self._dataset.value
            # A new store needs the dataset loaded again on it.
            keep = dataset.dataset if dataset is not None and not reuse_store else None
            keep_fps = dataset.fps if dataset is not None else None
            model = self._model.value
            # Like the dataset, a model reads the store, so it is loaded again on a new one.
            keep_model = model if model is not None and not reuse_store else None
            incompatible: list[dict[str, object]] = []
            if keep is not None and (mismatches := self._dataset_mismatches(keep, dataset, description.spec)):
                incompatible.append({"part": "dataset", "name": keep.name, "reasons": [str(m) for m in mismatches]})
                keep = None
            if keep_model is not None and (reason := _model_mismatch(keep_model, description.spec)):
                incompatible.append({"part": "model", "name": keep_model.model.name, "reasons": [reason]})
                keep_model = None
            if incompatible and not unload_incompatible:
                raise IncompatiblePartsError(incompatible)
            await self._stop_autopilot("Another environment was loaded.")
            await self._control.unload()
            await self._environment.unload()
            if not reuse_store:
                await self._model.unload()
                await self._dataset.unload()
                self._drop_store()  # first: the new one takes the same name
                self._store = Store.create(description.spec, self.id)
                if self._observer is not None:
                    self._observer.set_store(self._store)
            self._draft = draft
            self._generation += 1
            self._connected_runs.clear()
            try:
                run = self._run_now(description)
                await self._environment.load(self._loaded_environment(environment, description))
                self._note_connected(description, run)
                logger.info("Session {} loaded environment {!r}", self.id, environment.name)
            finally:
                # Also when the load was refused: the dataset records from the store, which is there either way.
                if keep is not None:
                    await self._reload_dataset(keep, environment.robots[0].robot.type, keep_fps)
                if keep_model is not None:
                    await self._reload_model(keep_model)
                self._emit(StateMessage(data=self.state()))

    def _drop_store(self) -> None:
        """Hold the lock, with nothing loaded that uses the store."""
        if self._store is not None:
            if self._observer is not None:
                self._observer.set_store(None)
            self._store.unlink()
            self._store = None

    def _dataset_mismatches(self, dataset: Dataset, loaded: Recording | None, spec: FeatureSpec) -> list[Mismatch]:
        """What ``spec`` lacks that the dataset needs, counting what this session recorded but has not copied back."""
        recorded = dataset_spec(dataset)
        if recorded is None and loaded is not None and loaded.status.episodes_recorded and self.store is not None:
            # A new dataset gets its shape from the episodes this session recorded into it.
            recorded = self.store.spec
        if recorded is not None:
            mismatches = spec.check_compatible(recorded)
            if mismatches:
                return mismatches
        if not spec.observations:
            return [Mismatch("cameras", "at least one camera", "no cameras")]
        return []

    async def _reload_dataset(self, dataset: Dataset, robot_type: str, fps: int | None) -> None:
        """Hold the lock. Load ``dataset`` again on a new store at its rate; a failure is reported, not raised."""
        try:
            await self._dataset.load(self._recording(dataset, robot_type, fps))
        except Exception as error:
            logger.opt(exception=error).error("Session {} could not load dataset {!r} again", self.id, dataset.name)
            self._emit(
                ErrorMessage(
                    component="dataset",
                    message=f"Dataset {dataset.name!r} could not be loaded again: {error}",
                    error_code="dataset_reload_failed",
                    session_alive=True,
                )
            )

    async def _reload_model(self, model: ProcessModel) -> None:
        """Hold the lock. Load ``model`` again on a new store; a failure is reported, not raised."""
        try:
            await self._model.load(
                self._leased_model(self._process_model(model.model, model.backend, model.device, model.variant))
            )
        except Exception as error:
            logger.opt(exception=error).error("Session {} could not load model {!r} again", self.id, model.model.name)
            self._emit(
                ErrorMessage(
                    component="model",
                    message=f"Model {model.model.name!r} could not be loaded again: {error}",
                    error_code="model_reload_failed",
                    session_alive=True,
                )
            )

    @asynccontextmanager
    async def _loaded_environment(
        self, environment: EnvironmentWithRelations, description: EnvironmentDescription
    ) -> AsyncIterator[LoadedEnvironment]:
        """Claim and connect the environment for as long as it is loaded."""
        store = cast("Store", self._store)  # created before the environment is loaded
        await self._registry.until_closed(within=_PARK_S, holding=description.robot_names)
        await self._registry.until_closed(within=_RELEASE_S)
        with self._claim(description):
            async with Environment(description, self.id, store) as held:
                yield LoadedEnvironment(
                    environment=held,
                    robot_type=environment.robots[0].robot.type,
                )

    @contextmanager
    def _claim(self, description: EnvironmentDescription) -> Iterator[None]:
        """Claim the robots and pin the camera settings for this session, so no form or other session takes them.

        Raises:
            DeviceInUseError: Another session holds one of the robots.
            CameraSettingsConflictError: Another session uses a camera at other settings.
        """
        claims = []
        for camera in description.cameras.values():
            if camera.fingerprint is None:
                raise ValueError(f"Camera {camera.name!r} must be reselected")
            claims.append(
                CameraClaim(
                    fingerprint=camera.fingerprint,
                    settings=settings_from_camera(camera),
                    holder=self.id,
                    project_id=self.project_id,
                    project_name=self.project_name,
                )
            )
        self._registry.claim_robots(self, dict(description.robot_names))
        try:
            if description.simulation_owner is not None:
                follower = description.robot_names.get(description.follower.robot_id, "")
                self._registry.claim_simulation(self, description.simulation_owner, follower)
            generation = self._camera_claims.claim(claims)
            try:
                yield
            finally:
                self._camera_claims.release(self.id, generation=generation)
        finally:
            self._registry.release_robots(self)

    async def set_control(self, config: ControlConfig | None, *, home: bool = False) -> None:
        """Stop the running control, hold the follower where it is, then start ``config``.

        Autopilot recording stops first, if it runs.
        With no ``config`` and ``home``, the follower moves to its home pose instead of holding.

        Raises:
            RuntimeSessionCommandError: No environment is loaded, or the follower has no home
                pose to move to; it holds then.
            ValueError: The environment cannot run ``config`` (no leader, or no model loaded).
            WorkerStartupError: The control failed to start; the follower holds.
        """
        if isinstance(config, AutopilotControlConfig):
            raise RuntimeSessionCommandError(
                "Autopilot recording starts its own control: use start_autopilot_recording.",
                error_code="invalid_session_command",
            )
        self._control_request += 1
        request = self._control_request
        async with self._lock:
            loaded = self._environment.require("Load an environment first.")
            if config is not None or home:
                loaded.environment.require_confirmed_settings()
            if isinstance(config, ModelControlConfig):
                # Validate before stopping the active control or open episode.
                if self._model.value is not None:
                    check_execution(self._model.value, config)
                elif config.execution.mode == "rtc":
                    raise ValueError("Load a model first")
            try:
                await self._switch_control(loaded.environment, config, home=home, request=request)
            finally:
                self._emit(StateMessage(data=self.state()))

    async def _switch_control(
        self, environment: Environment, config: ControlConfig | None, *, home: bool = False, request: int = 0
    ) -> None:
        """Hold the lock. One control at a time, by construction: the old one is joined before the next starts."""
        await self._stop_autopilot("The control was switched.")
        # An episode records one way of driving the follower; a switch mid-episode would mix two.
        await self._stop_recording()
        await self._control.unload()
        # Hold: the follower stays where it is now, not where the old control last pointed it.
        held = self._hold(environment)
        if config is not None:
            await self._control.load(self._watched_control(config, environment))
            # Which task and settings a run used, for anyone reading the log afterwards.
            logger.info("Session {} switched to {} control: {}", self.id, config.type, _describe_control(config))
        elif home:
            follower = environment.description.follower
            deadline = DEADLINE.get()
            if follower.home is not None and follower.pre_home is not None:
                if not held:
                    raise RuntimeSessionCommandError(
                        "The robot has not reported its position yet.", error_code="no_robot_state"
                    )
                hold = environment.store.read(ACTION)
                if hold is None or self.closed.is_set() or request != self._control_request:
                    raise RuntimeSessionCommandError("Home request canceled.", error_code="home_canceled")
                try:
                    await self.bus.request_in_loop(
                        PREPARE_HOME, str(hold.timestamp), CommandDone, timeout=1.0, deadline=deadline
                    )
                except (BusRequestError, NoResponderError, TimeoutError) as error:
                    if isinstance(error, TimeoutError) or (
                        isinstance(error, BusRequestError) and error.error_code == "command_timeout"
                    ):
                        # Invalidate the stamp a delayed worker would use to start opening.
                        self._hold(environment)
                        if deadline is not None and time.monotonic() >= deadline:
                            raise RuntimeSessionCommandError(
                                "Home request expired.", error_code="command_timeout"
                            ) from error
                    reason = str(error) or type(error).__name__
                    self._emit(
                        ErrorMessage(
                            component=ENVIRONMENT,
                            message=f"Could not start gripper opening; continuing home: {reason}",
                            error_code="home_gripper_failed",
                            session_alive=True,
                        )
                    )
                if self.closed.is_set() or request != self._control_request:
                    raise RuntimeSessionCommandError("Home request canceled.", error_code="home_canceled")
            if deadline is not None and time.monotonic() >= deadline:
                raise RuntimeSessionCommandError("Home request expired.", error_code="command_timeout")
            self._go_home(environment)

    def _hold(self, environment: Environment) -> bool:
        if (state := environment.store.read(STATE)) is not None:
            environment.store.write(ACTION, self._hold_target(environment, state.value), timestamp=time.monotonic())
            return True
        return False

    @staticmethod
    def _hold_target(environment: Environment, measured: np.ndarray) -> np.ndarray:
        """Hold measured positions except for command-retaining joints and those left alone by home.

        Such a joint (a gripper, say) is never sent to a measured value. Its reading can run behind
        its motion, and a command for where it was a moment ago would move it back there.
        """
        follower = environment.description.follower
        command = environment.store.read(ACTION)
        if command is None:
            return measured
        retain = np.asarray(follower.hold_command or (False,) * len(measured))
        if follower.home is not None:
            retain |= np.isnan(follower.home)
        return np.where(retain, command.value, measured)

    def _go_home(self, environment: Environment) -> None:
        """Point the follower at its home pose, due late enough for a slow approach.

        The robot worker steps towards an action stamped in the future, so this one write is the
        whole move; the next control, or a hold, replaces it.

        Raises:
            RuntimeSessionCommandError: The follower has no home pose, or has not said where it is.
        """
        home = environment.description.follower.home
        if home is None:
            raise RuntimeSessionCommandError("This robot has no home pose configured.", error_code="no_home_pose")
        state = environment.store.read(STATE)
        if state is None:
            raise RuntimeSessionCommandError(
                "The robot has not reported its position yet.", error_code="no_robot_state"
            )
        # NaN leaves a joint as it is, a gripper, say: it keeps its command and does not set the pace.
        left_alone = np.isnan(home)
        target = np.where(left_alone, self._hold_target(environment, state.value), home)
        duration = max(_HOME_MIN_S, float(np.abs(target - state.value)[~left_alone].max(initial=0.0)) / _HOME_SPEED)
        environment.store.write(ACTION, target, timestamp=time.monotonic() + duration)
        logger.info("Session {} moves the follower to its home pose over {:.1f} s", self.id, duration)

    @asynccontextmanager
    async def _watched_control(self, config: ControlConfig, environment: Environment) -> AsyncIterator[Control]:
        if isinstance(config, TeleopControlConfig) and environment.description.autopilot:
            raise ValueError(
                "The simulation's autopilot leads this follower only while it records automatically: "
                "use Record automatically on the recording page"
            )
        try:
            if isinstance(config, ModelControlConfig):
                await self._start_observer(environment.store, hz=config.hz)
            control = build_control(
                config, environment.store, environment.leader, self._model.value, self.bus, observer=self._observer
            )
            async with self._reported(_CONTROL, control):
                yield control
        finally:
            observer, self._observer = self._observer, None
            if observer is not None:
                observer.set_store(None)
                await observer.__aexit__(None, None, None)

    async def _start_observer(self, store: Store, *, hz: float) -> None:
        """Start a fresh recording for this model run; visualization is best-effort."""
        rerun_settings = get_settings().rerun
        if not rerun_settings.enabled:
            return
        observer = RerunObserver(f"{self.id}-{uuid4().hex}", settings=rerun_settings, hz=hz)
        observer.set_store(store)
        try:
            await observer.__aenter__()
        except Exception:
            logger.exception("Session {} could not start Rerun; continuing without visualization", self.id)
        else:
            self._observer = observer

    @asynccontextmanager
    async def _autopilot_control(self, control: AutopilotControl) -> AsyncIterator[Control]:
        async with self._reported(_CONTROL, control):
            yield control

    def check_command(self, command: str) -> None:
        """Refuse a client's manual episode command while autopilot recording runs: it starts and ends the episodes.

        Raises:
            RuntimeSessionCommandError: Refused.
        """
        if command in _MANUAL_EPISODE_COMMANDS and (shown := self._autopilot_shown) is not None and shown.running:
            raise RuntimeSessionCommandError("Stop automatic recording first.", error_code="autopilot_recording")

    async def start_autopilot_recording(self, command: StartAutopilotRecordingCommand) -> None:
        """Record the simulation's demonstrator into the loaded dataset (see ``autopilot_recording.py``).

        Its control replaces the one driving the follower now, as any control change does.

        Raises:
            RuntimeSessionCommandError: Nothing to record from or into, it runs already, or the simulation
                refuses; nothing changed. Or its control did not start: the follower holds.
        """
        async with self._lock:
            loaded = self._environment.require("Load an environment first.")
            loaded.environment.require_confirmed_settings()
            description, endpoint = self._autopilot_preconditions(loaded, command)
            try:
                recording = AutopilotRecording(
                    bus=self.bus,
                    store=loaded.environment.store,
                    dataset_id=command.dataset_id,
                    http_url=endpoint.http_url,
                    spec=description.autopilot_spec,
                    payload=description.follower_payload,
                    options=command.options,
                    emit=lambda: self._emit(StateMessage(data=self.state())),
                    transport=self._autopilot_transport,
                )
            except ValueError as error:  # not an address on this machine
                raise RuntimeSessionCommandError(str(error), error_code="autopilot_refused") from error
            control = await recording.open()
            self._autopilot_shown = recording
            await self._control.unload()
            self._hold(loaded.environment)
            try:
                await self._control.load(self._autopilot_control(control))
            except Exception:
                await recording.abandon()
                self._emit(StateMessage(data=self.state()))
                raise
            self._autopilot = recording
            recording.start(self._on_autopilot_end)
            name = description.robot_names.get(description.follower.robot_id)
            logger.info("Session {} records the autopilot of {!r} ({})", self.id, name, recording.state.scene)
        self._emit(StateMessage(data=self.state()))

    def _autopilot_preconditions(
        self, loaded: LoadedEnvironment, command: StartAutopilotRecordingCommand
    ) -> tuple[EnvironmentDescription, SimulationEndpoint]:
        """Hold the lock. What autopilot recording starts from, or why it cannot start; changes nothing.

        Raises:
            RuntimeSessionCommandError: Why it cannot start.
        """
        if self._autopilot is not None:
            raise RuntimeSessionCommandError(
                "Automatic recording is already running.", error_code="autopilot_recording"
            )
        description = loaded.environment.description
        name = description.robot_names.get(description.follower.robot_id, "the follower")
        if not description.autopilot:
            raise RuntimeSessionCommandError(
                "Automatic recording needs an environment whose teleoperator is the simulation's autopilot.",
                error_code="autopilot_refused",
            )
        if description.autopilot_spec is None:
            raise RuntimeSessionCommandError(
                f"The simulation of {name!r} has no autopilot to record: update its plugin.",
                error_code="autopilot_refused",
            )
        recording = self._dataset.value
        if recording is None:
            raise RuntimeSessionCommandError("Load a dataset to record into first.", error_code="no_dataset")
        if recording.dataset.id != command.dataset_id:
            raise RuntimeSessionCommandError(
                "Another dataset is loaded than the one to record into.", error_code="dataset_changed"
            )
        if recording.status.is_recording:
            raise RuntimeSessionCommandError(
                "Save or discard the episode being recorded first.", error_code="episode_open"
            )
        endpoint = self._resolve.simulation(description.follower.robot_id) if self._resolve.simulation else None
        if endpoint is None:
            raise RuntimeSessionCommandError(
                f"Start the simulation of {name!r} from Studio first: automatic recording records only a "
                "simulation Studio started.",
                error_code="simulation_not_running",
            )
        if (
            endpoint.http_url != description.simulation_url
            or self._connected_runs.get(description.follower.robot_id, endpoint.run) != endpoint.run
        ):
            raise RuntimeSessionCommandError(
                f"The simulation of {name!r} started again since the environment connected: reload the environment.",
                error_code="environment_stale",
            )
        return description, endpoint

    async def stop_autopilot_recording(self) -> None:
        """Stop autopilot recording: the follower holds, and an episode being recorded is discarded. A no-op
        when it does not run."""
        async with self._lock:
            await self._stop_autopilot("Stopped.")
        self._emit(StateMessage(data=self.state()))

    async def _stop_autopilot(self, message: str, *, failed: bool = False) -> None:
        """Hold the lock. End autopilot recording if it runs, and take its control out: the follower holds.

        Waits for its stop (a save in progress finishes first), so nothing else touches the dataset or the
        follower meanwhile.
        """
        recording, self._autopilot = self._autopilot, None
        if recording is None:
            return
        await recording.stop(message, failed=failed)
        await self._drop_autopilot_control(recording)

    async def _drop_autopilot_control(self, recording: AutopilotRecording) -> None:
        """Hold the lock. Unload *recording*'s control if it still drives; it already wrote its hold."""
        if recording.control is not None and self._control.value is recording.control:
            await self._control.unload()

    def _on_autopilot_end(self, recording: AutopilotRecording) -> None:
        """Autopilot recording ended by itself (done, failed): take its control out, in the background."""
        task = asyncio.create_task(self._autopilot_ended(recording))
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _autopilot_ended(self, recording: AutopilotRecording) -> None:
        async with self._lock:
            if self._autopilot is not recording:
                return  # stopped meanwhile, which took the control out
            self._autopilot = None
            await self._drop_autopilot_control(recording)
        self._emit(StateMessage(data=self.state()))

    def _run_now(self, description: EnvironmentDescription) -> str | None:
        """Which run of the follower's simulation serves where the description points, if known.

        Studio's own simulation knows it from its supervisor; otherwise the last one reported.
        """
        robot = description.follower.robot_id
        if self._resolve.simulation is not None and (endpoint := self._resolve.simulation(robot)) is not None:
            return endpoint.run if endpoint.http_url == description.simulation_url else None
        if (reported := self._simulations.get(robot)) is not None and reported[0] == description.simulation_url:
            return reported[1]
        return None

    def _note_connected(self, description: EnvironmentDescription, run: str | None) -> None:
        """Hold the lock. Remember which run the devices connected to: *run*, taken before they connected.

        Taken before: a simulation that starts again while (or after) the devices connect is then a
        new run when it is reported, even on the same address.
        """
        if run is not None:
            self._connected_runs[description.follower.robot_id] = run

    async def reload_environment(self) -> None:
        """Ask the environment to connect its devices again; the store and the dataset stay.

        An environment loaded from a draft is looked up again first, so that its devices connect
        to where they are now: a simulation that started again serves on another address.

        Raises:
            RuntimeSessionCommandError: No environment is loaded, or a device failed to connect;
                the environment stays loaded then, failed, to try again. Or the environment no
                longer has the robots and spec it was loaded with: load it again instead.
        """
        await self._reload(expected=None)

    async def _reload(self, *, expected: int | None, lookup_failed: Callable[[Exception], None] | None = None) -> bool:
        """Reload the environment; with *expected*, only the one of that generation, else nothing.

        The draft is looked up under the lock, unlike a load's: reloads run one at a time, each
        connecting to where the devices are when it runs, so an older one cannot undo a newer one.
        With *lookup_failed*, a failed lookup is handed to it, still under the lock, instead of
        raised: what it reports then comes before whatever the next reload reports.

        Returns:
            Whether it reloaded: ``False`` when *expected* is no longer loaded, the session closed,
            or the lookup failed and went to *lookup_failed*.
        """
        async with self._lock:
            if expected is not None and (self.closed.is_set() or self._generation != expected):
                return False
            loaded = self._environment.require("Load an environment first.")
            if self._draft is not None:
                try:
                    current = await self._resolve.environment(self._draft)
                    self._describe_again(loaded, await describe_environment(current, self._robot_factory))
                except Exception as error:
                    if lookup_failed is None:
                        raise
                    lookup_failed(error)
                    return False
            # The control borrows the leader, and the episode records the devices being replaced.
            await self._stop_autopilot("The environment was reloaded.")
            await self._control.unload()
            await self._stop_recording()
            # What the old devices left must not pass for what the new ones measure.
            loaded.environment.store.invalidate_all()
            try:
                run = self._run_now(loaded.environment.next_description)
                await self.bus.request(RELOAD, ReloadEnvironment(), CommandDone, timeout=_RELOAD_S)
                self._note_connected(loaded.environment.description, run)
            except BusRequestError as error:
                raise RuntimeSessionCommandError(error.message, error_code=error.error_code) from error
            finally:
                self._emit(StateMessage(data=self.state()))
        return True

    def _describe_again(self, loaded: LoadedEnvironment, description: EnvironmentDescription) -> None:
        """Have the loaded environment connect as *description* says from its next reload; hold the lock.

        Raises:
            RuntimeSessionCommandError: It has other robots or another spec than the store and
                the claims were made for.
        """
        held = loaded.environment.description
        if description.spec != held.spec or description.robot_names.keys() != held.robot_names.keys():
            raise RuntimeSessionCommandError(
                f"Environment {held.name!r} changed since it was loaded; load it again.",
                error_code="environment_changed",
            )
        loaded.environment.stage_reload(description)

    async def follow_simulation(self, robot_id: UUID, http_url: str, run: str) -> None:
        """The simulation of *robot_id* runs at *http_url*: follow it there if the environment drives that robot.

        A simulation that starts again may serve on another address, where the loaded
        environment's cameras and leader do not look; the environment is reloaded on the new one,
        once per *run* of the simulation (a new start may reuse an address a failed follow tried).
        It runs to the end even if the caller is cancelled: a reload left halfway would outlive the
        session's teardown.
        """
        self._simulations[robot_id] = (http_url, run)
        with anyio.CancelScope(shield=True):
            await self._follow()

    async def _follow(self) -> None:
        """Follow a new run of the follower's simulation: a restart (a new instance), on any address.

        What the devices connected to is gone, so whatever drives or records the follower stops first:
        autopilot recording ends, the follower holds, an open episode is discarded, and the store
        forgets every sample. Only an idle session (no control, no episode) reloads by itself, on the
        new address; any other one reports its environment failed, to reload when the user chooses.
        A failure before the devices reload (the simulation stopped again, serves other cameras now)
        fails the environment, saying why, as nothing else would; it can be reloaded.
        """
        async with self._lock:  # a load in progress finishes first
            loaded = self._environment.value
            if self.closed.is_set() or loaded is None:
                return
            description = loaded.environment.description
            robot = description.follower.robot_id
            reported = self._simulations.get(robot)
            if description.simulation_url is None or reported is None:
                return
            target, run = reported
            connected = self._connected_runs.get(robot)
            if target == description.simulation_url and connected in {None, run}:
                # Same address and run, or loaded before this session heard of the simulation: it
                # connected to the one serving there now.
                self._connected_runs[robot] = run
                return
            generation = self._generation
            if self._followed == (generation, run, target):
                return
            self._followed = (generation, run, target)
            name = description.robot_names.get(robot)
            busy = self._autopilot is not None or self._control.value is not None or self._recording_open()
            if busy:
                message = f"The simulation of {name!r} started again; reload the environment to go on."
                logger.info("Session {}: {}", self.id, message)
                await self._stop_autopilot(f"The simulation of {name!r} started again.", failed=True)
                await self._control.unload()
                await self._stop_recording()
                loaded.environment.store.invalidate_all()
                loaded.environment.failure = message  # what Start checks, as for a device that failed
                publish_status(self.bus, ENVIRONMENT, "failed", message)
                self._emit(StateMessage(data=self.state()))
                return
        logger.info(
            "Session {}: the simulation of {!r} runs again at {}; reloading the environment", self.id, name, target
        )

        def lookup_failed(error: Exception) -> None:
            message = f"The simulation of {name!r} started again at {target}: {_command_error(error).message}"
            logger.warning("Session {} could not follow: {}", self.id, message)
            if not self.closed.is_set():  # a stop waits for this lookup; the closing session reports nothing
                loaded.environment.failure = message  # what Start checks, as for a device that failed
                publish_status(self.bus, ENVIRONMENT, "failed", message)

        try:
            await self._reload(expected=generation, lookup_failed=lookup_failed)
        except Exception as error:
            # The devices did not reconnect: the environment reported that itself, failed.
            logger.warning("Session {} could not follow: {}", self.id, _command_error(error).message)

    def _recording_open(self) -> bool:
        recording = self._dataset.value
        return recording is not None and recording.status.is_recording

    async def apply_saved_robot(self, robot: ReadableRobot) -> None:
        """Take a robot's newly saved settings, if the loaded environment uses that robot.

        A follower that nothing is moving takes what its driver can change while connected.
        Whatever is left is used the next time the robot connects, and the socket is told to
        reload the environment. Settings that cannot be used are reported the same way, and the
        environment keeps running as it is. Nothing is raised: the robot is saved either way.
        """
        async with self._lock:
            loaded = self._environment.value
            if loaded is None or self.closed.is_set():
                return
            environment = loaded.environment
            description = environment.description
            current = next(
                (
                    recipe
                    for recipe in (description.follower, description.leader)
                    if recipe is not None and recipe.robot_id == robot.id
                ),
                None,
            )
            if current is None:
                return
            environment.discard_pending(current)
            try:
                check_robot_role(robot, self._robot_factory, follower=current is description.follower)
                driver, _definition = await self._robot_factory.build_robot_driver(robot, self._robot_factory)
                recipe = RobotRecipe.from_driver(robot.id, driver)
            except Exception as error:  # whatever a plugin's builder raises is reported, not raised
                self._report_robot_settings(
                    environment,
                    robot.id,
                    f"The saved settings of robot {robot.name!r} cannot be used: {error}",
                    "robot_settings_invalid",
                )
                return
            if recipe.driver == current.driver:
                self._report_robot_settings(environment, robot.id)
                return
            if recipe.joint_names != current.joint_names:
                # The store is laid out for the joints the environment was loaded with.
                self._report_robot_settings(
                    environment,
                    robot.id,
                    f"Robot {robot.name!r} was saved with other joints. Load the environment again to use it.",
                    "environment_load_required",
                )
                return
            live = current is description.follower and self._follower_at_rest(environment)
            if await environment.use(recipe, live=live):
                logger.info("Session {} applied the saved settings of robot {!r}", self.id, robot.name)
                self._report_robot_settings(environment, robot.id)
            else:
                self._report_robot_settings(
                    environment,
                    robot.id,
                    f"Robot {robot.name!r} has new settings. Reload the environment to apply them.",
                    "environment_reload_required",
                )

    def _follower_at_rest(self, environment: Environment) -> bool:
        """Whether nothing is moving the follower: no control runs, and it is not on its way home."""
        action = environment.store.read(ACTION)
        return self._control.value is None and (action is None or action.timestamp <= time.monotonic())

    def _report_robot_settings(
        self, environment: Environment, robot_id: UUID, message: str | None = None, error_code: str | None = None
    ) -> None:
        environment.set_settings_notice(robot_id, message)
        if message and error_code:
            self._emit(ErrorMessage(component=ENVIRONMENT, message=message, error_code=error_code, session_alive=True))
        self._emit(StateMessage(data=self.state()))

    async def unload_environment(self) -> None:
        """Stop the control and disconnect the environment. A no-op when none is loaded.

        The store and the dataset stay, until an environment with another spec needs a new store.
        """
        async with self._lock:
            if (environment := self.environment) is None:
                return
            await self._stop_autopilot("The environment was unloaded.")
            await self._control.unload()
            await self._environment.unload()
            self._draft = None
            self._generation += 1
            self._connected_runs.clear()
            logger.info("Session {} unloaded environment {!r}", self.id, environment.name)
        self._emit(StateMessage(data=self.state()))

    async def load_dataset(self, dataset: Dataset, fps: int | None = None) -> None:
        """Start recording into ``dataset`` from the environment's store, at ``fps`` if it has nothing recorded yet.

        Raises:
            RuntimeSessionCommandError: No environment is loaded.
            FeatureSpecMismatchError: The dataset was recorded with joints or cameras this environment lacks.
            WorkerStartupError: The dataset could not be opened for recording.
        """
        async with self._lock:
            environment = self._environment.require("Load an environment first.")
            await self._stop_autopilot("Another dataset was loaded.")
            # Swapping: the loaded one is finished (copied back) first.
            await self._dataset.unload()
            await self._dataset.load(self._recording(dataset, environment.robot_type, fps))
            logger.info("Session {} records into dataset {!r}", self.id, dataset.name)
        self._emit(StateMessage(data=self.state()))

    def _recording(self, dataset: Dataset, robot_type: str, fps: int | None) -> Recording:
        # The store is there with any environment, even one that failed to connect.
        return Recording(dataset, self.id, cast("Store", self._store), robot_type, fps)

    async def load_model(self, model: Model, backend: str, device: str, variant: VariantId = "original") -> None:
        """Load one of ``model``'s exports in its own process, replacing a loaded model.

        Raises:
            RuntimeSessionCommandError: No environment is loaded.
            ValueError: The model has no such export, or does not fit the environment.
            WorkerStartupError: The model could not be loaded.
        """
        async with self._lock:
            environment = self._environment.require("Load an environment first.")
            # Read the export first: one that does not fit is refused before the loaded model and its control stop.
            with self._registry.reading_model_export(model.id, backend, variant):
                candidate = self._process_model(model, backend, device, variant)
                await self._unload_model(environment.environment)
                await self._model.load(self._leased_model(candidate))
            logger.info("Session {} loaded model {!r} ({}, {})", self.id, model.name, backend, device)
        self._emit(StateMessage(data=self.state()))

    def _process_model(self, model: Model, backend: str, device: str, variant: VariantId = "original") -> ProcessModel:
        # The store is there with any environment, even one that failed to connect.
        return ProcessModel(model, self.id, cast("Store", self._store), backend=backend, device=device, variant=variant)

    @asynccontextmanager
    async def _leased_model(self, model: ProcessModel) -> AsyncIterator[ProcessModel]:
        with self._registry.reading_model_export(model.model.id, model.backend, model.variant):
            async with model:
                yield model

    async def unload_model(self) -> None:
        """Stop a model control, then the model. A no-op when none is loaded."""
        async with self._lock:
            if (loaded := self._environment.value) is not None:
                await self._unload_model(loaded.environment)
            else:
                await self._model.unload()
        self._emit(StateMessage(data=self.state()))

    async def _unload_model(self, environment: Environment) -> None:
        """Hold the lock. A control driving the follower with the model holds it first."""
        if (control := self._control.value) is not None and isinstance(control.config, ModelControlConfig):
            await self._switch_control(environment, None)
        await self._model.unload()

    async def unload_dataset(self) -> UnloadDatasetResult | None:
        """Stop recording and copy what was recorded back into the dataset. A no-op when none is loaded.

        Unloading is as before; only what the dataset worker reports about it is read afterwards.

        Returns:
            When only removing the cache failed, a result with that ``warning``: after the recording was saved,
            after it was copied following a failed Accept (not confirmed), or when there was nothing to save.

        Raises:
            RuntimeSessionCommandError: ``recording_not_saved`` when finalizing failed, before anything was copied
                (the message names where the recording was left); ``recording_outcome_unknown`` when copying back
                did not end cleanly or the worker failed for another reason. The dataset is unloaded either way.
        """
        recording, failure = await self._unload_dataset()
        if recording is None or failure is None:
            return None
        name = recording.dataset.name
        if _failed_with(failure, RecordingCleanupError):
            warning = f"The recording was saved into dataset {name!r}, but {_message(failure)}"
            logger.warning(warning)
            return UnloadDatasetResult(warning=warning)
        if _failed_with(failure, UnconfirmedCleanupError):
            warning = f"The recording was copied into dataset {name!r}, but {_message(failure)}. Check the dataset."
            logger.warning(warning)
            return UnloadDatasetResult(warning=warning)
        if _failed_with(failure, UnusedCacheCleanupError):
            warning = f"No episode was accepted, so nothing was copied into dataset {name!r}, but {_message(failure)}"
            logger.warning(warning)
            return UnloadDatasetResult(warning=warning)
        if _failed_with(failure, RecordingNotSavedError):
            raise RuntimeSessionCommandError(
                f"The recording was not saved into dataset {name!r}: {_message(failure)}",
                error_code="recording_not_saved",
            )
        if _failed_with(failure, RecordingOutcomeUnknownError):
            raise RuntimeSessionCommandError(
                f"Studio could not tell whether the recording into dataset {name!r} was saved: {_message(failure)}.",
                error_code="recording_outcome_unknown",
            )
        raise RuntimeSessionCommandError(
            f"Studio could not tell whether the recording into dataset {name!r} was saved; its worker failed "
            f"({failure}).",
            error_code="recording_outcome_unknown",
        )

    async def _unload_dataset(self) -> tuple[Recording | None, str | None]:
        """Unload the dataset as before; what was loaded, and why its worker failed, if it did."""
        async with self._lock:
            await self._stop_autopilot("The dataset was unloaded.")
            recording = self._dataset.value
            await self._dataset.unload()
        self._emit(StateMessage(data=self.state()))
        return recording, recording.failure if recording is not None else None

    async def _unload_dataset_command(self, _command: UnloadDatasetCommand) -> BaseModel:
        """``unload_dataset`` for a client: the ack carries a cleanup warning, when there is one."""
        try:
            return await self.unload_dataset() or CommandDone()
        except Exception as error:
            raise _command_error(error) from error

    async def start_episode(self, command: StartEpisodeCommand) -> RecordingStatus:
        """Open an episode, unless the environment has failed: it would record nothing that moves.

        Only reads the session's state; the dataset worker then checks the task and the free disk, as before.

        Raises:
            RuntimeSessionCommandError: ``command_unavailable`` without a dataset, as before, ``environment_failed``,
                or what the dataset worker refused (``task_required``, ``episode_open``, ``low_disk``, ...).
        """
        if self._dataset.value is None:
            raise RuntimeSessionCommandError(
                "Nothing can start_episode right now; load what it needs first.", error_code="command_unavailable"
            )
        loaded = self._environment.value
        if loaded is not None and loaded.environment.failure is not None:
            raise RuntimeSessionCommandError(
                f"The environment failed ({loaded.environment.failure}). Reload it, then start the episode.",
                error_code="environment_failed",
            )
        try:
            # Within the client's own deadline, which the worker checks again just before it opens the episode,
            # and without a thread of its own, so the start takes one executor thread (the socket's), as on main.
            return await self.bus.request_in_loop(
                dataset_rpc.START, command, RecordingStatus, timeout=_COMMAND_WAIT_S, deadline=DEADLINE.get()
            )
        except BusRequestError as error:
            raise RuntimeSessionCommandError(error.message, error_code=error.error_code) from error
        except NoResponderError as error:
            raise RuntimeSessionCommandError(
                "Nothing can start_episode right now; load what it needs first.", error_code="command_unavailable"
            ) from error
        except TimeoutError as error:
            raise RuntimeSessionCommandError(
                "start_episode did not finish in time", error_code="command_timeout"
            ) from error

    async def _stop_recording(self) -> None:
        """Hold the lock. Discard the episode being recorded, when what it records from changes or fails."""
        dataset = self._dataset.value
        if dataset is None or not dataset.status.is_recording:
            return
        try:
            await self.bus.request(
                command_key("discard_episode"), DiscardEpisodeCommand(request_id=""), RecordingStatus, timeout=5.0
            )
        except Exception:  # the dataset worker reports its own failure
            logger.exception("Session {} could not discard the open episode", self.id)

    @asynccontextmanager
    async def _reported(self, component: str, worker: ThreadWorker[Any]) -> AsyncIterator[None]:
        """Run a control, reporting its status for it, as the other parts report their own."""
        publish_status(self.bus, component, "starting")
        try:
            await worker.__aenter__()
        except Exception as error:
            publish_status(self.bus, component, "failed", str(error))
            raise
        publish_status(self.bus, component, "running")
        watch = asyncio.create_task(self._report_death(component, worker))
        try:
            yield
        finally:
            watch.cancel()
            await worker.__aexit__(None, None, None)
            if not worker.failure:
                publish_status(self.bus, component, "stopped")

    async def _report_death(self, component: str, worker: ThreadWorker[Any]) -> None:
        await worker.wait_stopped()
        publish_status(self.bus, component, "failed", worker.failure or "stopped unexpectedly")

    # What the session does when its parts report; each part says why on the bus itself.

    async def _on_environment(self, status: StatusMessage) -> None:
        """A failed environment stays loaded, to be reloaded; nothing drives or records it meanwhile."""
        if status.state == "failed":
            async with self._lock:
                await self._stop_autopilot(f"The environment failed: {status.error}", failed=True)
                await self._control.unload()
                await self._stop_recording()
            self._emit(StateMessage(data=self.state()))

    async def _on_control(self, status: StatusMessage) -> None:
        """A failed control is dropped, and the follower holds; the environment stays loaded."""
        if status.state == "failed":
            async with self._lock:
                recording = self._autopilot
                if recording is not None and self._control.value is recording.control:
                    await self._stop_autopilot(f"Following the demonstrator failed: {status.error}", failed=True)
                if (loaded := self._environment.value) is not None and self._control.value is not None:
                    await self._switch_control(loaded.environment, None)
            self._emit(StateMessage(data=self.state()))

    async def _on_model(self, status: StatusMessage) -> None:
        """A failed model is unloaded, and the follower holds if it was driving it."""
        if status.state != "failed":
            return
        async with self._lock:
            # Ignore a stale startup failure from an earlier load once a healthy model is loaded.
            if (model := self._model.value) is None or model.is_alive:
                return
            if (loaded := self._environment.value) is not None:
                await self._unload_model(loaded.environment)
            else:
                await self._model.unload()
        self._emit(StateMessage(data=self.state()))

    async def _on_dataset(self, status: StatusMessage) -> None:
        """A failed dataset is unloaded."""
        if status.state == "failed":
            await self._unload_dataset()  # it reported why itself

    def _on_recording(self, status: RecordingStatus) -> None:
        """The dataset worker owns its recording state; show whatever it last announced."""
        if (recording := self._dataset.value) is not None:
            recording.status = status
            if status.error is not None:
                publish_status(self.bus, DATASET, "running", status.error)
            self._emit(StateMessage(data=self.state()))

    def _emit(self, event: StateMessage | ErrorMessage) -> None:
        if self._observer is not None:
            self._observer.emit_session(event)
        if self._bus is not None:
            self._bus.publish(EVENTS, event)
        if event.type == "state":
            self._registry.changed()


def _describe_control(config: ControlConfig) -> str:
    """The control's settings as one line: ``task='pick', hz=30.0, grace_s=3.0, mode='sync', request_threshold=0.5``."""
    fields = config.model_dump(exclude={"type"})
    fields.update(fields.pop("execution", {}))
    return ", ".join(f"{name}={value!r}" for name, value in fields.items())


def _model_mismatch(model: ProcessModel, spec: FeatureSpec) -> str | None:
    """Why the loaded model would not fit a store with ``spec``, or ``None``."""
    try:
        model_inputs(model.export_dir, spec)
    except ValueError as error:
        return str(error)
    return None


def _as_command(name: str, run: Callable[[Any], Awaitable[None]]) -> Callable[[Any], Awaitable[CommandDone]]:
    """A bus handler for a session command, failing with an error code its requester can show."""

    async def handle(command: Any) -> CommandDone:
        try:
            await run(command)
        except Exception as error:
            refused = _command_error(error)
            if refused.error_code != "internal_error":  # an internal error is logged with its traceback
                logger.warning("Session command {} refused ({}): {}", name, refused.error_code, refused.message)
            raise refused from error
        return CommandDone()

    return handle


_ERROR_CODES: tuple[tuple[type[Exception], str], ...] = (
    (FeatureSpecMismatchError, "feature_mismatch"),  # before ValueError, which it is
    (TimeoutError, "command_timeout"),
    (ValueError, "invalid_session_command"),
)


def _command_error(error: Exception) -> AppBaseException:
    if isinstance(error, AppBaseException):
        return error
    if isinstance(error, WorkerStartupError):
        return RuntimeSessionCommandError(f"{error.worker_name}: {error.reason}", error_code="device_connection_failed")
    code = next((code for kind, code in _ERROR_CODES if isinstance(error, kind)), None)
    if code is None:
        logger.opt(exception=error).error("Runtime session command failed")
        code = "internal_error"
    return RuntimeSessionCommandError(str(error) or type(error).__name__, error_code=code)


class UnloadDatasetResult(BaseModel):
    """What the ack of ``unload_dataset`` carries when the recording was saved with something to say."""

    warning: str


def _failed_with(failure: str, kind: type[Exception]) -> bool:
    """Whether a worker's reported failure is an exception of ``kind``: the report starts with its full name."""
    return failure.startswith(f"{kind.__module__}.{kind.__qualname__}:")


def _message(failure: str) -> str:
    """A reported failure without the exception's name in front."""
    return failure.partition(": ")[2] or failure
