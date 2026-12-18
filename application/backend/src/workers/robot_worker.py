"""One robot in its own process: measure into ``state``, follow ``action``.

The worker does not know what writes ``action``; a leader arm, a policy or a
move to a home position all look the same from here. On connect it seeds
``action`` with the measured position, so with nothing driving it the arm holds
still. An action stamped in the future is approached linearly: each tick moves
the last command ``1/hz / time left`` of the way to the action, so it arrives at
the stamp. Anything stamped within a tick is sent as is. The worker interpolates
because drivers may ignore ``goal_time`` (SO-101 does).

Any exception ends the worker. Nothing retries silently.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from loguru import logger

from exceptions import RobotDeviceAlreadyOwnedError
from robots.features import feature_names
from runtime_session.bus import Bus, publish_status
from runtime_session.store import ACTION, STATE, FeatureSpec, Store
from schemas.runtime_session import ApplyRobotSettings, RobotSettingsApplied
from workers.base import ProcessWorker
from workers.rate import Rate

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from contextlib import AbstractContextManager
    from uuid import UUID

    from physicalai.robot import Robot

DEFAULT_ROBOT_HZ = 100.0

SETTINGS = "rpc/environment/follower/settings"
"""Where a session's follower takes newly saved settings: :class:`ApplyRobotSettings`."""


@dataclass(frozen=True, slots=True)
class RobotRecipe:
    """What a child needs to build the robot. Plain data, because it is pickled."""

    robot_id: UUID
    driver: dict[str, Any]
    """The driver as a ``physicalai.config`` dict; rebuilt in the child."""
    joint_names: tuple[str, ...]
    """Store names (``<joint>.pos``), in the driver's order."""
    device_ids: tuple[str, ...]
    hold_command: tuple[bool, ...] = ()
    """Joints that keep their previous command on hold, even without a home pose."""
    home: tuple[float, ...] | None = None
    """The driver's home pose in the order of ``joint_names``, NaN for a joint it leaves alone; ``None`` without one."""
    auto_home: bool = False
    """Whether the driver asks for Auto-home to start switched on."""

    @classmethod
    def from_driver(cls, robot_id: UUID, driver: Robot) -> RobotRecipe:
        """Describe a driver that was built but not connected.

        Raises:
            ValueError: The driver's home pose does not have one value per joint.
        """
        from physicalai.config import Config

        joint_names = tuple(feature_names(list(driver.joint_names)))
        # Optional: a driver without ``home_positions`` has no home pose.
        home = getattr(driver, "home_positions", None)
        if home is not None and len(home) != len(joint_names):
            raise ValueError(f"The robot's home pose has {len(home)} values for its {len(joint_names)} joints")
        retain = getattr(driver, "hold_command_mask", ())
        if len(retain) not in (0, len(joint_names)):
            raise ValueError("The hold command mask must have one flag per joint")
        return cls(
            robot_id=robot_id,
            hold_command=tuple(bool(flag) for flag in retain),
            driver=Config.from_instance(driver).to_dict(),
            joint_names=joint_names,
            device_ids=tuple(driver.device_ids),
            home=None if home is None else tuple(float(value) for value in home),
            # Optional, like the home pose it needs.
            auto_home=bool(getattr(driver, "auto_home", False)),
        )

    @property
    def spec(self) -> FeatureSpec:
        return FeatureSpec(self.joint_names)


@contextmanager
def claim_robot(recipe: RobotRecipe) -> Iterator[None]:
    """Hold a robot's devices exclusively. See :func:`claim_devices`."""
    # Not the SharedRobot name: a SharedRobot seeing its name locked would try to join us.
    with claim_devices(f"studio-worker-{recipe.robot_id}", recipe.device_ids):
        yield


@contextmanager
def claim_devices(name: str, device_ids: tuple[str, ...]) -> Iterator[None]:
    """Hold devices exclusively, against workers, wizards and ``SharedRobot`` owners.

    Taken by the parent, whose open lock file dies with it, so a child that is
    killed cannot leave the device locked. ``name`` must be unique to the holder.

    Raises:
        RobotDeviceAlreadyOwnedError: Something else holds ``name`` or one of the devices.
    """
    # shortcut: physicalai's lock is private API; replace once physicalai exports a device claim.
    from physicalai.robot.transport._lock import DEVICE_KIND, LockContention, acquire_locks

    try:
        locks = acquire_locks(name, device_ids)
    except LockContention as error:
        raise RobotDeviceAlreadyOwnedError(
            device_ids=(error.identity,) if error.kind == DEVICE_KIND else device_ids or None
        ) from error
    try:
        yield
    finally:
        locks.release_all()


class RobotWorker(ProcessWorker["Robot"]):
    """Drive one robot from the store, or only observe it.

    ``observe_only`` never sends an action, for the robot form's live view.
    Connecting still applies the driver's own setup (an SO-101 follower
    enables torque), as attaching a ``SharedRobot`` did.
    """

    stop_timeout_s = 40.0
    """Disconnecting can park the arm first (the reBot B601 at 30 deg/s), which takes longer than the
    default 10 s; a worker killed partway through leaves the arm powered and its driver not torn down."""

    def __init__(
        self,
        recipe: RobotRecipe,
        store_name: str,
        spec: FeatureSpec,
        *,
        hz: float,
        observe_only: bool = False,
        session_id: str | None = None,
        component: str | None = None,
    ) -> None:
        """Pass ``session_id`` and ``component`` to report a failure on that session's bus."""
        super().__init__(name=f"RobotWorker-{recipe.robot_id}")
        self.recipe = recipe
        self.store_name = store_name
        self.spec = spec
        self.hz = hz
        self.observe_only = observe_only
        self.session_id = session_id
        self.component = component
        self._bus: Bus | None = None

    @asynccontextmanager
    async def lifecycle(self) -> AsyncIterator[Robot]:
        from physicalai.config import instantiate

        self._store = Store.attach(self.spec, self.store_name)
        try:
            with Bus.join(self.session_id) if self.session_id else nullcontext() as self._bus:
                driver = cast("Robot", instantiate(self.recipe.driver))
                driver.connect()
                try:
                    self._check_joint_order(driver)
                    if not self.observe_only:
                        observation = driver.get_observation()
                        self._store.write(ACTION, observation.joint_positions, timestamp=observation.timestamp)
                    with self._serve_settings(driver):
                        yield driver
                finally:
                    driver.disconnect()
        finally:
            self._store.close()

    def _serve_settings(self, driver: Robot) -> AbstractContextManager[object]:
        """Answer ``SETTINGS`` while the driver is connected: only a session's follower is asked."""
        if self._bus is None or self.observe_only:
            return nullcontext()

        def apply(request: ApplyRobotSettings) -> RobotSettingsApplied:
            if time.monotonic() >= request.deadline:
                return RobotSettingsApplied(applied=False)
            # Optional: a driver without ``apply_settings`` changes nothing while it is connected.
            take = getattr(driver, "apply_settings", None)
            return RobotSettingsApplied(applied=take is not None and bool(take(request.driver)))

        # Answered on this loop, between two ticks of ``_drive``.
        return self._bus.serve(SETTINGS, ApplyRobotSettings, apply)

    def _check_joint_order(self, driver: Robot) -> None:
        """The store's vectors follow the spec's order; a different robot would get the wrong joints."""
        connected = tuple(feature_names(list(driver.joint_names)))
        if connected != self.spec.joint_names:
            raise RuntimeError(f"Robot reports joints {connected}, the session expects {self.spec.joint_names}")

    async def run_loop(self, context: Robot) -> None:
        try:
            await self._drive(context)
        except Exception as error:
            if self._bus is not None and self.component is not None:
                publish_status(self._bus, self.component, "failed", str(error))
            raise

    async def _drive(self, context: Robot) -> None:
        rate = Rate(self.hz, name=self.name)
        tick = 1.0 / self.hz
        command = None  # the last one sent, not measured: measuring would feed tracking lag back in
        while not self.should_stop():
            observation = context.get_observation()
            self._store.write(STATE, observation.joint_positions, timestamp=observation.timestamp)
            action = None if self.observe_only else self._store.read(ACTION)
            if action is not None:
                if command is None:
                    command = observation.joint_positions
                remaining = action.timestamp - time.monotonic()
                command = command + (action.value - command) * (tick / remaining) if remaining > tick else action.value
                context.send_action(command, goal_time=tick * 3)
            await rate.sleep()
        logger.info("Robot worker {} stopped", self.name)
