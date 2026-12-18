"""A config-exportable robot driver for the robot worker tests.

It is rebuilt from its config in a spawned child, so it reports through files:
every ``send_action`` appends a JSON line to ``log``.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from physicalai.config import Config, export_config


@dataclass
class FakeObservation:
    joint_positions: np.ndarray
    timestamp: float


@export_config
class FakeRobot:
    def __init__(
        self,
        log: str,
        joints: list[str],
        start: list[float],
        fail_connect: bool = False,
        home: list[float | None] | None = None,
        auto_home: bool = False,
        lagging: list[str] | None = None,
        gain: float = 1.0,
        open_on_home: bool = False,
    ) -> None:
        """``home`` is a home pose, with ``None`` for a joint it leaves alone; ``auto_home`` asks for
        Auto-home to start switched on. ``lagging`` joints keep reporting their start position whatever
        is commanded, like a gripper whose reading runs behind its motion. ``gain`` is a setting the
        driver can change while it is connected; see :func:`gains`.
        """
        self.log = log
        self._joints = joints
        self._position = np.asarray(start, dtype=np.float64)
        self._lagging = [joints.index(name) for name in lagging or []]
        self._start = self._position.copy()
        self._fail_connect = fail_connect
        self._home = home
        self.auto_home = auto_home
        self._gain = gain
        self.open_on_home = open_on_home
        self._arm_moved = asyncio.Event()
        self._connected = False
        self._last: FakeObservation | None = None

    @property
    def joint_names(self) -> list[str]:
        return self._joints

    @property
    def home_positions(self) -> list[float] | None:
        if self._home is None:
            return None
        return [float("nan") if value is None else value for value in self._home]

    @property
    def pre_home_positions(self) -> list[float] | None:
        return [float("nan"), 0.08] if self.open_on_home else None

    async def prepare_home(self) -> None:
        await asyncio.wait_for(self._arm_moved.wait(), timeout=3)
        # Let the parent hold the arm while this spawned worker is still opening the hand.
        gate = Path(f"{self.log}.pause_opening")
        if gate.exists():
            Path(f"{self.log}.opening").touch()
            while gate.exists():  # noqa: ASYNC110 - the parent runs in a different process
                await asyncio.sleep(0.01)
        try:
            if self._lagging:
                raise RuntimeError("Hand blocked")
        finally:
            Path(f"{self.log}.opening_done").touch()

    @property
    def device_ids(self) -> tuple[str, ...]:
        return (f"fake:{self.log}",)

    def connect(self) -> None:
        if self._fail_connect:
            raise ConnectionError("Failed to open serial port /dev/fake")
        self._record_gain()
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

    def apply_settings(self, config: dict) -> bool:
        """Take the settings of a FakeRobot configured as ``config`` when they differ in ``gain`` at most."""
        own = Config.from_instance(self).to_dict()["init_args"]
        new = config["init_args"]
        if {**own, "gain": None} != {**new, "gain": None}:
            return False
        self._gain = new.get("gain", 1.0)
        self._record_gain()
        return True

    def _record_gain(self) -> None:
        with Path(f"{self.log}.gain").open("a") as log:
            log.write(f"{self._gain}\n")

    def get_observation(self) -> FakeObservation:
        # A test freezes the robot, as a SharedRobot whose owner is gone returns its last state, by
        # touching ``<log>.freeze``.
        if self._last is not None and Path(f"{self.log}.freeze").exists():
            return self._last
        position = self._position.copy()
        position[self._lagging] = self._start[self._lagging]
        self._last = FakeObservation(position, time.monotonic())
        return self._last

    def send_action(self, action: np.ndarray, *, goal_time: float = 0.1) -> None:
        self._position = np.asarray(action, dtype=np.float64)
        if self.open_on_home and self._position[0] != self._start[0]:
            self._arm_moved.set()
        with Path(self.log).open("a") as log:
            log.write(json.dumps({"action": self._position.tolist(), "goal_time": goal_time}) + "\n")


def sent_actions(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def gains(log: Path) -> list[float]:
    """Every ``gain`` the driver ran with: one for each connect, and one for each change while connected."""
    path = Path(f"{log}.gain")
    return [float(line) for line in path.read_text().splitlines()] if path.exists() else []
