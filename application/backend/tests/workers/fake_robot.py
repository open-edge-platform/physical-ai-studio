"""A config-exportable robot driver for the robot worker tests.

It is rebuilt from its config in a spawned child, so it reports through files:
every ``send_action`` appends a JSON line to ``log``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from physicalai.config import export_config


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
    ) -> None:
        """``home`` is a home pose, with ``None`` for a joint it leaves alone; ``auto_home`` asks for
        Auto-home to start switched on. ``lagging`` joints keep reporting their start position whatever
        is commanded, like a gripper whose reading runs behind its motion.
        """
        self.log = log
        self._joints = joints
        self._position = np.asarray(start, dtype=np.float64)
        self._lagging = [joints.index(name) for name in lagging or []]
        self._start = self._position.copy()
        self._fail_connect = fail_connect
        self._home = home
        self.auto_home = auto_home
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
    def device_ids(self) -> tuple[str, ...]:
        return (f"fake:{self.log}",)

    def connect(self) -> None:
        if self._fail_connect:
            raise ConnectionError("Failed to open serial port /dev/fake")
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def is_connected(self) -> bool:
        return self._connected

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
        with Path(self.log).open("a") as log:
            log.write(json.dumps({"action": self._position.tolist(), "goal_time": goal_time}) + "\n")


def sent_actions(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
