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
    def __init__(self, log: str, joints: list[str], start: list[float], fail_connect: bool = False) -> None:
        self.log = log
        self._joints = joints
        self._position = np.asarray(start, dtype=np.float64)
        self._fail_connect = fail_connect
        self._connected = False
        self._last: FakeObservation | None = None

    @property
    def joint_names(self) -> list[str]:
        return self._joints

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
        self._last = FakeObservation(self._position.copy(), time.monotonic())
        return self._last

    def send_action(self, action: np.ndarray, *, goal_time: float = 0.1) -> None:
        self._position = np.asarray(action, dtype=np.float64)
        with Path(self.log).open("a") as log:
            log.write(json.dumps({"action": self._position.tolist(), "goal_time": goal_time}) + "\n")


@export_config
class PassiveRobot(FakeRobot):
    """Record connection transitions across spawned worker lifetimes."""

    def __init__(self, log: str, joints: list[str], start: list[float], fail_connect: bool = False) -> None:
        super().__init__(log, joints, start, fail_connect)

    def _record(self, event: str) -> None:
        with Path(f"{self.log}.events").open("a") as stream:
            stream.write(event + "\n")

    def connect_observer(self) -> None:
        self._record("observe")
        if self._fail_connect:
            raise ConnectionError("Passive observer unavailable")
        self._connected = True

    def connect(self) -> None:
        self._record("control")
        super().connect()

    def disconnect(self) -> None:
        self._record("disconnect")
        super().disconnect()


def sent_actions(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
