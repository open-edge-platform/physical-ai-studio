"""A config-exportable robot driver for the robot worker tests.

It is rebuilt from its config in a spawned child, so it reports through files:
every ``send_action`` appends a JSON line to ``log``.
"""

from __future__ import annotations

import json
import multiprocessing
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from physicalai.config import export_config

if TYPE_CHECKING:
    from multiprocessing.process import BaseProcess
    from multiprocessing.synchronize import Event as ProcessEvent


@dataclass
class FakeObservation:
    joint_positions: np.ndarray
    timestamp: float


def _wait(stop: ProcessEvent, log: str) -> None:
    stop.wait()
    Path(f"{log}.stopped").touch()


@export_config
class FakeRobot:
    def __init__(
        self,
        log: str,
        joints: list[str],
        start: list[float],
        fail_connect: bool = False,
        child_process: bool = False,
    ) -> None:
        """``child_process`` runs a process of the driver's own while connected, as the Franka FR3 driver does."""
        self.log = log
        self._joints = joints
        self._position = np.asarray(start, dtype=np.float64)
        self._fail_connect = fail_connect
        self._child_process = child_process
        self._child: tuple[BaseProcess, ProcessEvent] | None = None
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
        if self._child_process:
            context = multiprocessing.get_context("spawn")
            stop = context.Event()
            child = context.Process(target=_wait, args=(stop, self.log), daemon=True)
            child.start()
            self._child = child, stop
        self._connected = True

    def disconnect(self) -> None:
        if self._child is not None:
            child, stop = self._child
            stop.set()
            child.join(timeout=5.0)
            self._child = None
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


def sent_actions(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
