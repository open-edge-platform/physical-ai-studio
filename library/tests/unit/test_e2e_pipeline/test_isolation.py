# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tier-3 process payload, session draining, and cleanup tests."""

from __future__ import annotations

import contextlib
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.e2e_pipeline import _isolation
from tests.e2e_pipeline._isolation import check_tier3_isolation


def test_tier3_payload_is_sent_over_stdin_not_argv(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    package = tmp_path / "package"
    package.mkdir()
    observed: dict[str, Any] = {}

    class FakeProcess:
        pid = os.getpid()
        returncode = 0

        def communicate(self, *, input: bytes, timeout: float) -> tuple[None, None]:
            observed["payload"] = input
            observed["timeout"] = timeout
            return None, None

        def poll(self) -> int:
            return 0

    def fake_popen(command: list[str], **kwargs: object) -> FakeProcess:
        observed["command"] = command
        observed["kwargs"] = kwargs
        return FakeProcess()

    monkeypatch.setattr(_isolation.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(_isolation, "_session_pids", lambda _session: set())
    sample = {"images": {"top": np.zeros((256, 256, 3), dtype=np.uint8)}}

    result = check_tier3_isolation(
        package,
        "tiny",
        "CPU",
        sample,
        2,
        model_kwargs={"verify": True},
        timeout_s=12.0,
    )

    assert result.status == "passed"
    assert len(observed["payload"]) > 128 * 1024
    assert observed["kwargs"]["stdin"] == _isolation.subprocess.PIPE
    assert observed["payload"].decode("utf-8") not in observed["command"]
    assert all(len(argument) < 128 * 1024 for argument in observed["command"])
    assert observed["timeout"] == 12.0


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="requires Linux process-session inspection")
def test_tier3_waits_for_a_transient_child_in_its_session(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    package = tmp_path / "package"
    package.mkdir()
    monkeypatch.setattr(
        _isolation,
        "_TIER3_SCRIPT",
        """
import subprocess, sys
subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(0.2)'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
""",
    )
    started = time.monotonic()

    result = check_tier3_isolation(
        package,
        "tiny",
        "CPU",
        {"state": np.zeros((1, 3), dtype=np.float32)},
        1,
        model_kwargs={},
        timeout_s=5,
    )

    assert result.status == "passed"
    assert result.metrics["remaining_workers"] == 0
    assert time.monotonic() - started < 5


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="requires Linux process-session inspection")
def test_tier3_fails_and_kills_a_persistent_session_child(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    package = tmp_path / "package"
    package.mkdir()
    pid_path = package / "child.pid"
    monkeypatch.setattr(_isolation, "_PROCESS_DRAIN_SECONDS", 0.1)
    monkeypatch.setattr(
        _isolation,
        "_TIER3_SCRIPT",
        """
import subprocess, sys
from pathlib import Path
package = Path(sys.argv[1])
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
(package / 'child.pid').write_text(str(child.pid), encoding='ascii')
""",
    )

    result = check_tier3_isolation(
        package,
        "tiny",
        "CPU",
        {"state": np.zeros((1, 3), dtype=np.float32)},
        1,
        model_kwargs={},
        timeout_s=10,
    )

    assert result.status == "failed"
    assert "after the 0.1s drain" in result.message
    child_pid = int(pid_path.read_text(encoding="ascii"))
    assert _isolation._wait_for_exit({child_pid}, timeout_s=2.0) == set()


@pytest.mark.skipif(not hasattr(os, "killpg"), reason="requires process groups")
def test_tier3_timeout_cleans_up_process_group(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    package = tmp_path / "package"
    package.mkdir()
    monkeypatch.setattr(
        _isolation,
        "_TIER3_SCRIPT",
        "import time; time.sleep(60)",
    )

    result = check_tier3_isolation(
        package,
        "tiny",
        "CPU",
        {"state": np.zeros(2, dtype=np.float32)},
        1,
        model_kwargs={},
        timeout_s=0.1,
    )

    assert result.status == "failed"
    assert "timed out" in result.message
