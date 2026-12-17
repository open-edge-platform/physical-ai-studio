# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Fresh-process runtime probes and bounded worker teardown checks."""

from __future__ import annotations

import contextlib
import json
import math
import os
import signal
import subprocess  # noqa: S404  # Fixed probe scripts, no shell, and explicit timeouts.
import sys
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path

from .report import CheckResult, redact_diagnostic

_PROCESS_DRAIN_SECONDS = 5.0
_PROBE_IMPORTS = ("torch", "lerobot", "executorch", "physicalai.isolate")
_DIAGNOSTIC_TAIL_BYTES = 4096

# ruff: noqa: TRY301  # Tier-3 validation raises into its check-result boundary.


def _process_snapshot() -> dict[int, tuple[int, int, int, str]] | None:
    """Return Linux PID parent/group/session/state data without shelling out."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return None
    result: dict[int, tuple[int, int, int, str]] = {}
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "stat").read_text(encoding="ascii", errors="replace")
            fields = raw[raw.rfind(")") + 2 :].split()
            result[int(entry.name)] = (int(fields[1]), int(fields[2]), int(fields[3]), fields[0])
        except (OSError, ValueError, IndexError):
            continue
    return result


def _descendants(snapshot: Mapping[int, tuple[int, int, int, str]], root_pid: int) -> set[int]:
    children: dict[int, list[int]] = {}
    for pid, (parent, _group, _session, _state) in snapshot.items():
        children.setdefault(parent, []).append(pid)
    found: set[int] = set()
    pending = list(children.get(root_pid, ()))
    while pending:
        pid = pending.pop()
        found.add(pid)
        pending.extend(children.get(pid, ()))
    return found


def child_process_ids() -> set[int] | None:
    """Snapshot descendants and process groups created under this host process.

    Returns:
        Process IDs, or ``None`` when process inspection is unavailable.
    """
    snapshot = _process_snapshot()
    if snapshot is None:
        return None
    root = snapshot.get(os.getpid())
    if root is None:
        return set()
    root_group = root[1]
    descendants = _descendants(snapshot, os.getpid())
    child_groups = {snapshot[pid][1] for pid in descendants if snapshot[pid][1] != root_group}
    return descendants | {pid for pid, info in snapshot.items() if info[1] in child_groups}


def _wait_for_exit(pids: set[int], *, timeout_s: float, ignore_zombies: bool = True) -> set[int]:
    deadline = time.monotonic() + timeout_s
    remaining = set(pids)
    while remaining and time.monotonic() < deadline:
        snapshot = _process_snapshot()
        if snapshot is None:
            return set()
        remaining = {
            pid for pid in remaining if pid in snapshot and not (ignore_zombies and snapshot[pid][3] in {"Z", "X"})
        }
        if remaining:
            time.sleep(0.05)
    return remaining


def check_worker_teardown(baseline_pids: set[int] | None, active_pids: set[int] | None) -> CheckResult:
    """Confirm model.close() left no newly observed inference worker alive.

    Returns:
        Passed, failed, or skipped worker teardown result.
    """
    started = time.perf_counter()
    name = "worker_teardown"
    if baseline_pids is None or active_pids is None or _process_snapshot() is None:
        return CheckResult(
            name=name,
            status="skipped",
            message="Worker process teardown is not observable on this platform.",
            duration_ms=max(0.0, (time.perf_counter() - started) * 1000.0),
            metrics={"observable": False},
        )
    spawned = active_pids - baseline_pids - {os.getpid()}
    remaining = _wait_for_exit(spawned, timeout_s=_PROCESS_DRAIN_SECONDS)
    elapsed = max(0.0, (time.perf_counter() - started) * 1000.0)
    if remaining:
        return CheckResult(
            name=name,
            status="failed",
            message=f"Model close left {len(remaining)} inference worker process(es) alive.",
            duration_ms=elapsed,
            metrics={"observable": True, "remaining_workers": len(remaining)},
        )
    return CheckResult(
        name=name,
        status="passed",
        message="No newly observed inference worker remained after model close.",
        duration_ms=elapsed,
        metrics={"observable": True, "remaining_workers": 0},
    )


def _encode(value: object) -> object:  # noqa: PLR0911  # Explicitly handles each supported JSON input type.
    import numpy as np  # noqa: PLC0415

    if isinstance(value, np.ndarray):
        if value.dtype.kind in {"U", "S"}:
            return {"$strings": value.tolist()}
        return {"$array": value.tolist(), "$dtype": value.dtype.str}
    if isinstance(value, np.generic):
        return _encode(value.item())
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            msg = "Tier-3 input object keys must be strings."
            raise TypeError(msg)
        return {key: _encode(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        if all(isinstance(item, str) for item in value):
            return {"$strings": list(value)}
        return [_encode(child) for child in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    msg = f"Tier-3 input type {type(value).__name__} is not finite JSON data."
    raise TypeError(msg)


_TIER3_SCRIPT = r"""
import json, sys
import numpy as np
from physicalai.inference.model import InferenceModel

def decode(value):
    if isinstance(value, dict) and "$array" in value and "$dtype" in value:
        return np.asarray(value["$array"], dtype=value["$dtype"])
    if isinstance(value, dict) and "$strings" in value:
        return list(value["$strings"])
    if isinstance(value, dict):
        return {key: decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode(item) for item in value]
    return value

package, policy, device = sys.argv[1:]
payload = json.load(sys.stdin)
inputs = decode(payload["inputs"])
expected_chunk = int(payload["expected_chunk_size"])
with InferenceModel(package, policy_name=policy, device=device, **payload["model_kwargs"]) as model:
    model.reset()
    actions = np.asarray(model.predict_action_chunk(inputs))
    if model.chunk_size != expected_chunk or actions.ndim != 2 or actions.shape[0] != expected_chunk:
        raise ValueError("Tier-3 action shape disagrees with expected chunk metadata")
    if not np.isfinite(actions).all():
        raise ValueError("Tier-3 inference returned non-finite actions")
forbidden = ("torch", "lerobot", "executorch", "physicalai.isolate")
loaded = sorted(name for name in sys.modules if any(name == item or name.startswith(item + ".") for item in forbidden))
if loaded:
    raise RuntimeError("Tier-3 runtime imported forbidden modules: " + ", ".join(loaded))
"""


def _session_pids(session_id: int) -> set[int] | None:
    snapshot = _process_snapshot()
    if snapshot is None:
        return None
    return {pid for pid, (_parent, _group, session, _state) in snapshot.items() if session == session_id}


def _kill_probe(process: subprocess.Popen[bytes]) -> None:
    if hasattr(os, "killpg"):
        with contextlib.suppress(OSError):
            os.killpg(process.pid, signal.SIGKILL)
    elif process.poll() is None:
        with contextlib.suppress(OSError):
            process.kill()


def _cleanup_probe(process: subprocess.Popen[bytes]) -> set[int]:
    if process.poll() is None:
        _kill_probe(process)
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            process.communicate(timeout=2)
    session = _session_pids(process.pid) if hasattr(os, "killpg") else None
    if not session:
        return set()
    snapshot = _process_snapshot() or {}
    living = {pid for pid in session if pid in snapshot and snapshot[pid][3] not in {"Z", "X"}}
    if living:
        _kill_probe(process)
        # A child can move to another process group while retaining the probe session.
        for pid in living - {process.pid}:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)
    return _wait_for_exit(session, timeout_s=2.0, ignore_zombies=True)


def _diagnostic_tail(stream: object, private_paths: tuple[str, ...]) -> str:
    stream.seek(0, os.SEEK_END)  # type: ignore[attr-defined]
    size = stream.tell()  # type: ignore[attr-defined]
    stream.seek(max(0, size - _DIAGNOSTIC_TAIL_BYTES))  # type: ignore[attr-defined]
    return redact_diagnostic(stream.read().decode("utf-8", errors="replace"), private_paths)  # type: ignore[attr-defined]


def check_tier3_isolation(  # noqa: PLR0912, PLR0914, PLR0915  # Owns probe startup, drain, timeout, and cleanup.
    package_dir: str | Path,
    policy: str,
    device: str,
    sample_input: Mapping[str, object],
    expected_chunk_size: int,
    *,
    model_kwargs: Mapping[str, object],
    timeout_s: float = 120.0,
) -> CheckResult:
    """Run model inference in a clean Python process and drain its process session.

    Returns:
        Passed or failed isolation check, including process-drain status.

    Raises:
        TimeoutError: Recorded in the result if fresh-process inference exceeds ``timeout_s``.
        RuntimeError: Recorded in the result if inference fails or leaves workers alive.
    """
    started = time.perf_counter()
    name = "tier3_isolation"
    process: subprocess.Popen[bytes] | None = None
    output = ""
    failure: Exception | None = None
    observable = _process_snapshot() is not None
    package = Path(package_dir).expanduser()
    remaining_after_cleanup: set[int] = set()
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        return CheckResult(name=name, status="failed", message="Tier-3 timeout must be finite and positive.")
    try:  # noqa: PLR1702  # Nested control flow coordinates bounded subprocess cleanup.
        package = package.resolve(strict=True)
        payload = json.dumps(
            {
                "inputs": _encode(dict(sample_input)),
                "model_kwargs": dict(model_kwargs),
                "expected_chunk_size": expected_chunk_size,
            },
            allow_nan=False,
            separators=(",", ":"),
        )
        command = [sys.executable, "-I", "-c", _TIER3_SCRIPT, str(package), policy, device]
        with tempfile.TemporaryFile() as stderr:
            process = subprocess.Popen(  # noqa: S603  # Isolated probe uses a fixed script and no shell.
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=stderr,
                shell=False,
                start_new_session=hasattr(os, "setsid"),
            )
            try:
                process.communicate(input=payload.encode("utf-8"), timeout=timeout_s)
            except subprocess.TimeoutExpired:
                _kill_probe(process)
                with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                    process.communicate(timeout=2)
                output = _diagnostic_tail(stderr, (str(package),))
                msg = "Tier-3 fresh-process inference timed out."
                raise TimeoutError(msg) from None
            output = _diagnostic_tail(stderr, (str(package),))
            if process.returncode:
                msg = f"Tier-3 fresh-process inference exited {process.returncode}."
                raise RuntimeError(msg)
            session = _session_pids(process.pid) if hasattr(os, "killpg") else None
            if session:
                remaining = _wait_for_exit(session, timeout_s=_PROCESS_DRAIN_SECONDS, ignore_zombies=True)
                if remaining:
                    _kill_probe(process)
                    snapshot = _process_snapshot() or {}
                    for pid in remaining - {process.pid}:
                        if pid in snapshot and snapshot[pid][2] == process.pid:
                            with contextlib.suppress(OSError):
                                os.kill(pid, signal.SIGKILL)
                    _wait_for_exit(remaining, timeout_s=2.0, ignore_zombies=True)
                    msg = (
                        f"Tier-3 probe left {len(remaining)} child process(es) after the "
                        f"{_PROCESS_DRAIN_SECONDS:.1f}s drain."
                    )
                    raise RuntimeError(
                        msg,
                    )
            observable = session is not None
    except Exception as error:  # noqa: BLE001  # Child failures are check outcomes, not suite exceptions.
        failure = error
    finally:
        if process is not None:
            try:
                remaining_after_cleanup = _cleanup_probe(process)
            except Exception as error:  # noqa: BLE001  # Cleanup failures are included in the check result.
                failure = error
    elapsed = max(0.0, (time.perf_counter() - started) * 1000.0)
    if remaining_after_cleanup:
        failure = RuntimeError(f"Tier-3 process cleanup left {len(remaining_after_cleanup)} process(es) alive.")
    if failure is not None:
        detail = redact_diagnostic(str(failure), (str(package),))
        if output:
            detail = f"{detail} stderr: {output}"
        return CheckResult(
            name=name,
            status="failed",
            message=detail,
            duration_ms=elapsed,
            metrics={"observable": observable, "remaining_workers": len(remaining_after_cleanup)},
        )
    return CheckResult(
        name=name,
        status="passed",
        message=(
            "Tier-3 inference passed in an isolated process and its session drained."
            if observable
            else "Tier-3 inference passed; process-session leak inspection is unavailable."
        ),
        duration_ms=elapsed,
        metrics={"observable": observable, "remaining_workers": 0, "forbidden_imports": list(_PROBE_IMPORTS)},
    )


__all__ = ["check_tier3_isolation", "check_worker_teardown", "child_process_ids"]
