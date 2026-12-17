# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Stateless contract checks: discovery, environment, manifest, verification, I/O, teardown, and Tier-3 isolation."""

from __future__ import annotations

import contextlib
import functools
import json
import math
import os
import re
import shutil
import signal
import subprocess  # noqa: S404  # Fixed probe scripts / uv argv, shell=False, bounded timeouts.
import sys
import tempfile
import time
from collections.abc import Callable, Mapping
from importlib.resources import as_file
from pathlib import Path
from typing import TYPE_CHECKING, Literal, ParamSpec

from .metrics import CheckResult, redact

if TYPE_CHECKING:
    from physicalai.engine import Engine, Environment
    from physicalai.inference.model import InferenceModel

P = ParamSpec("P")
_CheckOutcome = tuple[Literal["passed", "skipped"], str, dict[str, object]]

_COMMIT_RE = re.compile(r"^[0-9a-f]{40}\Z")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}\Z")
_MAX_JSON = 1_000_000
_ACTION_RANK = 2
_PROCESS_DRAIN_SECONDS = 5.0
_PROBE_IMPORTS = ("torch", "lerobot", "executorch", "physicalai.isolate")

_DISCOVERY_SCRIPT = r"""
import sys
from physicalai.engine import Engine
engine, policy, backend = sys.argv[1:]
if engine not in Engine.names(): raise ValueError("Engine is not discoverable")
cls = Engine.get(engine)
if policy not in cls.policies(): raise ValueError("Policy is not discoverable")
if backend not in cls.capabilities(policy).export_formats: raise ValueError("Export capability is not discoverable")
forbidden = ("torch", "lerobot", "lightning")
loaded = sorted(n for n in sys.modules if any(n == x or n.startswith(x + ".") for x in forbidden))
if loaded: raise RuntimeError("Discovery imported forbidden modules: " + ", ".join(loaded))
"""

_TIER3_SCRIPT = r"""
import json, sys, numpy as np
from physicalai.inference.model import InferenceModel

def decode(v):
    if isinstance(v, dict) and "$array" in v and "$dtype" in v: return np.asarray(v["$array"], dtype=v["$dtype"])
    if isinstance(v, dict) and "$strings" in v: return list(v["$strings"])
    if isinstance(v, dict): return {k: decode(item) for k, item in v.items()}
    return [decode(item) for item in v] if isinstance(v, list) else v

package, policy, device = sys.argv[1:]
payload = json.load(sys.stdin)
inputs, expected_chunk = decode(payload["inputs"]), int(payload["expected_chunk_size"])
with InferenceModel(package, policy_name=policy, device=device, **payload["model_kwargs"]) as model:
    model.reset()
    actions = np.asarray(model.predict_action_chunk(inputs))
    if model.chunk_size != expected_chunk or actions.ndim != 2 or actions.shape[0] != expected_chunk:
        raise ValueError("Tier-3 action shape disagrees with expected chunk metadata")
    if not np.isfinite(actions).all():
        raise ValueError("Tier-3 inference returned non-finite actions")
forbidden = ("torch", "lerobot", "executorch", "physicalai.isolate")
loaded = sorted(n for n in sys.modules if any(n == x or n.startswith(x + ".") for x in forbidden))
if loaded: raise RuntimeError("Tier-3 runtime imported forbidden modules: " + ", ".join(loaded))
"""


def _ms(start: float) -> float:
    return max(0.0, (time.perf_counter() - start) * 1000.0)


def _check(name: str) -> Callable[[Callable[P, _CheckOutcome]], Callable[P, CheckResult]]:
    def _decorator(fn: Callable[P, _CheckOutcome]) -> Callable[P, CheckResult]:
        @functools.wraps(fn)
        def _wrapped(*args: P.args, **kwargs: P.kwargs) -> CheckResult:
            started = time.perf_counter()
            try:
                status, message, metrics = fn(*args, **kwargs)
            except Exception as error:  # noqa: BLE001  # Contract checks capture failures as typed CheckResults.
                detail = redact(str(error))
                summary = f"{name} failed: {type(error).__name__}"
                return CheckResult(name, "failed", f"{summary}: {detail}" if detail else summary, _ms(started))
            return CheckResult(name, status, message, _ms(started), metrics)

        return _wrapped

    return _decorator


def _read_json(path: Path) -> object:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > _MAX_JSON:
        raise ValueError("Verification metadata must be a small regular file.")

    def _reject(tok: str) -> None:
        raise ValueError(f"Non-finite JSON constant {tok!r}.")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)


@_check("discovery")
def check_discovery(engine: str, policy: str, backend: str, *, torch_free: bool = True) -> _CheckOutcome:
    """Check Engine registration, policy/backend capability, and optional fresh torch-free probe."""
    from physicalai.engine import Engine  # noqa: PLC0415

    if engine not in Engine.names():
        raise ValueError(f"Engine {engine!r} is not registered.")
    cls = Engine.get(engine)
    if policy not in cls.policies():
        raise ValueError(f"Engine {engine!r} does not provide policy {policy!r}.")
    if backend not in cls.capabilities(policy).export_formats:
        raise ValueError(f"Engine {engine!r} does not declare backend {backend!r}.")
    if torch_free:
        proc = subprocess.run(  # noqa: S603  # Fixed probe script and validated IDs, shell=False.
            [sys.executable, "-I", "-c", _DISCOVERY_SCRIPT, engine, policy, backend],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
            shell=False,
        )
        if proc.returncode:
            raise RuntimeError(f"Isolated discovery returned {proc.returncode}: {proc.stderr[-1000:]}")
    return (
        "passed",
        "Engine, policy, backend, and discovery probes passed.",
        {"engine_registered": True, "policy_discovered": True, "backend_declared": True, "torch_free": torch_free},
    )


def _patch_pins(layer: object) -> int:
    identity = getattr(layer, "identity", None)
    data = identity() if callable(identity) else None
    if not isinstance(data, Mapping):
        raise TypeError("Git patch layer must expose identity() returning a mapping.")
    tree, rev, files = data.get("tree"), data.get("revision"), data.get("files")
    if tree is not None and (not isinstance(tree, str) or _COMMIT_RE.fullmatch(tree) is None):
        raise ValueError("Git patch tree must be a 40-char lowercase commit ID.")
    if rev is not None and (not isinstance(rev, str) or _COMMIT_RE.fullmatch(rev) is None):
        raise ValueError("Published patch revision must be a 40-char lowercase commit ID.")
    if data.get("kind") == "published" and tree is None:
        raise ValueError("Published patches require a resulting tree pin.")
    if not isinstance(files, list) or not files:
        raise ValueError("Git patch layer must declare SHA-256-pinned files.")
    for item in files:
        if (
            not isinstance(item, Mapping)
            or not isinstance(item.get("sha256"), str)
            or _SHA256_RE.fullmatch(item["sha256"]) is None
        ):
            raise ValueError("Git patch file has an invalid SHA-256 pin.")
    return len(files)


def _env_info(environment: Environment) -> dict[str, object]:
    from physicalai.isolate import BundledProject, GitProject  # noqa: PLC0415

    source, name = environment.source, environment.name or "default"
    if isinstance(source, GitProject):
        if not isinstance(source.revision, str) or _COMMIT_RE.fullmatch(source.revision) is None:
            raise ValueError("Git worker source needs a 40-char lowercase commit ID.")
        return {
            "name": name,
            "source": "git",
            "revision": source.revision,
            "patch_files": sum(_patch_pins(x) for x in source.layers),
        }
    if isinstance(source, BundledProject):
        with as_file(source.path) as project:
            root = Path(project)
            if (
                root.is_symlink()
                or not root.is_dir()
                or any((root / f).is_symlink() or not (root / f).is_file() for f in ("pyproject.toml", "uv.lock"))
            ):
                raise ValueError("Bundled worker requires regular pyproject.toml and uv.lock files.")
            uv_bin = shutil.which("uv")
            if uv_bin is None:
                from uv import find_uv_bin  # noqa: PLC0415

                uv_bin = find_uv_bin()
            env = {k: v for k, v in os.environ.items() if k != "UV_EXCLUDE_NEWER"}
            proc = subprocess.run(  # noqa: S603  # uv binary resolved safely, fixed argv, shell=False.
                [uv_bin, "lock", "--check"],
                cwd=root,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
                shell=False,
            )
            if proc.returncode:
                raise RuntimeError(f"Bundled worker uv lock check failed: {redact(proc.stderr[-3000:], (str(root),))}")
            version = environment.locked_version(project=root) if environment.package is not None else None
        return {"name": name, "source": "bundled", "lock_checked": True, "locked_version": version}
    return {"name": name, "source": "custom"}


@_check("environment_integrity")
def check_environment_integrity(engine_cls: type[Engine]) -> _CheckOutcome:
    """Validate immutable Git pins and bundled worker ``uv.lock`` files; skip empty/custom environments."""
    envs = engine_cls.environments()
    if not envs:
        return "skipped", "No isolated environments are declared.", {"environments": 0}
    infos = [_env_info(e) for e in envs]
    if any(i["source"] == "custom" for i in infos):
        return "skipped", "Custom environment sources are not inspectable.", {"environments": infos}
    return "passed", "Environment pins and lockfiles passed.", {"environments": infos}


def _fields(comp: object) -> dict[str, object]:
    out: dict[str, object] = {}
    for attr in ("flat_params", "init_args"):
        if isinstance(item := getattr(comp, attr, None), Mapping):
            out.update(item)
    return out


@_check("manifest")
def check_manifest(package_dir: str | Path, policy: str, *, expected_chunk_size: int | None = None) -> _CheckOutcome:
    """Validate regular ``manifest.json``, populated inputs, strictly rank-2 ACTION shape, and chunk size."""
    pkg = Path(package_dir).expanduser()
    path = pkg / "manifest.json"
    if pkg.is_symlink() or not pkg.is_dir() or path.is_symlink() or not path.is_file():
        raise FileNotFoundError("Export needs a regular manifest.json in a regular package directory.")
    from physicalai.inference.manifest import Manifest  # noqa: PLC0415

    manifest = Manifest.load(path)
    if manifest.policy.name and manifest.policy.name != policy:
        raise ValueError("Manifest policy differs from requested policy.")
    inputs, outputs = manifest.model.input_features, manifest.model.output_features
    if not inputs:
        raise ValueError("Manifest must declare input features.")
    actions: list[tuple[str, tuple[int, ...]]] = []
    for feat in outputs:
        f = _fields(feat)
        if getattr(f.get("ftype"), "value", f.get("ftype")) != "ACTION":
            continue
        name, shape = f.get("name"), f.get("shape")
        if not isinstance(name, str) or not isinstance(shape, (list, tuple)) or len(shape) != _ACTION_RANK:
            raise ValueError("ACTION output needs a name and strictly rank-2 shape.")
        if any(not isinstance(d, int) or isinstance(d, bool) or d < 1 for d in shape):
            raise ValueError("ACTION output shape dimensions must be positive integers.")
        actions.append((name, tuple(shape)))
    if not actions:
        raise ValueError("Manifest must declare a rank-2 ACTION output.")
    shape = next((s for n, s in actions if n == "action"), actions[0][1])
    chunk = shape[0]
    for proc in manifest.model.postprocessors:
        if (
            getattr(proc, "class_path", "").endswith("ActionChunkTrimmer")
            or getattr(proc, "type", "") == "action_chunk_trimmer"
        ):
            steps = _fields(proc).get("n_action_steps")
            if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
                raise ValueError("ActionChunkTrimmer needs positive n_action_steps.")
            chunk = min(chunk, steps)
    if expected_chunk_size is not None and chunk != expected_chunk_size:
        raise ValueError(f"Manifest chunk size {chunk} differs from expected {expected_chunk_size}.")
    return (
        "passed",
        "Manifest input and action contracts passed.",
        {
            "input_feature_count": len(inputs),
            "output_feature_count": len(outputs),
            "action_shape": list(shape),
            "manifest_chunk_size": chunk,
        },
    )


def _nonneg_float(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be finite and non-negative.")
    return float(value)


@_check("export_verification")
def check_export_verification(
    package_dir: str | Path, *, required: bool = False, verified_on_load: bool = False
) -> _CheckOutcome:
    """Validate persisted verification blocks and bundle test-vector/tolerance provenance."""
    pkg = Path(package_dir).expanduser()
    manifest = _read_json(pkg / "manifest.json")
    if not isinstance(manifest, Mapping):
        raise TypeError("manifest.json must contain a JSON object.")
    files = [pkg / "manifest.json", pkg / "export.json", pkg / "package.json"]
    model = manifest.get("model")
    artifacts = model.get("artifacts") if isinstance(model, Mapping) else None
    art_vals = list(artifacts.values()) if isinstance(artifacts, Mapping) else []
    bundles: list[Path] = []
    for raw in art_vals:
        if isinstance(raw, str) and not Path(raw).is_absolute() and ".." not in Path(raw).parts:
            p = pkg / raw
            if not p.is_symlink() and p.resolve().is_relative_to(pkg.resolve()) and p.is_dir():
                files.extend(p / f for f in ("export.json", "package.json") if (p / f).exists())
                if raw.endswith((".lerobot-bundle", ".bundle")):
                    bundles.append(p)

    blocks: list[Mapping[str, object]] = []
    for f in files:
        if f.exists() and isinstance(doc := _read_json(f), Mapping):
            containers: list[Mapping[str, object]] = [doc]
            for sec in ("metadata", "export", "lerobot_bundle"):
                if isinstance(sub := doc.get(sec), Mapping):
                    containers.append(sub)
            for container in containers:
                for key in ("verification", "export_verification"):
                    if isinstance(blk := container.get(key), Mapping):
                        blocks.append(blk)
    summaries: list[dict[str, object]] = []
    passed_block = False
    for b in blocks:
        if b.get("passed") is False:
            raise ValueError("Verification provenance records passed=false.")
        err = (
            _nonneg_float(b["max_error"], "Verification max_error")
            if b.get("max_error") is not None
            else (
                _nonneg_float(b["max_norm_diff"], "Verification max_norm_diff")
                if b.get("max_norm_diff") is not None
                else None
            )
        )
        tol = _nonneg_float(b["tolerance"], "Verification tolerance") if b.get("tolerance") is not None else None
        if err is not None and tol is not None and err > tol:
            raise ValueError("Verification max_error exceeds tolerance.")
        passed_block = passed_block or b.get("passed") is True
        summaries.append({
            k: v
            for k, v in b.items()
            if k in {"passed", "max_error", "max_norm_diff", "tolerance"} and isinstance(v, (str, bool, int, float))
        })

    is_bundle = bool(bundles) or any(
        isinstance(v, str) and v.endswith((".lerobot-bundle", ".bundle")) for v in art_vals
    )
    test_present = False
    tol_val: float | None = None
    for bundle in bundles:
        data = _read_json(bundle / "export.json")
        if not isinstance(data, Mapping):
            raise TypeError("Bundle export.json must contain a JSON object.")
        test_name = data.get("test_case", "test.safetensors")
        if isinstance(test_name, str) and not Path(test_name).is_absolute() and ".." not in Path(test_name).parts:
            tp = bundle / test_name
            test_present = test_present or (tp.is_file() and not tp.is_symlink())
        raw_tol = data.get(
            "tolerance",
            manifest["lerobot_bundle"].get("tolerance")
            if isinstance(manifest.get("lerobot_bundle"), Mapping)
            else None,
        )
        if raw_tol is not None:
            tol_val = _nonneg_float(raw_tol, "Bundle tolerance")

    # verified_on_load satisfies bundle verification only when test vector & tolerance exist; non-bundles need an explicit block.
    verified = (
        ((passed_block or verified_on_load) and test_present and tol_val is not None) if is_bundle else passed_block
    )
    if required and not verified:
        raise ValueError("Required export verification is missing or unverified.")
    return (
        "passed" if verified else "skipped",
        "Export verification passed." if verified else "No verified export provenance was found.",
        {
            "verification_blocks": summaries,
            "verified": verified,
            "verified_on_load": verified_on_load,
            "bundle": is_bundle,
            "test_safetensors_present": test_present if is_bundle else None,
            "tolerance": tol_val,
        },
    )


@_check("model_io")
def check_model_io(
    model: InferenceModel,
    expected_chunk_size: int,
    sample_input: Mapping[str, object],
    *,
    deterministic_reset: bool = False,
) -> _CheckOutcome:
    """Validate ``chunk_size``, ``predict_action_chunk``, queue rollover, and ``reset()`` behavior."""
    import numpy as np  # noqa: PLC0415

    if getattr(model, "chunk_size", None) != expected_chunk_size:
        raise ValueError("Model chunk_size differs from expected_chunk_size.")
    model.reset()
    chunk = np.asarray(model.predict_action_chunk(dict(sample_input)))
    if (
        chunk.ndim != _ACTION_RANK
        or chunk.shape[0] != expected_chunk_size
        or not chunk.shape[1]
        or not np.isfinite(chunk).all()
    ):
        raise ValueError("predict_action_chunk returned an invalid shape or non-finite values.")
    model.reset()
    actions = [np.asarray(model.select_action(dict(sample_input))) for _ in range(expected_chunk_size + 1)]
    if (
        actions[0].ndim != 1
        or actions[0].shape[0] != chunk.shape[1]
        or any(a.shape != actions[0].shape or not np.isfinite(a).all() for a in actions)
    ):
        raise ValueError("select_action returned invalid values across the chunk boundary.")
    model.reset()
    after = np.asarray(model.select_action(dict(sample_input)))
    if after.shape != actions[0].shape or not np.isfinite(after).all():
        raise ValueError("select_action returned invalid values after reset.")
    if deterministic_reset and not np.allclose(actions[0], after, rtol=1e-5, atol=1e-6):
        raise ValueError("Deterministic inference changed after reset.")
    model.reset()
    return (
        "passed",
        "Model I/O and queue rollover passed.",
        {
            "chunk_size": expected_chunk_size,
            "action_dim": int(chunk.shape[1]),
            "boundary_action_calls": expected_chunk_size + 1,
        },
    )


def _proc_snapshot() -> dict[int, tuple[int, int, int, str]] | None:
    proc = Path("/proc")
    if not proc.is_dir():
        return None
    out: dict[int, tuple[int, int, int, str]] = {}
    for entry in proc.iterdir():
        if entry.name.isdigit():
            with contextlib.suppress(OSError, ValueError, IndexError):
                raw = (entry / "stat").read_text(encoding="ascii", errors="replace")
                f = raw[raw.rfind(")") + 2 :].split()
                out[int(entry.name)] = (int(f[1]), int(f[2]), int(f[3]), f[0])
    return out


def child_process_ids() -> set[int] | None:
    """Snapshot descendant PIDs and their non-root process groups under the host process.

    Returns:
        Set of PIDs, or ``None`` when ``/proc`` is unavailable.
    """
    snap = _proc_snapshot()
    if snap is None or (root := snap.get(os.getpid())) is None:
        return None if snap is None else set()
    by_parent: dict[int, list[int]] = {}
    for pid, (ppid, _pg, _s, _st) in snap.items():
        by_parent.setdefault(ppid, []).append(pid)
    desc, stack = set(), list(by_parent.get(os.getpid(), ()))
    while stack:
        pid = stack.pop()
        desc.add(pid)
        stack.extend(by_parent.get(pid, ()))
    groups = {snap[p][1] for p in desc if snap[p][1] != root[1]}
    return desc | {p for p, info in snap.items() if info[1] in groups}


def _wait_exit(pids: set[int], *, timeout_s: float) -> set[int]:
    deadline, alive = time.monotonic() + timeout_s, set(pids)
    while alive and time.monotonic() < deadline:
        snap = _proc_snapshot()
        if snap is None:
            return set()
        alive = {p for p in alive if p in snap and snap[p][3] not in {"Z", "X"}}
        if alive:
            time.sleep(0.05)
    return alive


_HOST_HELPER_MARKERS = ("torch/_inductor/compile_worker", "multiprocessing.resource_tracker")


def _is_host_helper(pid: int) -> bool:
    with contextlib.suppress(OSError):
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", errors="replace")
        return any(marker in cmd for marker in _HOST_HELPER_MARKERS)
    return False


def check_worker_teardown(baseline_pids: set[int] | None, active_pids: set[int] | None) -> CheckResult:
    """Verify ``model.close()`` left no newly spawned worker process alive after drain.

    Excludes interpreter-lifetime PyTorch Inductor compile-pool workers and Python's
    ``multiprocessing.resource_tracker``, which belong to the host Python process rather than
    an isolated inference worker.

    Returns:
        Passed, failed, or skipped ``CheckResult``.
    """
    started = time.perf_counter()
    if baseline_pids is None or active_pids is None or _proc_snapshot() is None:
        return CheckResult(
            "worker_teardown", "skipped", "Process inspection unavailable.", _ms(started), {"observable": False}
        )
    spawned = {pid for pid in (active_pids - baseline_pids - {os.getpid()}) if not _is_host_helper(pid)}
    remaining = _wait_exit(spawned, timeout_s=_PROCESS_DRAIN_SECONDS)
    if remaining:
        return CheckResult(
            "worker_teardown",
            "failed",
            f"Model close left {len(remaining)} worker process(es) alive.",
            _ms(started),
            {"observable": True, "remaining_workers": len(remaining)},
        )
    return CheckResult(
        "worker_teardown",
        "passed",
        "No newly observed inference worker remained after close.",
        _ms(started),
        {"observable": True, "remaining_workers": 0},
    )


def _encode_sample(value: object) -> object:
    import numpy as np  # noqa: PLC0415

    if isinstance(value, np.ndarray):
        return (
            {"$strings": value.tolist()}
            if value.dtype.kind in {"U", "S"}
            else {"$array": value.tolist(), "$dtype": value.dtype.str}
        )
    if isinstance(value, np.generic):
        return _encode_sample(value.item())
    if isinstance(value, Mapping):
        return {str(k): _encode_sample(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return (
            {"$strings": list(value)} if all(isinstance(x, str) for x in value) else [_encode_sample(x) for x in value]
        )
    if value is None or isinstance(value, (str, bool, int)) or (isinstance(value, float) and math.isfinite(value)):
        return value
    raise TypeError(f"Tier-3 input type {type(value).__name__} is not finite JSON data.")


def _session_pids(sid: int) -> set[int] | None:
    snap = _proc_snapshot()
    return None if snap is None else {pid for pid, (_pp, _pg, s, _st) in snap.items() if s == sid}


def _kill_session(proc: subprocess.Popen[bytes]) -> set[int]:
    if proc.poll() is None:
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL) if hasattr(os, "killpg") else proc.kill()
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            proc.communicate(timeout=2)
    session = _session_pids(proc.pid) if hasattr(os, "killpg") else None
    if not session:
        return set()
    snap = _proc_snapshot() or {}
    for pid in session:
        if pid in snap and snap[pid][3] not in {"Z", "X"}:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)
    return _wait_exit(session, timeout_s=2.0)


def check_tier3_isolation(
    package_dir: str | Path,
    policy: str,
    device: str,
    sample_input: Mapping[str, object],
    expected_chunk_size: int,
    *,
    model_kwargs: Mapping[str, object],
    timeout_s: float = 120.0,
) -> CheckResult:
    """Run ``InferenceModel`` in a clean isolated process (stdin payload) and verify zero leaked workers.

    Returns:
        Passed or failed ``CheckResult``.
    """
    started = time.perf_counter()
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        return CheckResult("tier3_isolation", "failed", "Tier-3 timeout must be finite and positive.")
    pkg, proc, stderr_tail, failure = Path(package_dir).expanduser(), None, "", None
    observable, leaked_after = _proc_snapshot() is not None, set[int]()
    try:
        pkg = pkg.resolve(strict=True)
        payload = json.dumps(
            {
                "inputs": _encode_sample(dict(sample_input)),
                "model_kwargs": dict(model_kwargs),
                "expected_chunk_size": expected_chunk_size,
            },
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
        with tempfile.TemporaryFile() as stderr:
            proc = subprocess.Popen(  # noqa: S603  # Fixed isolated probe script, shell=False.
                [sys.executable, "-I", "-c", _TIER3_SCRIPT, str(pkg), policy, device],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=stderr,
                shell=False,
                start_new_session=hasattr(os, "setsid"),
            )
            try:
                proc.communicate(input=payload, timeout=timeout_s)
            except subprocess.TimeoutExpired:
                _kill_session(proc)
                failure = f"Tier-3 fresh-process inference timed out after {timeout_s:.1f}s."
            stderr.seek(0, os.SEEK_END)
            stderr.seek(max(0, stderr.tell() - 4096))
            stderr_tail = redact(stderr.read().decode("utf-8", errors="replace"), (str(pkg),))
            if failure is None and proc.returncode:
                failure = f"Tier-3 fresh-process inference exited {proc.returncode}."
            elif failure is None:
                session = _session_pids(proc.pid) if hasattr(os, "killpg") else None
                observable = session is not None
                if session and (leaked := _wait_exit(session, timeout_s=_PROCESS_DRAIN_SECONDS)):
                    failure = (
                        f"Tier-3 probe left {len(leaked)} child process(es) after {_PROCESS_DRAIN_SECONDS:.1f}s drain."
                    )
    except Exception as error:  # noqa: BLE001  # Capture probe failure into CheckResult.
        failure = redact(str(error), (str(pkg),))
    finally:
        if proc is not None:
            leaked_after = _kill_session(proc)
    if leaked_after:
        failure = f"Tier-3 cleanup left {len(leaked_after)} process(es) alive."
    if failure is not None:
        return CheckResult(
            "tier3_isolation",
            "failed",
            f"{failure} stderr: {stderr_tail}" if stderr_tail else failure,
            _ms(started),
            {"observable": observable, "remaining_workers": len(leaked_after)},
        )
    return CheckResult(
        "tier3_isolation",
        "passed",
        "Tier-3 isolated inference passed and session drained."
        if observable
        else "Tier-3 isolated inference passed; session inspection unavailable.",
        _ms(started),
        {"observable": observable, "remaining_workers": 0, "forbidden_imports": list(_PROBE_IMPORTS)},
    )
