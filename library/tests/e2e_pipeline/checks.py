# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Stateless engine, manifest, verification, environment, and model I/O checks."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess  # noqa: S404  # Fixed argv, no shell, and explicit timeouts.
import sys
import tempfile
import time
from collections.abc import Mapping
from importlib.resources import as_file
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ._isolation import check_tier3_isolation, check_worker_teardown
from .report import CheckResult, redact_diagnostic

if TYPE_CHECKING:
    from physicalai.engine import Engine, Environment
    from physicalai.inference.model import InferenceModel

_COMMIT = re.compile(r"[0-9a-f]{40}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_MAX_JSON = 1_000_000
_ACTION_RANK = 2
_DISCOVERY = r"""
import sys
from physicalai.engine import Engine
engine, policy, backend = sys.argv[1:]
if engine not in Engine.names(): raise ValueError("Engine is not discoverable")
cls = Engine.get(engine)
if policy not in cls.policies(): raise ValueError("Policy is not discoverable")
if backend not in cls.capabilities(policy).export_formats: raise ValueError("Export capability is not discoverable")
forbidden = ("torch", "lerobot", "lightning")
loaded = [n for n in sys.modules if any(n == x or n.startswith(x + ".") for x in forbidden)]
if loaded: raise RuntimeError("Discovery imported forbidden modules")
"""

# ruff: noqa: TRY003, EM101, EM102, TRY301  # Failed validation becomes a typed check result.


def _duration(start: float) -> float:
    elapsed = (time.perf_counter() - start) * 1000.0
    return elapsed if math.isfinite(elapsed) and elapsed >= 0 else 0.0


def _failure(name: str, started: float, error: Exception) -> CheckResult:
    detail = redact_diagnostic(str(error))
    summary = f"{name} failed: {type(error).__name__}"
    return CheckResult(
        name=name,
        status="failed",
        message=f"{summary}: {detail}" if detail else summary,
        duration_ms=_duration(started),
    )


def check_discovery(engine: str, policy: str, backend: str, *, torch_free: bool = True) -> CheckResult:
    """Check Engine registration, policy/backend capability, and optional fresh-process imports.

    Returns:
        Passed or failed discovery result.

    Raises:
        RuntimeError: If fresh-process discovery fails.
        ValueError: If the engine, policy, or backend is unavailable.
    """
    from physicalai.engine import Engine  # noqa: PLC0415

    started = time.perf_counter()
    try:
        if engine not in Engine.names():
            raise ValueError(f"Engine {engine!r} is not registered.")
        engine_class = Engine.get(engine)
        if policy not in engine_class.policies():
            raise ValueError(f"Engine {engine!r} does not provide policy {policy!r}.")
        if backend not in engine_class.capabilities(policy).export_formats:
            raise ValueError(f"Engine {engine!r} does not declare backend {backend!r}.")
        if torch_free:
            result = subprocess.run(  # noqa: S603  # Fixed probe script and validated IDs are shell-free argv.
                [sys.executable, "-I", "-c", _DISCOVERY, engine, policy, backend],
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
                shell=False,
            )  # Fixed script and validated IDs are shell-free argv.
            if result.returncode:
                raise RuntimeError(f"Isolated discovery returned {result.returncode}: {result.stderr[-1000:]}")
        return CheckResult(
            name="discovery",
            status="passed",
            message="Engine, policy, backend, and requested discovery probes passed.",
            duration_ms=_duration(started),
            metrics={
                "engine_registered": True,
                "policy_discovered": True,
                "backend_declared": True,
                "torch_free": torch_free,
            },
        )
    except Exception as error:  # noqa: BLE001  # Discovery is an independent check boundary.
        return _failure("discovery", started, error)


def _patch_pins(layer: object) -> int:
    identity = getattr(layer, "identity", None)
    if not callable(identity):
        raise TypeError("Git patch layer must expose identity().")
    data = identity()
    if not isinstance(data, Mapping):
        raise TypeError("Git patch identity must be an object.")
    tree = data.get("tree")
    if tree is not None and (not isinstance(tree, str) or _COMMIT.fullmatch(tree) is None):
        raise ValueError("Git patch tree must be a full lowercase commit ID.")
    files = data.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("Git patch layer must declare SHA-256-pinned files.")
    for item in files:
        if (
            not isinstance(item, Mapping)
            or not isinstance(item.get("sha256"), str)
            or _SHA256.fullmatch(item["sha256"]) is None
        ):
            raise ValueError("Git patch file has an invalid SHA-256 pin.")
    revision = data.get("revision")
    if revision is not None and (not isinstance(revision, str) or _COMMIT.fullmatch(revision) is None):
        raise ValueError("Published patch revision must be a full lowercase commit ID.")
    if data.get("kind") == "published" and tree is None:
        raise ValueError("Published patches require a resulting tree pin.")
    return len(files)


def _environment_info(environment: Environment) -> dict[str, object]:
    from physicalai.isolate import BundledProject, GitProject  # noqa: PLC0415

    source = environment.source
    name = environment.name or "default"
    if isinstance(source, GitProject):
        if not isinstance(source.revision, str) or _COMMIT.fullmatch(source.revision) is None:
            raise ValueError("Git worker source needs a full lowercase commit ID.")
        files = sum(_patch_pins(layer) for layer in source.layers)
        return {"name": name, "source": "git", "revision": source.revision, "patch_files": files}
    if isinstance(source, BundledProject):
        with as_file(source.path) as project:
            root = Path(project)
            required_files = (root / "pyproject.toml", root / "uv.lock")
            if root.is_symlink() or not root.is_dir() or any(p.is_symlink() or not p.is_file() for p in required_files):
                raise ValueError("Bundled worker requires regular pyproject.toml and uv.lock files.")
            executable = shutil.which("uv")
            if executable is None:
                from uv import find_uv_bin  # noqa: PLC0415

                executable = find_uv_bin()
            env = os.environ.copy()
            env.pop("UV_EXCLUDE_NEWER", None)
            with tempfile.TemporaryFile() as stderr:
                result = subprocess.run(  # noqa: S603  # uv is resolved from PATH and argv is fixed.
                    [executable, "lock", "--check"],
                    cwd=root,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=stderr,
                    check=False,
                    timeout=120,
                    shell=False,
                )  # uv is resolved from PATH and argv is fixed.
                if result.returncode:
                    stderr.seek(0, os.SEEK_END)
                    size = stderr.tell()
                    stderr.seek(max(0, size - 3000))
                    detail = redact_diagnostic(stderr.read().decode("utf-8", errors="replace"), (str(root),))
                    raise RuntimeError(f"Bundled worker uv lock check failed: {detail}")
            version = None
            if environment.package is not None:
                version = environment.locked_version(project=root)
        return {"name": name, "source": "bundled", "lock_checked": True, "locked_version": version}
    return {"name": name, "source": "custom"}


def check_environment_integrity(engine_cls: type[Engine]) -> CheckResult:
    """Check immutable Git pins and bundled worker uv locks; skip custom/no environments.

    Returns:
        Passed, failed, or skipped environment result.
    """
    start = time.perf_counter()
    try:
        environments = engine_cls.environments()
        if not environments:
            return CheckResult(
                name="environment_integrity",
                status="skipped",
                message="No isolated environments are declared.",
                metrics={"environments": 0},
            )
        infos = [_environment_info(environment) for environment in environments]
        custom = any(info["source"] == "custom" for info in infos)
        return CheckResult(
            name="environment_integrity",
            status="skipped" if custom else "passed",
            message="Custom environment sources are not inspectable."
            if custom
            else "Environment pins and lockfiles passed.",
            duration_ms=_duration(start),
            metrics={"environments": infos},
        )
    except Exception as error:  # noqa: BLE001  # Environment failures are check outcomes.
        return _failure("environment_integrity", start, error)


def _component_values(component: object) -> dict[str, object]:
    values: dict[str, object] = {}
    for attr in ("flat_params", "init_args"):
        item = getattr(component, attr, {})
        if isinstance(item, Mapping):
            values.update(item)
    return values


def check_manifest(  # noqa: PLR0912  # Manifest structure needs direct validation branches.
    package_dir: str | Path,
    policy: str,
    *,
    expected_chunk_size: int | None = None,
) -> CheckResult:
    """Validate a regular manifest, populated inputs, rank-2 action, and trimmed chunk size.

    Returns:
        Passed or failed manifest result with action shape and effective chunk size.

    Raises:
        FileNotFoundError: If the package has no regular manifest.
        ValueError: If manifest metadata or expected chunk size is invalid.
    """
    start = time.perf_counter()
    try:
        package = Path(package_dir).expanduser()
        path = package / "manifest.json"
        if package.is_symlink() or not package.is_dir() or path.is_symlink() or not path.is_file():
            raise FileNotFoundError("Export needs a regular manifest.json in a regular package directory.")
        from physicalai.inference.manifest import Manifest  # noqa: PLC0415

        manifest = Manifest.load(path)
        if manifest.policy.name and manifest.policy.name != policy:
            raise ValueError("Manifest policy differs from requested policy.")
        inputs, outputs = manifest.model.input_features, manifest.model.output_features
        if not inputs:
            raise ValueError("Manifest must declare input features.")
        actions = []
        for feature in outputs:
            fields = _component_values(feature)
            if getattr(fields.get("ftype"), "value", fields.get("ftype")) != "ACTION":
                continue
            name, shape = fields.get("name"), fields.get("shape")
            if not isinstance(name, str) or not isinstance(shape, (list, tuple)) or len(shape) < _ACTION_RANK:
                raise ValueError("ACTION output needs a name and rank-2 shape.")
            if any(not isinstance(dim, int) or isinstance(dim, bool) or dim < 1 for dim in shape):
                raise ValueError("ACTION output shape dimensions must be positive integers.")
            actions.append((name, tuple(shape)))
        if not actions:
            raise ValueError("Manifest must declare a rank-2 ACTION output.")
        shape = next((shape for name, shape in actions if name == "action"), actions[0][1])
        chunk = shape[0]
        for processor in manifest.model.postprocessors:
            class_path = getattr(processor, "class_path", "")
            if class_path.endswith("ActionChunkTrimmer") or getattr(processor, "type", "") == "action_chunk_trimmer":
                steps = _component_values(processor).get("n_action_steps")
                if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
                    raise ValueError("ActionChunkTrimmer needs positive n_action_steps.")
                chunk = min(chunk, steps)
        if expected_chunk_size is not None and chunk != expected_chunk_size:
            raise ValueError("Manifest effective chunk size differs from expected_chunk_size.")
        return CheckResult(
            name="manifest",
            status="passed",
            message="Manifest input and action contracts passed.",
            duration_ms=_duration(start),
            metrics={
                "input_feature_count": len(inputs),
                "output_feature_count": len(outputs),
                "action_shape": list(shape),
                "manifest_chunk_size": chunk,
            },
        )
    except Exception as error:  # noqa: BLE001  # Invalid manifests are reportable check failures.
        return _failure("manifest", start, error)


def _json(path: Path) -> object:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > _MAX_JSON:
        raise ValueError("Verification metadata must be a small regular file.")
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
    )


def _blocks(document: object) -> list[Mapping[str, object]]:
    if not isinstance(document, Mapping):
        return []
    containers: list[Mapping[str, object]] = [document]
    for key in ("metadata", "export", "lerobot_bundle"):
        value = document.get(key)
        if isinstance(value, Mapping):
            containers.append(value)
    return [
        block
        for container in containers
        for key in ("verification", "export_verification")
        if isinstance((block := container.get(key)), Mapping)
    ]


def check_export_verification(  # noqa: C901, PLR0912, PLR0914, PLR0915  # Validates nested export provenance.
    package_dir: str | Path,
    *,
    required: bool = False,
    verified_on_load: bool = False,
) -> CheckResult:
    """Inspect persisted verification blocks and bundle test-vector/tolerance provenance.

    Returns:
        Passed, failed, or skipped export-verification check.

    Raises:
        TypeError: If verification metadata has unsupported types.
        ValueError: If verification fails or required provenance is absent.
    """
    start = time.perf_counter()
    try:
        package = Path(package_dir).expanduser()
        manifest_path = package / "manifest.json"
        manifest = _json(manifest_path)
        if not isinstance(manifest, Mapping):
            raise TypeError("manifest.json must contain an object.")
        files = [manifest_path, package / "export.json", package / "package.json"]
        model = manifest.get("model")
        artifacts = model.get("artifacts") if isinstance(model, Mapping) else None
        values = list(artifacts.values()) if isinstance(artifacts, Mapping) else []
        bundles: list[Path] = []
        if isinstance(artifacts, Mapping):
            for raw in values:
                if not isinstance(raw, str) or Path(raw).is_absolute() or ".." in Path(raw).parts:
                    continue
                path = package / raw
                resolved = path.resolve()
                if path.is_symlink() or not resolved.is_relative_to(package.resolve()) or not resolved.is_dir():
                    continue
                files.extend(path / name for name in ("export.json", "package.json") if (path / name).exists())
                if raw.endswith((".lerobot-bundle", ".bundle")):
                    bundles.append(path)
        all_blocks = [block for file in files if file.exists() for block in _blocks(_json(file))]
        summaries: list[dict[str, object]] = []
        passed_block = False
        for block in all_blocks:
            passed = block.get("passed")
            if passed is False:
                raise ValueError("Verification provenance records passed=false.")
            error = block.get("max_error", block.get("max_norm_diff"))
            tolerance = block.get("tolerance")
            if error is not None and (
                not isinstance(error, (int, float)) or isinstance(error, bool) or not math.isfinite(error)
            ):
                raise ValueError("Verification error metric must be finite.")
            if tolerance is not None and (
                not isinstance(tolerance, (int, float))
                or isinstance(tolerance, bool)
                or not math.isfinite(tolerance)
                or tolerance < 0
            ):
                raise ValueError("Verification tolerance must be finite and non-negative.")
            if error is not None and tolerance is not None and error > tolerance:
                raise ValueError("Verification max_error exceeds tolerance.")
            passed_block = passed_block or passed is True
            summaries.append({
                key: value
                for key, value in block.items()
                if key in {"passed", "max_error", "max_norm_diff", "tolerance"}
                and isinstance(value, (str, bool, int, float))
            })
        is_bundle = bool(bundles) or any(
            isinstance(v, str) and v.endswith((".lerobot-bundle", ".bundle")) for v in values
        )
        test_present = False
        tolerance_value = None
        for bundle in bundles:
            data = _json(bundle / "export.json")
            if not isinstance(data, Mapping):
                raise TypeError("Bundle export.json must contain an object.")
            test = data.get("test_case", "test.safetensors")
            if isinstance(test, str) and not Path(test).is_absolute() and ".." not in Path(test).parts:
                test_path = bundle / test
                test_present = test_present or (test_path.is_file() and not test_path.is_symlink())
            tolerance_value = data.get(
                "tolerance",
                (manifest.get("lerobot_bundle") or {}).get("tolerance")
                if isinstance(manifest.get("lerobot_bundle"), Mapping)
                else None,
            )
            if tolerance_value is not None and (
                not isinstance(tolerance_value, (int, float))
                or isinstance(tolerance_value, bool)
                or not math.isfinite(tolerance_value)
                or tolerance_value < 0
            ):
                raise ValueError("Bundle tolerance must be finite and non-negative.")
        verified = (passed_block or verified_on_load) and (
            not is_bundle or (test_present and tolerance_value is not None)
        )
        if required and not verified:
            raise ValueError("Required export verification is missing or unverified.")
        status: Literal["passed", "skipped"] = "passed" if verified else "skipped"
        return CheckResult(
            name="export_verification",
            status=status,
            message="Export provenance passed." if verified else "No verified export provenance was found.",
            duration_ms=_duration(start),
            metrics={
                "verification_blocks": summaries,
                "verified": verified,
                "verified_on_load": verified_on_load,
                "bundle": is_bundle,
                "test_safetensors_present": test_present if is_bundle else None,
                "tolerance": tolerance_value,
            },
        )
    except Exception as error:  # noqa: BLE001  # Verification failures are check results.
        return _failure("export_verification", start, error)


def check_model_io(
    model: InferenceModel,
    expected_chunk_size: int,
    sample_input: Mapping[str, object],
    *,
    deterministic_reset: bool = False,
) -> CheckResult:
    """Validate chunk metadata, reset, chunk prediction, queue rollover, and finite outputs.

    Returns:
        Passed or failed model I/O check.

    Raises:
        ValueError: If output shapes, values, or reset behavior violate the contract.
    """
    start = time.perf_counter()
    try:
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
        shape = actions[0].shape
        if (
            len(shape) != 1
            or shape[0] != chunk.shape[1]
            or any(a.shape != shape or not np.isfinite(a).all() for a in actions)
        ):
            raise ValueError("select_action returned invalid values across the chunk boundary.")
        model.reset()
        after = np.asarray(model.select_action(dict(sample_input)))
        if after.shape != shape or not np.isfinite(after).all():
            raise ValueError("select_action returned invalid values after reset.")
        if deterministic_reset and not np.allclose(actions[0], after, rtol=1e-5, atol=1e-6):
            raise ValueError("Deterministic inference changed after reset.")
        model.reset()
        return CheckResult(
            name="model_io",
            status="passed",
            message="Model I/O and queue rollover passed.",
            duration_ms=_duration(start),
            metrics={
                "chunk_size": expected_chunk_size,
                "action_dim": int(chunk.shape[1]),
                "boundary_action_calls": expected_chunk_size + 1,
            },
        )
    except Exception as error:  # noqa: BLE001  # Model errors are isolated check results.
        return _failure("model_io", start, error)


__all__ = [
    "check_discovery",
    "check_environment_integrity",
    "check_export_verification",
    "check_manifest",
    "check_model_io",
    "check_tier3_isolation",
    "check_worker_teardown",
]
