# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Torch-free Physical AI Runtime adapter for exported ``.lerobot-bundle`` packages.

Dispatches exported bundles to either:
- **Tier 3 (in-process)**: :class:`~physicalai_lerobot_policy_plugin.runtime.openvino.OpenVINOBundleExecutor`
  for direct OpenVINO IR bundles (``.xml`` + ``.bin``) with zero ``torch``, ``lerobot``,
  ``executorch``, or ``physicalai.isolate``.
- **Tier 2 (isolated worker)**: :class:`IsolatedBundleExecutor` for ExecuTorch bundles
  (``.pte``) via ``worker/bundle.py`` (``BundlePolicy``) launched with ``EXPORT_ENV.worker(...)``.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from physicalai.inference.adapters.base import RuntimeAdapter
from physicalai.inference.adapters.registry import adapter_registry
from physicalai.inference.utils import contained_path, extract_images

if TYPE_CHECKING:
    from physicalai import isolate

logger = logging.getLogger(__name__)
_FORMAT_VERSION = 1
_MANIFEST_FILE = "export.json"
_IMAGE_RANK = 3

_ALLOWED_RUNTIME_IMPORTS: dict[str, frozenset[str]] = {
    "openvino": frozenset({"openvino", "physicalai_lerobot_policy_plugin.enablements.openvino.runtime"}),
    "executorch": frozenset({"openvino", "executorch"}),
}


def validate_relative_bundle_path(bundle_dir: Path, name: str | None) -> Path | None:
    """Resolve a relative manifest file path inside *bundle_dir*, rejecting escapes and symlinks.

    Returns:
        The resolved file path, or ``None`` if *name* is ``None``.
    """
    if name is None:
        return None
    return contained_path(bundle_dir, name, kind="file", allow_symlinks=False)


@dataclass(frozen=True)
class ProgramFiles:
    """Compiled artifact file paths for one bundle program."""

    file: str
    data: str | None = None


@dataclass(frozen=True)
class ProgramRun:
    """One node in the bundle execution DAG."""

    name: str
    program: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]


@dataclass(frozen=True)
class TaskTokensSpec:
    """Manifest metadata for dynamic task-prompt tokenization and embedding lookup."""

    prompt_ops: tuple[tuple[str, ...], ...]
    tokenizer: str
    embeddings: str
    known_tasks: str
    max_tokens: int


@dataclass(frozen=True)
class ActionTokensSpec:
    """Manifest metadata for FAST action-token decoding (byte-level BPE + DCT-III)."""

    tokenizer: str
    clean_up_spaces: bool
    id_offset: int
    end: int
    prefix: tuple[int, ...]
    start: tuple[int, ...]
    min_token: int
    scale: float
    horizon: int
    action_dim: int


@dataclass(frozen=True)
class BundleManifest:
    """Parsed and security-validated ``export.json`` v1 manifest."""

    backend: str
    runtime: str
    runtime_imports: tuple[str, ...]
    programs: dict[str, ProgramFiles]
    runs: tuple[ProgramRun, ...]
    first_runs: tuple[tuple[ProgramRun, ...], ...] = ()
    constants: str | None = None
    task_tokens: TaskTokensSpec | None = None
    action_tokens: ActionTokensSpec | None = None
    noise_shape: tuple[int, ...] | None = None
    history: dict[str, int] = field(default_factory=dict)
    carry: dict[str, tuple[int, ...] | None] = field(default_factory=dict)
    task: str | None = None
    action_names: tuple[str, ...] | None = None
    action_scale: tuple[float, ...] = ()
    tolerance: float = 0.0
    test_case: str = "test.safetensors"

    @classmethod
    def load(cls, bundle_dir: Path) -> BundleManifest:  # ruff: ignore[too-many-locals]
        """Read and validate ``export.json`` inside *bundle_dir*.

        Returns:
            Validated :class:`BundleManifest`.

        Raises:
            FileNotFoundError: If ``export.json`` or any referenced file is missing.
            TypeError: If ``export.json`` does not contain a JSON object.
            ValueError: If version, runtime, imports, tolerances, or paths are invalid.
        """
        manifest_path = validate_relative_bundle_path(bundle_dir, _MANIFEST_FILE)
        if manifest_path is None or not manifest_path.is_file():
            msg = f"LeRobot bundle is missing {_MANIFEST_FILE}: {bundle_dir}"
            raise FileNotFoundError(msg)
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            msg = f"Expected a JSON object in {_MANIFEST_FILE}."
            raise TypeError(msg)
        version = raw.get("format_version")
        if version != _FORMAT_VERSION:
            msg = f"Unsupported LeRobot bundle format_version {version!r}; expected {_FORMAT_VERSION}."
            raise ValueError(msg)

        runtime = str(raw["runtime"])
        runtime_imports = tuple(str(item) for item in raw.get("runtime_imports", ()))
        allowed_imports = _ALLOWED_RUNTIME_IMPORTS.get(runtime)
        if allowed_imports is None:
            msg = f"Unsupported LeRobot bundle runtime {runtime!r}; expected one of {sorted(_ALLOWED_RUNTIME_IMPORTS)}."
            raise ValueError(msg)
        disallowed = sorted(set(runtime_imports) - allowed_imports)
        if disallowed:
            msg = f"LeRobot bundle requests disallowed runtime_imports for {runtime!r}: {disallowed}."
            raise ValueError(msg)

        programs = {
            str(name): ProgramFiles(file=str(spec["file"]), data=spec.get("data"))
            for name, spec in raw["programs"].items()
        }
        runs = tuple(
            ProgramRun(
                name=str(item["name"]),
                program=str(item["program"]),
                inputs=tuple(str(v) for v in item["inputs"]),
                outputs=tuple(str(v) for v in item["outputs"]),
            )
            for item in raw["runs"]
        )
        first_runs = tuple(
            tuple(
                ProgramRun(
                    name=str(item["name"]),
                    program=str(item["program"]),
                    inputs=tuple(str(v) for v in item["inputs"]),
                    outputs=tuple(str(v) for v in item["outputs"]),
                )
                for item in chunk
            )
            for chunk in raw.get("first_runs", ())
        )
        raw_task_tokens = raw.get("task_tokens")
        task_tokens = (
            None
            if raw_task_tokens is None
            else TaskTokensSpec(
                prompt_ops=tuple(tuple(str(part) for part in op) for op in raw_task_tokens["prompt_ops"]),
                tokenizer=str(raw_task_tokens["tokenizer"]),
                embeddings=str(raw_task_tokens["embeddings"]),
                known_tasks=str(raw_task_tokens["known_tasks"]),
                max_tokens=int(raw_task_tokens["max_tokens"]),
            )
        )
        raw_action_tokens = raw.get("action_tokens")
        action_tokens = (
            None
            if raw_action_tokens is None
            else ActionTokensSpec(
                tokenizer=str(raw_action_tokens["tokenizer"]),
                clean_up_spaces=bool(raw_action_tokens["clean_up_spaces"]),
                id_offset=int(raw_action_tokens["id_offset"]),
                end=int(raw_action_tokens["end"]),
                prefix=tuple(int(i) for i in raw_action_tokens["prefix"]),
                start=tuple(int(i) for i in raw_action_tokens["start"]),
                min_token=int(raw_action_tokens["min_token"]),
                scale=float(raw_action_tokens["scale"]),
                horizon=int(raw_action_tokens["horizon"]),
                action_dim=int(raw_action_tokens["action_dim"]),
            )
        )
        noise_shape = None if raw.get("noise_shape") is None else tuple(int(d) for d in raw["noise_shape"])
        history = {str(k): int(v) for k, v in (raw.get("history") or {}).items()}
        carry = {str(k): None if v is None else tuple(int(d) for d in v) for k, v in (raw.get("carry") or {}).items()}
        action_scale = tuple(float(v) for v in raw["action_scale"])
        tolerance = float(raw["tolerance"])
        if not math.isfinite(tolerance) or tolerance < 0:
            msg = f"Invalid bundle tolerance: {tolerance!r}."
            raise ValueError(msg)
        scale_f32 = np.asarray(action_scale, dtype=np.float32)
        if not action_scale or not np.isfinite(scale_f32).all() or (scale_f32 <= 0).any():
            msg = f"Invalid bundle action_scale: {action_scale!r}."
            raise ValueError(msg)

        manifest = cls(
            backend=str(raw["backend"]),
            runtime=runtime,
            runtime_imports=runtime_imports,
            programs=programs,
            runs=runs,
            first_runs=first_runs,
            constants=raw.get("constants"),
            task_tokens=task_tokens,
            action_tokens=action_tokens,
            noise_shape=noise_shape,
            history=history,
            carry=carry,
            task=raw.get("task"),
            action_names=None if raw.get("action_names") is None else tuple(str(n) for n in raw["action_names"]),
            action_scale=action_scale,
            tolerance=tolerance,
            test_case=str(raw.get("test_case", "test.safetensors")),
        )
        manifest.validate_files(bundle_dir)
        return manifest

    def validate_files(self, bundle_dir: Path) -> None:
        """Verify every file referenced by the manifest resides directly within *bundle_dir*."""
        validate_relative_bundle_path(bundle_dir, self.test_case)
        validate_relative_bundle_path(bundle_dir, self.constants)
        for files in self.programs.values():
            validate_relative_bundle_path(bundle_dir, files.file)
            validate_relative_bundle_path(bundle_dir, files.data)
        if self.task_tokens is not None:
            validate_relative_bundle_path(bundle_dir, self.task_tokens.tokenizer)
            validate_relative_bundle_path(bundle_dir, self.task_tokens.embeddings)
            validate_relative_bundle_path(bundle_dir, self.task_tokens.known_tasks)
        if self.action_tokens is not None:
            validate_relative_bundle_path(bundle_dir, self.action_tokens.tokenizer)


class _BundleExecutor(Protocol):
    frame_shapes: dict[str, tuple[int, ...]]
    frame_dtypes: dict[str, np.dtype[Any]]
    action_dim: int
    chunk_length: int
    has_history: bool

    def predict_chunk(self, frame: Mapping[str, np.ndarray], *, task: str | None = None) -> np.ndarray: ...
    def get_action(self, frame: Mapping[str, np.ndarray], *, task: str | None = None) -> np.ndarray: ...
    def reset(self) -> None: ...
    def close(self) -> None: ...


def _read_json_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _read_package_metadata(bundle_dir: Path) -> dict[str, Any]:
    bundle_meta = _read_json_mapping(bundle_dir.parent / "manifest.json").get("lerobot_bundle")
    return bundle_meta if isinstance(bundle_meta, dict) else {}


def _bundle_visual_keys(bundle_dir: Path, frame_shapes: Mapping[str, tuple[int, ...]]) -> tuple[str, ...]:
    visual = {k for k in frame_shapes if k == "observation.image" or k.startswith("observation.images.")}
    policy_in = _read_json_mapping(bundle_dir / "policy_config.json").get("input_features")
    if isinstance(policy_in, Mapping):
        visual.update(
            str(k)
            for k, spec in policy_in.items()
            if isinstance(spec, Mapping) and str(spec.get("type", "")).upper().endswith("VISUAL")
        )
    model = _read_json_mapping(bundle_dir.parent / "manifest.json").get("model")
    raw_feats = model.get("input_features") if isinstance(model, Mapping) else None
    if isinstance(raw_feats, list):
        for feat in raw_feats:
            args = feat.get("init_args") if isinstance(feat, Mapping) else None
            if isinstance(args, Mapping) and str(args.get("ftype", "")).upper() == "VISUAL":
                name = str(args.get("name", ""))
                if name == "images":
                    visual.add("observation.image")
                elif name.startswith("images."):
                    visual.add(f"observation.images.{name.removeprefix('images.')}")
                elif name:
                    visual.add(name)
    return tuple(k for k in frame_shapes if k in visual)


def _resolve_export_environment(metadata: Mapping[str, Any]) -> isolate.Environment:
    """Resolve and verify the isolated export environment recorded in bundle metadata.

    Returns:
        The verified :class:`physicalai.isolate.Environment`.
    """
    from physicalai import isolate  # ruff: ignore[import-outside-top-level]

    from physicalai_lerobot_policy_plugin.envs import EXPORT_ENV  # ruff: ignore[import-outside-top-level]

    record = metadata.get("environment")
    if isinstance(record, Mapping):
        return isolate.require_environment(record, (EXPORT_ENV,))
    return EXPORT_ENV


class IsolatedBundleExecutor:
    """Tier 2 isolated ``BundleEngine`` executor backed by ``physicalai.isolate.Worker``."""

    def __init__(
        self,
        bundle_dir: Path,
        *,
        task: str = "",
        n_action_steps: int | None = None,
        interpreter: str | Path | None = None,
        offline: bool = False,
    ) -> None:
        """Start an isolated Tier 2 worker and load *bundle_dir* inside it."""
        from physicalai_lerobot_policy_plugin.envs import (  # ruff: ignore[import-outside-top-level]
            BUNDLE_WORKER,
            EXPORT_ENV,
        )

        self._worker: isolate.Worker | None = None
        self.torch_loaded: bool | None = None

        env = EXPORT_ENV if interpreter is not None else _resolve_export_environment(_read_package_metadata(bundle_dir))
        worker = env.worker(
            BUNDLE_WORKER,
            handler="BundlePolicy",
            accelerator="cpu",
            interpreter=interpreter,
            offline=offline,
            capture_stderr=True,
            log_label="lerobot-bundle",
        )
        try:
            load_kwargs: dict[str, object] = {"bundle_dir": str(bundle_dir), "task": task}
            if n_action_steps is not None:
                load_kwargs["n_action_steps"] = n_action_steps
            ready = worker.call("load", **load_kwargs)
        except BaseException:
            worker.close(force=True)
            raise

        self._worker = worker
        self.frame_shapes = {name: tuple(int(d) for d in shape) for name, shape in ready["frame_shapes"].items()}
        self.frame_dtypes = {name: np.dtype(dtype) for name, dtype in ready["frame_dtypes"].items()}
        self.action_dim = int(ready["action_dim"])
        self.chunk_length = int(ready["chunk_length"])
        self.has_history = bool(ready["has_history"])
        self.torch_loaded = bool(ready.get("torch_loaded", False))

    def _require_worker(self) -> isolate.Worker:
        if self._worker is None:
            msg = "Isolated LeRobot bundle inference worker is closed."
            raise RuntimeError(msg)
        return self._worker

    def _prepare_frame(self, frame: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {name: np.ascontiguousarray(frame[name], dtype=self.frame_dtypes[name]) for name in self.frame_shapes}

    def predict_chunk(self, frame: Mapping[str, np.ndarray], *, task: str | None = None) -> np.ndarray:
        """Predict an action chunk inside the isolated worker.

        Returns:
            Action chunk array of shape ``(chunk_length, action_dim)``.
        """
        return np.asarray(self._require_worker().call("predict_chunk", frame=self._prepare_frame(frame), task=task))

    def get_action(self, frame: Mapping[str, np.ndarray], *, task: str | None = None) -> np.ndarray:
        """Predict a single step for a history-bearing policy inside the isolated worker.

        Returns:
            Single-step action vector of shape ``(action_dim,)``.
        """
        return np.asarray(self._require_worker().call("get_action", frame=self._prepare_frame(frame), task=task))

    def reset(self) -> None:
        """Reset episode history and carry state inside the isolated worker."""
        self._require_worker().call("reset")

    def close(self) -> None:
        """Shut down the isolated worker process."""
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.close()


@adapter_registry.register("lerobot_bundle", extensions=(".lerobot-bundle",))
class LeRobotBundleAdapter(RuntimeAdapter):
    """Load and execute exported LeRobot bundles (``.lerobot-bundle``) in Physical AI Runtime.

    - Direct OpenVINO bundles (``runtime == "openvino"``) run in-process via
      :class:`~physicalai_lerobot_policy_plugin.runtime.openvino.OpenVINOBundleExecutor`
      (Tier 3: zero PyTorch, zero ExecuTorch, zero LeRobot).
    - ExecuTorch bundles (``runtime == "executorch"``) run in an isolated ``envs/export/``
      worker via :class:`IsolatedBundleExecutor` (Tier 2: zero PyTorch in RAM).
    """

    def __init__(
        self,
        device: str = "CPU",
        *,
        cache_dir: str | Path | None = None,
        ov_config: Mapping[str, Any] | None = None,
        verify: bool = True,
        task: str = "",
        interpreter: str | Path | None = None,
        offline: bool = False,
    ) -> None:
        """Configure bundle device, OpenVINO options, parity check, and Tier 2 worker settings."""
        super().__init__(device=device)
        self._cache_dir = cache_dir
        self._ov_config = dict(ov_config) if ov_config is not None else None
        self._verify = verify
        self._task = task
        self._interpreter = interpreter
        self._offline = offline
        self._executor: _BundleExecutor | None = None
        self._bundle_runtime: str | None = None
        self._expected_visual_keys: tuple[str, ...] = ()
        self._warned_single_camera_aliases: set[tuple[str, str]] = set()

    def default_device(self) -> str:  # ruff: ignore[no-self-use]
        """Default to portable OpenVINO CPU; callers may select ``GPU``, ``NPU``, or ``AUTO``.

        Returns:
            Default OpenVINO device string ``"CPU"``.
        """
        return "CPU"

    def load(self, model_path: Path | str) -> None:
        """Load the ``.lerobot-bundle`` artifact into the matching Tier 2 or Tier 3 executor.

        Raises:
            ValueError: If the bundle declares an unsupported runtime backend.
        """
        bundle_dir = _resolve_bundle_directory(Path(model_path).expanduser())
        manifest = BundleManifest.load(bundle_dir)
        n_action_steps = _read_n_action_steps(bundle_dir)
        executor: _BundleExecutor
        if manifest.runtime == "openvino":
            from .openvino import OpenVINOBundleExecutor  # ruff: ignore[import-outside-top-level]

            executor = OpenVINOBundleExecutor(
                bundle_dir,
                manifest,
                device=_normalize_ov_device(self.device),
                cache_dir=self._cache_dir,
                ov_config=self._ov_config,
                task=self._task,
                n_action_steps=n_action_steps,
                verify=self._verify,
            )
        elif manifest.runtime == "executorch":
            executor = IsolatedBundleExecutor(
                bundle_dir,
                task=self._task,
                n_action_steps=n_action_steps,
                interpreter=self._interpreter,
                offline=self._offline,
            )
        else:
            msg = f"Unsupported LeRobot bundle runtime {manifest.runtime!r}."
            raise ValueError(msg)
        if self._executor is not None:
            self._executor.close()
        self._executor = executor
        self._bundle_runtime = manifest.runtime
        self._expected_visual_keys = _bundle_visual_keys(bundle_dir, executor.frame_shapes)
        self._warned_single_camera_aliases = set()

    def predict(self, inputs: dict[str, Any]) -> dict[str, np.ndarray]:
        """Run one forward prediction step on *inputs* and return batched ``{"action": ...}``.

        Returns:
            Dictionary with ``"action"`` shaped ``(1, steps, action_dim)``.

        Raises:
            RuntimeError: If :meth:`load` has not been called yet.
        """
        if self._executor is None:
            msg = "LeRobot bundle not loaded. Call load() first."
            raise RuntimeError(msg)

        frame, task = _to_bundle_frame(
            inputs,
            self._executor.frame_shapes,
            self._executor.frame_dtypes,
            expected_visual_keys=self._expected_visual_keys,
            warned_aliases=self._warned_single_camera_aliases,
        )
        if self._executor.has_history:
            action = self._executor.get_action(frame, task=task)
            return {"action": np.ascontiguousarray(action)[None, None, :]}
        chunk = self._executor.predict_chunk(frame, task=task)
        return {"action": np.ascontiguousarray(chunk)[None, :, :]}

    def reset(self) -> None:
        """Reset episode history, carry state, and queued actions."""
        if self._executor is not None:
            self._executor.reset()

    def close(self) -> None:
        """Close the active bundle executor and release worker/OpenVINO resources."""
        if self._executor is not None:
            self._executor.close()
            self._executor = None
        self._expected_visual_keys = ()

    @property
    def input_names(self) -> list[str]:
        """Adapter input names (empty; observations are routed dynamically from bundle metadata).

        Raises:
            RuntimeError: If :meth:`load` has not been called yet.
        """
        if self._executor is None:
            msg = "LeRobot bundle not loaded. Call load() first."
            raise RuntimeError(msg)
        return []

    @property
    def output_names(self) -> list[str]:
        """Adapter output names (``["action"]``).

        Raises:
            RuntimeError: If :meth:`load` has not been called yet.
        """
        if self._executor is None:
            msg = "LeRobot bundle not loaded. Call load() first."
            raise RuntimeError(msg)
        return ["action"]


def _trimmer_n_action_steps(bundle_dir: Path) -> object:
    manifest_path = bundle_dir.parent / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    model = manifest.get("model") if isinstance(manifest, Mapping) else None
    postprocessors = model.get("postprocessors") if isinstance(model, Mapping) else None
    if not isinstance(postprocessors, list):
        return None
    for step in postprocessors:
        if not isinstance(step, Mapping):
            continue
        class_path = step.get("class_path")
        init_args = step.get("init_args")
        if isinstance(class_path, str) and class_path.endswith("ActionChunkTrimmer") and isinstance(init_args, Mapping):
            return init_args.get("n_action_steps")
    return None


def _read_n_action_steps(bundle_dir: Path) -> int | None:
    raw = _read_package_metadata(bundle_dir).get("n_action_steps")
    if raw is None:
        raw = _trimmer_n_action_steps(bundle_dir)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        msg = f"Invalid n_action_steps in bundle manifest: {raw!r}."
        raise ValueError(msg)
    return raw


def _normalize_ov_device(device: str) -> str:
    stripped = device.strip()
    if stripped.lower() in {"cpu", "gpu", "npu", "auto"}:
        return stripped.upper()
    return stripped


def _resolve_bundle_directory(artifact_path: Path) -> Path:
    if not artifact_path.is_dir():
        msg = f"LeRobot bundle directory not found: {artifact_path}"
        raise FileNotFoundError(msg)
    artifact_parent = artifact_path.parent.resolve(strict=True)
    bundle_root = artifact_path.resolve(strict=True)
    if not bundle_root.is_relative_to(artifact_parent):
        msg = "LeRobot bundle directory escapes its Runtime export directory."
        raise ValueError(msg)
    if any(path.is_symlink() for path in bundle_root.rglob("*")):
        msg = "LeRobot bundles containing symbolic links are not supported."
        raise ValueError(msg)
    if not (bundle_root / _MANIFEST_FILE).is_file():
        msg = f"LeRobot bundle is missing {_MANIFEST_FILE}: {bundle_root}"
        raise FileNotFoundError(msg)
    return bundle_root


def _extract_task(value: object) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and value:
        first = value[0]
        return str(first) if isinstance(first, str) else None
    return None


def _collect_visual_inputs(
    inputs: Mapping[str, object],
    expected_visual_keys: Sequence[str] | None,
) -> tuple[dict[str, object], object]:
    nested = inputs.get("images")
    if isinstance(nested, Mapping) and any(not isinstance(cam, str) for cam in nested):
        msg = "LeRobot camera names must be strings."
        raise TypeError(msg)
    raw: dict[str, object] = {f"observation.images.{cam}": img for cam, img in extract_images(inputs).items()}
    if (single := inputs.get("observation.image", inputs.get("image"))) is not None:
        raw["observation.image"] = single
    for key in expected_visual_keys or ():
        if key in inputs and inputs[key] is not None:
            raw[key] = inputs[key]
    bare = nested if nested is not None and not isinstance(nested, Mapping) else None
    return raw, bare


def resolve_visual_observations(
    inputs: Mapping[str, object],
    expected_visual_keys: Sequence[str] | None,
    *,
    warned_aliases: set[tuple[str, str]] | None = None,
) -> dict[str, object]:
    """Collect visual observations via :func:`extract_images` and resolve onto *expected_visual_keys*.

    Returns:
        Mapping from canonical LeRobot visual keys to raw observation values.

    Raises:
        KeyError: If a required visual key is missing or bare ``"images"`` is ambiguous.
    """
    if expected_visual_keys is not None and not expected_visual_keys:
        return {}
    raw, bare = _collect_visual_inputs(inputs, expected_visual_keys)
    if expected_visual_keys is None:
        return {"observation.image": bare, **raw} if bare is not None and "observation.image" not in raw else raw
    if bare is not None:
        if len(expected_visual_keys) != 1:
            msg = f"Single bare 'images' observation cannot map unambiguously to {list(expected_visual_keys)!r}."
            raise KeyError(msg)
        raw.setdefault(expected_visual_keys[0], bare)
    if len(expected_visual_keys) == 1:
        sole = expected_visual_keys[0]
        if sole in raw:
            return {sole: raw[sole]}
        if len(raw) == 1:
            ((actual, value),) = raw.items()
            if warned_aliases is None or (actual, sole) not in warned_aliases:
                logger.info("Aliasing single visual observation %r to expected key %r.", actual, sole)
                if warned_aliases is not None:
                    warned_aliases.add((actual, sole))
            return {sole: value}
        msg = f"Expected visual observation {sole!r} not found in inputs (available: {sorted(raw)})."
        raise KeyError(msg)
    if missing := [k for k in expected_visual_keys if k not in raw]:
        msg = f"Expected visual observation(s) {missing!r} not found in inputs (available: {sorted(raw)})."
        raise KeyError(msg)
    return {k: raw[k] for k in expected_visual_keys}


def _to_bundle_frame(
    inputs: Mapping[str, object],
    frame_shapes: Mapping[str, tuple[int, ...]],
    frame_dtypes: Mapping[str, np.dtype[Any]],
    *,
    expected_visual_keys: Sequence[str] | None = None,
    warned_aliases: set[tuple[str, str]] | None = None,
) -> tuple[dict[str, np.ndarray], str | None]:
    """Map Runtime observations to the exact keys, shapes, and dtypes expected by the bundle.

    Returns:
        Tuple of ``(coerced_frame, optional_task_prompt)``.

    Raises:
        KeyError: If a required bundle observation key is missing or ambiguous.
    """
    visual_keys = (
        [k for k in frame_shapes if k == "observation.image" or k.startswith("observation.images.")]
        if expected_visual_keys is None
        else list(expected_visual_keys)
    )
    resolved_visual = resolve_visual_observations(inputs, visual_keys, warned_aliases=warned_aliases)
    visual_set = set(visual_keys)
    raw: dict[str, object] = {}
    task: str | None = None
    for key, value in inputs.items():
        if key in resolved_visual:
            continue
        if key == "state":
            raw["observation.state"] = value
        elif key == "task":
            task = _extract_task(value)
        elif (
            key.startswith("observation.")
            and key not in visual_set
            and key != "observation.image"
            and not key.startswith("observation.images.")
        ):
            raw[key] = value
    raw.update(resolved_visual)

    frame: dict[str, np.ndarray] = {}
    for name, expected_shape in frame_shapes.items():
        if name not in raw:
            msg = f"Expected bundle observation {name!r} not found in inputs (available: {sorted(raw)})."
            raise KeyError(msg)
        frame[name] = _coerce_observation(name, raw[name], expected_shape, frame_dtypes[name])
    return frame, task


def _coerce_observation(
    name: str,
    value: object,
    expected_shape: tuple[int, ...],
    expected_dtype: np.dtype[Any],
) -> np.ndarray:
    arr = np.asarray(value)
    # Strip a single leading batch axis if Runtime/caller passed batched (1, ...).
    if arr.ndim == len(expected_shape) + 1 and arr.shape[0] == 1:
        arr = arr[0]

    # Convert CHW -> HWC automatically when the bundle expects HWC uint8/float images.
    if (
        arr.ndim == _IMAGE_RANK
        and len(expected_shape) == _IMAGE_RANK
        and arr.shape != expected_shape
        and (arr.shape[1], arr.shape[2], arr.shape[0]) == expected_shape
    ):
        arr = np.transpose(arr, (1, 2, 0))
    elif (
        arr.ndim == _IMAGE_RANK
        and len(expected_shape) == _IMAGE_RANK
        and arr.shape != expected_shape
        and (arr.shape[2], arr.shape[0], arr.shape[1]) == expected_shape
    ):
        arr = np.transpose(arr, (2, 0, 1))

    if arr.shape != expected_shape:
        msg = f"Bundle observation {name!r} expects shape {expected_shape}, got {arr.shape}."
        raise ValueError(msg)

    if expected_dtype == np.uint8 and np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    elif expected_dtype != arr.dtype:
        arr = arr.astype(expected_dtype, copy=False)

    return np.ascontiguousarray(arr)


__all__ = [
    "ActionTokensSpec",
    "BundleManifest",
    "IsolatedBundleExecutor",
    "LeRobotBundleAdapter",
    "ProgramFiles",
    "ProgramRun",
    "TaskTokensSpec",
    "resolve_visual_observations",
]
