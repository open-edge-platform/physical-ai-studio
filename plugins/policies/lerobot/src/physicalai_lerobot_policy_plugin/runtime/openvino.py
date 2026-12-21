# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tier 3 pure OpenVINO + NumPy + Safetensors executor for ``.lerobot-bundle`` artifacts.

Executes ``export.json`` v1 bundles in-process with zero ``torch``, zero ``lerobot``,
zero ``executorch``, and zero ``physicalai.isolate``.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import subprocess  # ruff: ignore[suspicious-subprocess-import]  # nosec B404
import sys
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from safetensors.numpy import load_file as load_safetensors

from .bundle import validate_relative_bundle_path

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from .bundle import ActionTokensSpec, BundleManifest, TaskTokensSpec

logger = logging.getLogger(__name__)

_ACTION_KEY = "action"
_NOISE_KEY = "noise"
_TASK_EMBEDDINGS_KEY = "task_embeddings"
_TASK_LENGTH_KEY = "task_length"
_GENERATED_TOKENS_KEY = "generated_tokens"
_DECODED_ACTIONS_KEY = "decoded_actions"

_PROMPT_OPS: dict[str, Callable[..., str]] = {
    "strip": lambda text: text.strip(),
    "lower": lambda text: text.lower(),
    "replace": lambda text, old, new: text.replace(old, new),
    "keep": lambda text, *kinds: "".join(c for c in text if any(_is_char_kind(c, kind) for kind in kinds)),
    "default": lambda text, value: text or value,
    "template": lambda text, template: template.replace("{task}", text),
}

_TOKENIZE_SCRIPT = """
import json, sys
from tokenizers import Tokenizer
tokenizer = Tokenizer.from_file(sys.argv[1])
tokenizer.no_padding()
tokenizer.no_truncation()
print(json.dumps([tokenizer.encode(text).ids for text in json.load(sys.stdin)]))
"""

_CLEAN_UP_SPACES = (
    (" .", "."),
    (" ?", "?"),
    (" !", "!"),
    (" ,", ","),
    (" ' ", "'"),
    (" n't", "n't"),
    (" 'm", "'m"),
    (" 's", "'s"),
    (" 've", "'ve"),
    (" 're", "'re"),
)


def _is_char_kind(character: str, kind: str) -> bool:
    if kind == "alnum":
        return character.isalnum()
    if kind == "space":
        return character.isspace()
    return character == kind


class _TaskEncoder:
    """Pure NumPy + optional ``tokenizers`` encoder for ``export.json`` ``task_tokens``."""

    def __init__(self, bundle_dir: Path, spec: TaskTokensSpec) -> None:
        self._tokenizer_file = validate_relative_bundle_path(bundle_dir, spec.tokenizer)
        embeddings_path = validate_relative_bundle_path(bundle_dir, spec.embeddings)
        known_path = validate_relative_bundle_path(bundle_dir, spec.known_tasks)
        if self._tokenizer_file is None or embeddings_path is None or known_path is None:
            msg = "Missing task_tokens files in bundle."
            raise FileNotFoundError(msg)
        self._table = _read_embedding_table(embeddings_path)
        self._prompt_ops = spec.prompt_ops
        self._max_tokens = spec.max_tokens
        self._ids: dict[str, list[int]] = json.loads(known_path.read_text(encoding="utf-8"))
        if not self._ids:
            msg = "Bundle known_tasks.json must contain at least one task."
            raise ValueError(msg)

    def _clean(self, task: str) -> str:
        text = task
        for name, *args in self._prompt_ops:
            op = _PROMPT_OPS.get(name)
            if op is None:
                msg = f"Unsupported prompt op in bundle manifest: {name!r}."
                raise ValueError(msg)
            text = op(text, *args)
        return text

    def ids(self, task: str) -> list[int]:
        if task not in self._ids:
            if importlib.util.find_spec("tokenizers") is None:
                msg = (
                    f"Task {task!r} was not pre-tokenized in known_tasks.json, and the optional "
                    "'tokenizers' package is not installed. Install it with "
                    "`uv add 'physicalai-lerobot-policy-plugin[vla]'` "
                    "(or `pip install 'physicalai-lerobot-policy-plugin[vla]'` / `'tokenizers>=0.20'`) "
                    "to tokenize unseen prompts at runtime, or re-export with --task."
                )
                raise ValueError(msg)
            known, known_ids = next(iter(self._ids.items()))
            # Run in isolated mode (-I) and drop PYTHONPATH so a bundle/cwd tokenizers.py cannot shadow site-packages.
            sanitized_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]  # nosec B603
                [sys.executable, "-I", "-c", _TOKENIZE_SCRIPT, str(self._tokenizer_file)],
                input=json.dumps([self._clean(known), self._clean(task)]),
                capture_output=True,
                text=True,
                check=False,
                shell=False,
                env=sanitized_env,
            )
            if result.returncode != 0:
                msg = f"Tokenizing task failed: {result.stderr.strip()}"
                raise RuntimeError(msg)
            checked, new_ids = json.loads(result.stdout)
            if checked != known_ids:
                msg = "Installed tokenizers version does not match the bundle's known_tasks.json."
                raise ValueError(msg)
            self._ids[task] = new_ids
        return self._ids[task]

    def encode(self, task: str) -> dict[str, np.ndarray]:
        token_ids = self.ids(task)
        if len(token_ids) > self._max_tokens:
            msg = f"Task {task!r} is {len(token_ids)} tokens long, exceeding max_tokens={self._max_tokens}."
            raise ValueError(msg)
        rows = np.zeros((self._max_tokens, self._table.shape[1]), dtype=np.float32)
        looked_up = np.asarray(self._table[token_ids])
        if looked_up.dtype == np.uint16:
            looked_up = (looked_up.astype(np.uint32) << 16).view(np.float32)
        rows[: len(token_ids)] = looked_up
        return {_TASK_EMBEDDINGS_KEY: rows, _TASK_LENGTH_KEY: np.array([len(token_ids)], dtype=np.int64)}


def _read_embedding_table(path: Path) -> np.ndarray:
    with path.open("rb") as file:
        header_size = int.from_bytes(file.read(8), "little")
        header = json.loads(file.read(header_size))
    header.pop("__metadata__", None)
    ((_, tensor),) = header.items()
    dtypes = {"BF16": np.uint16, "F32": np.float32}
    if tensor["dtype"] not in dtypes:
        msg = f"{path.name} holds unsupported dtype {tensor['dtype']!r}; expected BF16 or F32."
        raise ValueError(msg)
    start, _ = tensor["data_offsets"]
    return np.memmap(path, dtypes[tensor["dtype"]], "r", 8 + header_size + start, tuple(tensor["shape"]))


class _ActionDecoder:
    """Pure NumPy FAST action token decoder (byte-level BPE + orthonormal DCT-III)."""

    def __init__(self, bundle_dir: Path, spec: ActionTokensSpec) -> None:
        tokenizer_path = validate_relative_bundle_path(bundle_dir, spec.tokenizer)
        if tokenizer_path is None:
            msg = "Missing action_tokens tokenizer in bundle."
            raise FileNotFoundError(msg)
        tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8"))
        model, decoder = tokenizer.get("model") or {}, tokenizer.get("decoder") or {}
        if model.get("type") != "BPE" or decoder.get("type") != "ByteLevel" or tokenizer.get("added_tokens"):
            msg = "Bundle FAST tokenizer must be a byte-level BPE without added tokens."
            raise ValueError(msg)
        if not spec.prefix:
            msg = "Bundle action_tokens.prefix must be non-empty."
            raise ValueError(msg)
        self._spec = spec
        self._text = {token_id: token for token, token_id in model["vocab"].items()}
        printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
        others = [byte for byte in range(256) if byte not in printable]
        self._bytes = {chr(b): b for b in printable} | {chr(256 + i): b for i, b in enumerate(others)}
        n = spec.horizon
        time_idx, freq_idx = np.arange(n)[:, None], np.arange(n)[None, :]
        self._inverse_dct = np.sqrt(2 / n) * np.cos(np.pi * (2 * time_idx + 1) * freq_idx / (2 * n))
        self._inverse_dct[:, 0] = np.sqrt(1 / n)

    def decode(self, token_ids: np.ndarray) -> np.ndarray:
        spec = self._spec
        ids = [int(i) for i in np.asarray(token_ids).reshape(-1)]
        if spec.start and ids[: len(spec.start)] != list(spec.start):
            msg = "Exported policy generated tokens without required action prefix."
            raise RuntimeError(msg)
        if spec.end in ids:
            ids = ids[: ids.index(spec.end)]
        prefix = list(spec.prefix)
        index = 0
        while index <= len(ids) - len(prefix):
            if ids[index : index + len(prefix)] == prefix:
                ids = ids[:index] + ids[index + len(prefix) :]
            else:
                index += 1
        fast_ids = [spec.id_offset - i for i in ids]
        size = spec.horizon * spec.action_dim
        if any(i < 0 for i in fast_ids):
            coefficients = np.zeros((spec.horizon, spec.action_dim))
        else:
            data = bytearray()
            for token in (self._text[i] for i in fast_ids if i in self._text):
                if all(c in self._bytes for c in token):
                    data.extend(self._bytes[c] for c in token)
                else:
                    data.extend(token.encode())
            text = data.decode("utf-8", errors="replace")
            if spec.clean_up_spaces:
                for old, new in _CLEAN_UP_SPACES:
                    text = text.replace(old, new)
            values = np.array([ord(c) for c in text], dtype=np.int64)[:size] + spec.min_token
            coefficients = (
                np.pad(values, (0, size - len(values))).reshape(spec.horizon, spec.action_dim).astype(np.float64)
            )
        return (self._inverse_dct @ (coefficients / spec.scale)).astype(np.float32)


_ACTION_CHUNK_RANK = 2
_PRECISION_HINT_KEY = "INFERENCE_PRECISION_HINT"


class _BundleParityError(RuntimeError):
    """Raised when compiled OpenVINO bundle output exceeds ``manifest.tolerance``."""


def _has_explicit_precision_hint(ov_config: Mapping[str, Any] | None) -> bool:
    if not ov_config:
        return False
    return any(str(key).upper() == _PRECISION_HINT_KEY for key in ov_config)


def _should_retry_f32(device: str, ov_config: Mapping[str, Any] | None) -> bool:
    normalized = device.strip().upper()
    if normalized in {"CPU", "NPU"} or normalized.startswith("NPU."):
        return False
    return not _has_explicit_precision_hint(ov_config)


class _CompiledOVProgram:
    """One compiled OpenVINO IR part for Tier 3 bundle execution."""

    def __init__(
        self,
        core: Any,  # ruff: ignore[any-type]
        path: Path,
        device: str,
        ov_config: Mapping[str, Any] | None = None,
    ) -> None:
        self._compiled = (
            core.compile_model(str(path), device, dict(ov_config))
            if ov_config
            else core.compile_model(str(path), device)
        )
        self._input_dtypes = [port.get_element_type().to_dtype() for port in self._compiled.inputs]
        self._outputs = list(self._compiled.outputs)

    def __call__(self, *inputs: np.ndarray) -> tuple[np.ndarray, ...]:
        prepared = []
        for index, value in enumerate(inputs):
            array = np.asarray(value)
            expected = self._input_dtypes[index]
            if array.dtype != expected:
                array = array.astype(expected, copy=False)
            prepared.append(np.require(array, requirements="C"))
        results = self._compiled(prepared)
        return tuple(np.array(results[out], copy=True) for out in self._outputs)


def _validated_action_scale(action_scale: tuple[float, ...]) -> np.ndarray:
    with np.errstate(over="ignore"):
        scale = np.asarray(action_scale, dtype=np.float32)
    if scale.size == 0 or not np.isfinite(scale).all() or (scale <= 0).any():
        msg = f"Bundle action_scale is not finite and strictly positive in float32: {action_scale!r}."
        raise ValueError(msg)
    return scale


def _validated_n_action_steps(n_action_steps: int | None) -> int | None:
    if n_action_steps is not None and (
        isinstance(n_action_steps, bool) or not isinstance(n_action_steps, int) or n_action_steps < 1
    ):
        msg = f"n_action_steps must be a positive integer, got {n_action_steps!r}."
        raise ValueError(msg)
    return n_action_steps


class OpenVINOBundleExecutor:
    """Tier 3 pure ``openvino`` + ``numpy`` + ``safetensors`` executor for ``export.json`` v1."""

    def __init__(
        self,
        bundle_dir: Path,
        manifest: BundleManifest,
        *,
        device: str = "CPU",
        cache_dir: str | Path | None = None,
        ov_config: Mapping[str, Any] | None = None,
        task: str = "",
        n_action_steps: int | None = None,
        verify: bool = True,
    ) -> None:
        """Compile OpenVINO IR parts, load constants/tokenizers, and optionally run the parity gate.

        Raises:
            ValueError: If the bundle scale, n_action_steps, or test case has invalid values or shapes.
        """
        import openvino as ov  # ruff: ignore[import-outside-top-level]

        self._bundle_dir = bundle_dir
        self._manifest = manifest
        self._n_action_steps = _validated_n_action_steps(n_action_steps)
        self._fixed_task = manifest.task
        self._task_encoder = None if manifest.task_tokens is None else _TaskEncoder(bundle_dir, manifest.task_tokens)
        self._action_decoder = (
            None if manifest.action_tokens is None else _ActionDecoder(bundle_dir, manifest.action_tokens)
        )
        self._task = task or self._fixed_task or ""
        self._task_values = self._encode_task(self._task)
        self._constants: dict[str, np.ndarray] = (
            {} if manifest.constants is None else dict(load_safetensors(str(bundle_dir / manifest.constants)))
        )
        self._scale = _validated_action_scale(manifest.action_scale)
        self.action_dim = len(self._scale)
        self._chunks_spec = (*manifest.first_runs, manifest.runs)
        self._host_noise_shape = (
            None
            if any(_NOISE_KEY in run.outputs for runs in self._chunks_spec for run in runs)
            else manifest.noise_shape
        )

        test_case = dict(load_safetensors(str(bundle_dir / manifest.test_case)))
        expected = test_case.pop(_ACTION_KEY, None)
        noise = test_case.pop(_NOISE_KEY, None)
        if expected is None or expected.ndim != _ACTION_CHUNK_RANK or expected.shape[1] != self.action_dim:
            msg = f"Bundle test case has invalid expected actions in {bundle_dir / manifest.test_case}."
            raise ValueError(msg)

        frames: list[dict[str, np.ndarray]] = [test_case]
        if manifest.history or manifest.carry or manifest.first_runs:
            ticks = {value.shape[0] if value.ndim else 0 for value in test_case.values()}
            if len(ticks) != 1 or 0 in ticks:
                msg = "Bundle test case frames do not share a valid leading tick axis."
                raise ValueError(msg)
            frames = [{name: value[tick] for name, value in test_case.items()} for tick in range(ticks.pop())]

        self.frame_shapes = {name: tuple(value.shape) for name, value in frames[-1].items()}
        self.frame_dtypes = {name: value.dtype for name, value in frames[-1].items()}
        self.has_history = bool(manifest.history)
        self._history: dict[str, deque[np.ndarray]] = {
            name: deque(maxlen=size) for name, size in manifest.history.items()
        }
        self._carry: dict[str, np.ndarray] = self._reset_carry()
        self._actions: deque[np.ndarray] = deque()
        self._chunks = 0

        core = ov.Core()
        if cache_dir is not None:
            resolved_cache = Path(cache_dir).expanduser().resolve()
            resolved_cache.mkdir(parents=True, exist_ok=True)
            core.set_property({"CACHE_DIR": str(resolved_cache)})

        self._programs = self._compile_programs(core, bundle_dir, manifest, device, ov_config)
        self.chunk_length = (
            self._verify_or_retry_f32(core, bundle_dir, manifest, device, ov_config, frames, noise, expected)
            if verify
            else int(expected.shape[0])
        )

    def _verify_or_retry_f32(
        self,
        core: Any,  # ruff: ignore[any-type]
        bundle_dir: Path,
        manifest: BundleManifest,
        device: str,
        ov_config: Mapping[str, Any] | None,
        frames: list[dict[str, np.ndarray]],
        noise: np.ndarray | None,
        expected: np.ndarray,
    ) -> int:
        try:
            return self._verify_test_case(frames, noise, expected)
        except _BundleParityError as exc:
            if not _should_retry_f32(device, ov_config):
                raise
            logger.warning(
                "OpenVINO %s default precision failed parity check (%s); retrying with %s=f32.",
                device,
                exc,
                _PRECISION_HINT_KEY,
            )
            f32_config = {**(ov_config or {}), _PRECISION_HINT_KEY: "f32"}
            self._programs = self._compile_programs(core, bundle_dir, manifest, device, f32_config)
            return self._verify_test_case(frames, noise, expected)

    @staticmethod
    def _compile_programs(
        core: Any,  # ruff: ignore[any-type]
        bundle_dir: Path,
        manifest: BundleManifest,
        device: str,
        ov_config: Mapping[str, Any] | None,
    ) -> dict[str, _CompiledOVProgram]:
        return {
            name: _CompiledOVProgram(core, bundle_dir / files.file, device, ov_config=ov_config)
            for name, files in manifest.programs.items()
        }

    def _encode_task(self, task: str) -> dict[str, np.ndarray]:
        if self._task_encoder is not None:
            return self._task_encoder.encode(task)
        if self._fixed_task is not None and task != self._fixed_task:
            msg = f"This exported policy runs only task {self._fixed_task!r}, not {task!r}."
            raise ValueError(msg)
        return {}

    def _reset_carry(self) -> dict[str, np.ndarray]:
        return {
            name: np.zeros(shape, dtype=np.float32) for name, shape in self._manifest.carry.items() if shape is not None
        }

    def _observe(self, frame: Mapping[str, np.ndarray]) -> None:
        for name, queue in self._history.items():
            value = np.array(frame[name], copy=True)
            if queue:
                queue.append(value)
            else:
                queue.extend([value] * (queue.maxlen or 1))

    def _run_chunk(
        self,
        frame: Mapping[str, np.ndarray],
        task_values: Mapping[str, np.ndarray],
        noise: np.ndarray | None = None,
    ) -> np.ndarray:
        values: dict[str, np.ndarray] = {
            name: np.stack(self._history[name]) if name in self._history else frame[name] for name in self.frame_shapes
        }
        values.update(self._constants)
        values.update(task_values)
        values.update(self._carry)
        if noise is None and self._host_noise_shape is not None:
            noise = np.random.default_rng().standard_normal(self._host_noise_shape).astype(np.float32)
        if noise is not None:
            values[_NOISE_KEY] = noise

        chunk_index = min(self._chunks, len(self._chunks_spec) - 1)
        runs = self._chunks_spec[chunk_index]
        for run in runs:
            if _NOISE_KEY in values and _NOISE_KEY in run.outputs:
                continue
            if (
                self._action_decoder is not None
                and _DECODED_ACTIONS_KEY in run.inputs
                and _DECODED_ACTIONS_KEY not in values
            ):
                values[_DECODED_ACTIONS_KEY] = self._action_decoder.decode(values[_GENERATED_TOKENS_KEY])
            program = self._programs[run.program]
            outputs = program(*(values[name] for name in run.inputs))
            values.update(zip(run.outputs, outputs, strict=True))

        self._carry = {name: values[name] for name in self._manifest.carry if name in values}
        self._chunks += 1
        actions = np.asarray(values[_ACTION_KEY])
        if actions.ndim != _ACTION_CHUNK_RANK or actions.shape[0] == 0 or actions.shape[1] != self.action_dim:
            msg = f"Exported OpenVINO bundle returned invalid action shape {actions.shape}."
            raise RuntimeError(msg)
        if not np.isfinite(actions).all():
            msg = "Exported OpenVINO bundle returned non-finite actions."
            raise RuntimeError(msg)
        return actions

    def _verify_test_case(
        self,
        frames: list[dict[str, np.ndarray]],
        noise: np.ndarray | None,
        expected: np.ndarray,
    ) -> int:
        task_values = self._encode_task(self._fixed_task or "")
        has_first_runs = len(self._chunks_spec) > 1
        if has_first_runs:
            played: list[np.ndarray] = []
            chunks = 0
            last_chunk = np.empty((0, self.action_dim), dtype=np.float32)
            for frame in frames:
                self._observe(frame)
                if not self._actions:
                    if noise is not None and chunks == len(noise):
                        msg = (
                            f"OpenVINO bundle test case holds noise for {len(noise)} chunks, "
                            "but its ticks require more."
                        )
                        raise RuntimeError(msg)
                    chunk_noise = None if noise is None else noise[chunks]
                    last_chunk = self._run_chunk(frame, task_values, chunk_noise)
                    self._actions.extend(last_chunk)
                    chunks += 1
                played.append(self._actions.popleft())
            if noise is not None and chunks != len(noise):
                msg = f"OpenVINO bundle test case holds noise for {len(noise)} chunks, but its ticks played {chunks}."
                raise RuntimeError(msg)
            if chunks < len(self._chunks_spec):
                msg = (
                    f"OpenVINO bundle test case played {chunks} chunk(s) out of {len(self._chunks_spec)} "
                    "required startup + steady-state graph(s)."
                )
                raise RuntimeError(msg)
            actual = np.stack(played)
            chunk_length = len(last_chunk)
        elif self._manifest.carry:
            actual = np.empty((0, self.action_dim), dtype=np.float32)
            for index, frame in enumerate(frames):
                self._observe(frame)
                actual = self._run_chunk(frame, task_values, None if noise is None else noise[index])
            chunk_length = len(actual)
        else:
            for frame in frames:
                self._observe(frame)
            actual = self._run_chunk(frames[-1], task_values, noise)
            chunk_length = len(actual)

        self.reset()
        if actual.shape != expected.shape:
            msg = f"OpenVINO bundle returned actions shaped {actual.shape}, expected {expected.shape}."
            raise RuntimeError(msg)
        error = float((np.abs(actual - expected) / self._scale).max())
        logger.info(
            "OpenVINO bundle test case: max normalized diff %.2e (tolerance %g)",
            error,
            self._manifest.tolerance,
        )
        if not np.isfinite(error) or error > self._manifest.tolerance:
            msg = f"OpenVINO bundle failed parity check ({error:.2e} > {self._manifest.tolerance})."
            raise _BundleParityError(msg)
        return chunk_length

    def _set_task_if_needed(self, task: str | None) -> None:
        if task is not None and task and task != self._task:
            self._task_values = self._encode_task(task)
            self._task = task

    def predict_chunk(self, frame: Mapping[str, np.ndarray], *, task: str | None = None) -> np.ndarray:
        """Predict an action chunk for *frame* using compiled OpenVINO IR parts.

        Returns:
            Action chunk array of shape ``(chunk_length, action_dim)``.
        """
        self._set_task_if_needed(task)
        self._observe(frame)
        return self._run_chunk(frame, self._task_values)

    def get_action(self, frame: Mapping[str, np.ndarray], *, task: str | None = None) -> np.ndarray:
        """Predict one action step from the internal action queue for history-bearing bundles.

        Returns:
            Single-step action vector of shape ``(action_dim,)``.
        """
        self._set_task_if_needed(task)
        self._observe(frame)
        if not self._actions:
            chunk = self._run_chunk(frame, self._task_values)
            if self._n_action_steps is not None:
                chunk = chunk[: self._n_action_steps]
            self._actions.extend(chunk)
        return self._actions.popleft()

    def reset(self) -> None:
        """Clear action queues, observation histories, carry buffers, and chunk counters."""
        self._actions.clear()
        for queue in self._history.values():
            queue.clear()
        self._carry = self._reset_carry()
        self._chunks = 0

    def close(self) -> None:
        """Reset state and release executor buffers."""
        self.reset()


__all__ = ["OpenVINOBundleExecutor"]
