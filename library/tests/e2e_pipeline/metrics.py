# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Runtime sample construction, latency, benchmark metrics, and Wilson intervals."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

from .report import CaseResult, PairedComparison

if TYPE_CHECKING:
    from physicalai.inference.data.features import InferenceFeature
    from physicalai.inference.model import InferenceModel

    from .config import BenchmarkConfig, CaseConfig, LatencyConfig

_DTYPE_NAMES = {"float32": "float32", "float16": "float16", "uint8": "uint8", "int64": "int64", "bool": "bool"}
_PERCENT = 100.0


def _enum_name(value: object) -> str:
    return str(getattr(value, "value", value)).lower()


def build_sample_inputs(
    input_features: Sequence[InferenceFeature],
    *,
    task_prompt: str | None = None,
) -> dict[str, object]:
    """Build deterministic batch-one inputs from Runtime feature metadata.

    Returns:
        Sample mapping accepted by Runtime ``InferenceModel`` APIs.

    Raises:
        ValueError: If feature metadata, dtype, shape, or task prompt is unusable.
    """
    import numpy as np  # noqa: PLC0415

    if not input_features:
        msg = "Runtime manifest declares no input features for latency measurement."
        raise ValueError(msg)
    sample: dict[str, object] = {}
    images: dict[str, object] = {}
    for feature in input_features:
        name = feature.name
        dtype_name = _enum_name(feature.dtype)
        if _enum_name(feature.ftype) == "language" or dtype_name == "string":
            if not task_prompt:
                msg = "Language-conditioned inputs require a configured task_prompt."
                raise ValueError(msg)
            sample[name] = [task_prompt]
            continue
        dtype = _DTYPE_NAMES.get(dtype_name)
        if dtype is None:
            msg = f"Unsupported Runtime feature dtype {feature.dtype!r} for {name!r}."
            raise ValueError(msg)
        shape = tuple(feature.shape)
        if any(not isinstance(dim, int) or isinstance(dim, bool) or dim < 1 for dim in shape):
            msg = f"Runtime feature {name!r} has an invalid shape."
            raise ValueError(msg)
        value = np.zeros((1, *shape), dtype=dtype)
        if name.startswith("images."):
            images[name.removeprefix("images.")] = value
        else:
            sample[name] = value
    if images:
        sample["images"] = images
    return sample


def artifact_size_mb(export_dir: str | Path) -> float:
    """Measure regular export-package files without following symlinks.

    Returns:
        Artifact size in mebibytes.

    Raises:
        ValueError: If the package path is not a regular directory or contains symlinks.
    """
    export_dir = Path(export_dir).expanduser()
    if export_dir.is_symlink() or not export_dir.is_dir():
        msg = "Export artifact size requires a non-symlink directory."
        raise ValueError(msg)
    size_bytes = 0
    for current, directories, filenames in os.walk(export_dir, followlinks=False):
        root = Path(current)
        for name in directories:
            if (root / name).is_symlink():
                msg = "Export package contains a symbolic-link directory."
                raise ValueError(msg)
        for name in filenames:
            path = root / name
            if path.is_symlink() or not path.is_file():
                msg = "Export package contains a non-regular file."
                raise ValueError(msg)
            size_bytes += path.stat().st_size
    return size_bytes / (1024 * 1024)


def _finite_json(value: object) -> None:
    """Reject non-finite or non-JSON latency measurements.

    Raises:
        ValueError: If serialization encounters a non-JSON or non-finite value.
    """
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as error:
        msg = "Latency metrics are not finite JSON values."
        raise ValueError(msg) from error


def measure_latency(
    model: InferenceModel,
    export_dir: str | Path,
    config: LatencyConfig,
    sample: Mapping[str, object],
) -> dict[str, object]:
    """Run Runtime's latency benchmark once, copying each sample independently.

    Returns:
        Finite latency metrics, artifact size, and RSS measurement scope.

    Raises:
        ValueError: If latency is disabled or Runtime returns invalid metrics.
    """
    if not config.enabled:
        msg = "Latency measurement is disabled by case configuration."
        raise ValueError(msg)
    from physicalai.benchmark.performance import InferenceLatencyBenchmark  # noqa: PLC0415

    inputs = [deepcopy(dict(sample)) for _ in range(config.warmup_iters + config.max_iters)]
    benchmark = InferenceLatencyBenchmark(
        max_iters=config.max_iters,
        warmup_iters=config.warmup_iters,
        max_duration=config.max_duration_ms,
    )
    raw_metrics = benchmark.run(model, cast("list[dict[str, object]]", inputs))
    metrics: dict[str, object] = dict(raw_metrics)
    metrics["artifact_size_mb"] = artifact_size_mb(export_dir)
    metrics["rss_scope"] = "host_process_only"
    _finite_json(metrics)
    return metrics


def wilson_interval_pct(successes: int, total: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return the two-sided Wilson score interval in percentage points.

    Returns:
        Lower and upper confidence limits in the closed interval ``[0, 100]``.

    Raises:
        ValueError: If counts or the z score are invalid.
    """
    if isinstance(successes, bool) or isinstance(total, bool) or total < 0 or successes < 0 or successes > total:
        msg = f"Invalid binomial counts: successes={successes}, total={total}."
        raise ValueError(msg)
    if not math.isfinite(z) or z <= 0:
        msg = "Wilson z score must be finite and positive."
        raise ValueError(msg)
    if total == 0:
        return 0.0, 0.0
    proportion = successes / total
    z2 = z * z
    denominator = 1 + z2 / total
    center = (proportion + z2 / (2 * total)) / denominator
    half_width = z * math.sqrt((proportion * (1 - proportion) + z2 / (4 * total)) / total) / denominator
    return (
        round(max(0.0, (center - half_width) * _PERCENT), 4),
        round(min(_PERCENT, (center + half_width) * _PERCENT), 4),
    )


def _finite_number(value: object, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"Benchmark {label} must be numeric."
        raise TypeError(msg)
    if not math.isfinite(value):
        msg = f"Benchmark {label} must be finite."
        raise ValueError(msg)
    return float(value)


def _format_episode_rows(episodes: list[object], seed: int) -> tuple[list[dict[str, object]], int]:
    rows: list[dict[str, object]] = []
    successes = 0
    for index, episode in enumerate(episodes):
        if not isinstance(episode, Mapping):
            msg = "Benchmark per-episode rows must be objects."
            raise TypeError(msg)
        success = episode.get("success", False)
        if not isinstance(success, bool):
            msg = "Benchmark episode success must be boolean."
            raise TypeError(msg)
        successes += int(success)
        episode_index = episode.get("episode_idx", index)
        if isinstance(episode_index, bool) or not isinstance(episode_index, int) or episode_index < 0:
            msg = "Benchmark episode_idx must be a non-negative integer."
            raise ValueError(msg)
        episode_seed = episode.get("seed")
        if episode_seed is None:
            episode_seed = seed + episode_index
        if isinstance(episode_seed, bool) or not isinstance(episode_seed, int):
            msg = "Benchmark episode seed must be an integer."
            raise TypeError(msg)
        rows.append(
            {
                "episode_idx": episode_index,
                "seed": episode_seed,
                "success": success,
                "sum_reward": _finite_number(episode.get("sum_reward", 0.0), label="sum_reward"),
                "max_reward": _finite_number(episode.get("max_reward", 0.0), label="max_reward"),
                "episode_length": int(episode.get("episode_length", 0)),
                "fps": _finite_number(episode.get("fps", 0.0), label="fps"),
            },
        )
    return rows, successes


def _task_result(task: object, seed: int) -> tuple[dict[str, object], int, int, float, float, float]:
    count = getattr(task, "n_episodes", None)
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        msg = "Benchmark task n_episodes must be a positive integer."
        raise ValueError(msg)
    raw_episodes = getattr(task, "per_episode_data", ())
    episodes = list(raw_episodes) if raw_episodes is not None else []
    episode_rows, successes = _format_episode_rows(episodes, seed)
    if episodes and len(episodes) != count:
        msg = "Benchmark per-episode count does not match task n_episodes."
        raise ValueError(msg)
    if not episodes:
        success_rate = _finite_number(getattr(task, "success_rate", 0.0), label="success_rate")
        if not 0 <= success_rate <= _PERCENT:
            msg = "Benchmark success_rate must be between 0 and 100."
            raise ValueError(msg)
        successes = round(success_rate * count / _PERCENT)
    avg_reward = _finite_number(getattr(task, "avg_reward", 0.0), label="avg_reward")
    avg_length = _finite_number(getattr(task, "avg_episode_length", 0.0), label="avg_episode_length")
    avg_fps = _finite_number(getattr(task, "avg_fps", 0.0), label="avg_fps")
    rate = successes * _PERCENT / count
    payload: dict[str, object] = {
        "task_id": str(getattr(task, "task_id", "unknown")),
        "task_name": str(getattr(task, "task_name", "")),
        "n_episodes": count,
        "successes": successes,
        "success_rate": rate,
        "wilson_95_ci_pct": list(wilson_interval_pct(successes, count)),
        "avg_reward": avg_reward,
        "avg_episode_length": avg_length,
        "avg_fps": avg_fps,
        "per_episode": episode_rows,
    }
    return payload, count, successes, avg_reward, avg_length, avg_fps


@dataclass
class _AggregateMetrics:
    episodes: int = 0
    successes: int = 0
    reward_sum: float = 0.0
    length_sum: float = 0.0
    fps_sum: float = 0.0

    def add(self, count: int, successes: int, reward: float, length: float, fps: float) -> None:
        self.episodes += count
        self.successes += successes
        self.reward_sum += reward * count
        self.length_sum += length * count
        self.fps_sum += fps * count


def format_benchmark_results(results: object, config: BenchmarkConfig) -> tuple[dict[str, object], float]:
    """Convert BenchmarkResults to finite JSON with per-task Wilson intervals.

    Returns:
        JSON-safe benchmark result and weighted aggregate success rate in percent.

    Raises:
        ValueError: If results are missing, malformed, or non-finite.
    """
    tasks = getattr(results, "task_results", None)
    if not isinstance(tasks, list) or not tasks:
        msg = "Benchmark returned no task results."
        raise ValueError(msg)
    entries: list[dict[str, object]] = []
    aggregate = _AggregateMetrics()
    for task in tasks:
        entry, count, successes, reward, length, fps = _task_result(task, config.seed)
        entries.append(entry)
        aggregate.add(count, successes, reward, length, fps)
    rate = aggregate.successes * _PERCENT / aggregate.episodes
    payload: dict[str, object] = {
        "kind": config.kind,
        "task_suite": config.task_suite,
        "num_episodes_per_task": config.num_episodes,
        "seed": config.seed,
        "aggregate": {
            "n_tasks": len(entries),
            "n_episodes": aggregate.episodes,
            "successes": aggregate.successes,
            "success_rate": rate,
            "wilson_95_ci_pct": list(wilson_interval_pct(aggregate.successes, aggregate.episodes)),
            "avg_reward": aggregate.reward_sum / aggregate.episodes,
            "avg_episode_length": aggregate.length_sum / aggregate.episodes,
            "avg_fps": aggregate.fps_sum / aggregate.episodes,
        },
        "tasks": entries,
    }
    _finite_json(payload)
    return payload, rate


def _paired_rows(task: Mapping[str, object], base_seed: int) -> dict[tuple[int, int], Mapping[str, object]]:
    rows = task.get("per_episode", [])
    if not isinstance(rows, list):
        return {}
    result: dict[tuple[int, int], Mapping[str, object]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        index = row.get("episode_idx")
        if isinstance(index, bool) or not isinstance(index, int):
            continue
        seed = row.get("seed")
        if seed is None:
            seed = base_seed + index
        if isinstance(seed, int) and not isinstance(seed, bool):
            result.setdefault((seed, index), row)
    return result


def _paired_result(
    reference: CaseResult,
    candidate: CaseResult,
    reference_case: CaseConfig,
    candidate_case: CaseConfig,
    reference_task: Mapping[str, object],
    candidate_task: Mapping[str, object],
) -> PairedComparison | None:
    ref_cfg, cand_cfg = reference_case.benchmark, candidate_case.benchmark
    if ref_cfg is None or cand_cfg is None:
        return None
    refs = _paired_rows(reference_task, ref_cfg.seed)
    cands = _paired_rows(candidate_task, cand_cfg.seed)
    keys = sorted(refs.keys() & cands.keys())
    if not keys:
        return None
    both = ref_only = cand_only = both_failed = 0
    reward_diffs: list[float] = []
    for key in keys:
        ref_ok = refs[key].get("success") is True
        cand_ok = cands[key].get("success") is True
        both += int(ref_ok and cand_ok)
        ref_only += int(ref_ok and not cand_ok)
        cand_only += int(cand_ok and not ref_ok)
        both_failed += int(not ref_ok and not cand_ok)
        reward_diffs.append(
            _finite_number(cands[key].get("sum_reward", 0.0), label="candidate reward")
            - _finite_number(refs[key].get("sum_reward", 0.0), label="reference reward"),
        )
    count = len(keys)
    ref_rate = (both + ref_only) * _PERCENT / count
    cand_rate = (both + cand_only) * _PERCENT / count
    return PairedComparison(
        policy=reference.policy,
        source=reference_case.source,
        benchmark_kind=ref_cfg.kind,
        task_suite=ref_cfg.task_suite,
        task_id=str(reference_task.get("task_id", "unknown")),
        reference_case_id=reference.id,
        candidate_case_id=candidate.id,
        reference_backend=reference.backend,
        candidate_backend=candidate.backend,
        num_paired_episodes=count,
        matched_seeds=tuple(key[0] for key in keys),
        reference_success_rate=round(ref_rate, 4),
        candidate_success_rate=round(cand_rate, 4),
        sr_diff_pct=round(cand_rate - ref_rate, 4),
        both_succeeded=both,
        reference_only_succeeded=ref_only,
        candidate_only_succeeded=cand_only,
        both_failed=both_failed,
        mean_reward_diff=round(sum(reward_diffs) / count, 6),
        max_abs_reward_diff=round(max(abs(value) for value in reward_diffs), 6),
    )


def compute_paired_comparisons(
    configs: Sequence[CaseConfig],
    results: Sequence[CaseResult],
) -> tuple[PairedComparison, ...]:
    """Compare a native reference, or first available backend, on matched seeds.

    Returns:
        One comparison per candidate/task with at least one matched seed.
    """
    by_id = {result.id: result for result in results}
    groups: dict[tuple[str, str, str, str, str], list[tuple[CaseConfig, CaseResult]]] = {}
    for config in configs:
        result = by_id.get(config.id)
        benchmark = config.benchmark
        if result is None or result.benchmark is None or benchmark is None or result.execution_status != "passed":
            continue
        key = (config.engine, config.policy, config.source, benchmark.kind, benchmark.task_suite or "")
        groups.setdefault(key, []).append((config, result))
    comparisons: list[PairedComparison] = []
    for group in groups.values():
        reference_pair = next((pair for pair in group if pair[0].backend == "native"), group[0])
        ref_case, reference = reference_pair
        ref_tasks = reference.benchmark.get("tasks", []) if reference.benchmark is not None else []
        if not isinstance(ref_tasks, list):
            continue
        indexed = {str(task.get("task_id")): task for task in ref_tasks if isinstance(task, Mapping)}
        for candidate_case, candidate in group:
            if candidate.id == reference.id or candidate.benchmark is None:
                continue
            tasks = candidate.benchmark.get("tasks", [])
            if not isinstance(tasks, list):
                continue
            for task in tasks:
                if isinstance(task, Mapping) and str(task.get("task_id")) in indexed:
                    pair = _paired_result(
                        reference,
                        candidate,
                        ref_case,
                        candidate_case,
                        indexed[str(task.get("task_id"))],
                        task,
                    )
                    if pair is not None:
                        comparisons.append(pair)
    return tuple(comparisons)


__all__ = [
    "artifact_size_mb",
    "build_sample_inputs",
    "compute_paired_comparisons",
    "format_benchmark_results",
    "measure_latency",
    "wilson_interval_pct",
]
