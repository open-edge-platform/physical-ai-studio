# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Sample inputs, latency, Wilson CIs, paired comparisons, and finite JSON reporting."""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from .config import require_finite_json

if TYPE_CHECKING:
    from physicalai.benchmark.gyms.results import BenchmarkResults
    from physicalai.inference.data.features import InferenceFeature
    from physicalai.inference.model import InferenceModel

    from .config import BenchmarkConfig, CaseConfig, LatencyConfig

REPORT_SCHEMA_VERSION = 1
CheckStatus = Literal["passed", "failed", "skipped"]
ExecutionStatus = Literal["passed", "failed"]
QualityGateStatus = Literal["passed", "failed", "not_configured"]

_DTYPE_NAMES = {"float32": "float32", "float16": "float16", "uint8": "uint8", "int64": "int64", "bool": "bool"}
_SECRET_RE = re.compile(
    r"(?i)(\b(?:HF_TOKEN|HUGGINGFACE_HUB_TOKEN|HUGGINGFACEHUB_API_TOKEN|OPENAI_API_KEY|GITHUB_TOKEN|"
    r"GITHUB_PAT|API_KEY|ACCESS_TOKEN|PASSWORD|SECRET|TOKEN|AWS_SECRET_ACCESS_KEY)\b\s*[:=]\s*['\"]?)([^'\"\s,;}]+)",
)
_TOKEN_RE = re.compile(r"\b(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")
_QUOTED_PATH_RE = re.compile(r"(['\"])(?:[A-Za-z]:[\\/]|/)[^'\"]+\1")
_ABS_PATH_RE = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z]:[\\/]|/)[^\s,;<>\"']+")


def redact(value: str | None, private_paths: Sequence[str] = ()) -> str:
    """Strip credentials and absolute paths from diagnostics, bounded to 800 chars.

    Returns:
        Sanitized diagnostic text.
    """
    if not value:
        return ""
    for p in sorted((x for x in private_paths if x), key=len, reverse=True):
        value = value.replace(p, "<path>")
    value = _SECRET_RE.sub(r"\1<redacted>", value)
    value = _TOKEN_RE.sub("<redacted-token>", value)
    value = _QUOTED_PATH_RE.sub("<path>", value)
    return _ABS_PATH_RE.sub("<path>", value)[-800:]


@dataclass(frozen=True)
class CheckResult:
    """Result of one contract, latency, benchmark, or quality-gate check."""

    name: str
    status: CheckStatus
    message: str = ""
    duration_ms: float = 0.0
    metrics: dict[str, object] = field(default_factory=dict)
    scope: Literal["execution", "quality"] = "execution"

    def __post_init__(self) -> None:
        object.__setattr__(self, "message", redact(self.message))
        if not math.isfinite(self.duration_ms) or self.duration_ms < 0:
            raise ValueError("CheckResult.duration_ms must be finite and non-negative.")
        require_finite_json(self.metrics)


@dataclass(frozen=True)
class CaseResult:
    """Execution, quality-gate, and metric results for one E2E case."""

    id: str
    engine: str
    policy: str
    backend: str
    device: str
    status: ExecutionStatus
    execution_status: ExecutionStatus
    requested_device: str | None = None
    revision: str = "unknown"
    quality_gate_status: QualityGateStatus = "not_configured"
    failure_reason: str | None = None
    caveats: tuple[str, ...] = ()
    duration_s: float = 0.0
    checks: tuple[CheckResult, ...] = ()
    latency: dict[str, object] | None = None
    benchmark: dict[str, object] | None = None
    metrics: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.failure_reason is not None:
            object.__setattr__(self, "failure_reason", redact(self.failure_reason))
        expected: ExecutionStatus = (
            "failed" if self.execution_status == "failed" or self.quality_gate_status == "failed" else "passed"
        )
        if self.status != expected:
            raise ValueError("Case status does not match execution and quality-gate statuses.")
        require_finite_json((self.latency, self.benchmark, self.metrics))


@dataclass(frozen=True)
class PairedComparison:
    """Matched-seed success and reward comparison between two backends."""

    policy: str
    source: str
    benchmark_kind: str
    task_suite: str | None
    task_id: str
    reference_case_id: str
    candidate_case_id: str
    reference_backend: str
    candidate_backend: str
    num_paired_episodes: int
    matched_seeds: tuple[int, ...]
    reference_success_rate: float
    candidate_success_rate: float
    sr_diff_pct: float
    both_succeeded: int
    reference_only_succeeded: int
    candidate_only_succeeded: int
    both_failed: int
    mean_reward_diff: float
    max_abs_reward_diff: float


@dataclass(frozen=True)
class SuiteReport:
    """Versioned JSON v1 report for an E2E pytest session."""

    suite_name: str
    description: str = ""
    duration_s: float = 0.0
    cases: tuple[CaseResult, ...] = ()
    paired_comparisons: tuple[PairedComparison, ...] = ()
    summary: dict[str, object] = field(default_factory=dict)
    schema_version: int = REPORT_SCHEMA_VERSION
    generated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    @property
    def execution_status(self) -> ExecutionStatus:
        """Overall pipeline/contract status across all cases."""
        return "failed" if any(c.execution_status == "failed" for c in self.cases) else "passed"

    @property
    def quality_gate_status(self) -> QualityGateStatus:
        """Aggregate configured success-rate floor status."""
        if any(c.quality_gate_status == "failed" for c in self.cases):
            return "failed"
        return "passed" if any(c.quality_gate_status == "passed" for c in self.cases) else "not_configured"

    @property
    def status(self) -> ExecutionStatus:
        """Overall pass/fail status combining execution and quality gates."""
        return "failed" if self.execution_status == "failed" or self.quality_gate_status == "failed" else "passed"

    def to_dict(self) -> dict[str, object]:
        """Return a finite JSON-ready dictionary including aggregate statuses."""
        data = asdict(self)
        data.update(
            status=self.status, execution_status=self.execution_status, quality_gate_status=self.quality_gate_status
        )
        require_finite_json(data)
        return data

    def write(self, path: str | Path) -> Path:
        """Write finite JSON v1 safely to a non-symlink path.

        Returns:
            Resolved output path.

        Raises:
            ValueError: If ``path`` is a symbolic link.
        """
        dest = Path(path).expanduser()
        if dest.is_symlink():
            raise ValueError("Report output path must not be a symbolic link.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        return dest.resolve(strict=True)


def build_sample_inputs(
    input_features: Sequence[InferenceFeature], *, task_prompt: str | None = None
) -> dict[str, object]:
    """Build deterministic batch-1 inputs from Runtime manifest ``input_features``.

    Returns:
        Mapping accepted by ``InferenceModel.predict_action_chunk`` and ``select_action``.

    Raises:
        ValueError: If features are empty, invalid, or lack a required ``task_prompt``.
    """
    import numpy as np  # noqa: PLC0415

    if not input_features:
        raise ValueError("Runtime manifest declares no input_features.")
    sample: dict[str, object] = {}
    images: dict[str, object] = {}
    for feat in input_features:
        ftype = str(getattr(feat.ftype, "value", feat.ftype)).lower()
        dtype_name = str(getattr(feat.dtype, "value", feat.dtype)).lower()
        if ftype == "language" or dtype_name == "string":
            if not task_prompt:
                raise ValueError("Language-conditioned inputs require a configured task_prompt.")
            sample[feat.name] = [task_prompt]
            continue
        dtype = _DTYPE_NAMES.get(dtype_name)
        if dtype is None:
            raise ValueError(f"Unsupported Runtime feature dtype {feat.dtype!r} for {feat.name!r}.")
        shape = tuple(feat.shape)
        if any(not isinstance(d, int) or isinstance(d, bool) or d < 1 for d in shape):
            raise ValueError(f"Runtime feature {feat.name!r} has an invalid shape {shape!r}.")
        arr = np.zeros((1, *shape), dtype=dtype)
        if feat.name.startswith("images."):
            images[feat.name.removeprefix("images.")] = arr
        else:
            sample[feat.name] = arr
    if images:
        sample["images"] = images
    return sample


def artifact_size_mb(export_dir: str | Path) -> float:
    """Measure regular export-package size in MiB without following symlinks.

    Returns:
        Total artifact size in MiB.

    Raises:
        ValueError: If ``export_dir`` contains symlinks or non-regular files.
    """
    root = Path(export_dir).expanduser()
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Export artifact directory must be a non-symlink directory.")
    total = 0
    for current, dirs, files in os.walk(root, followlinks=False):
        here = Path(current)
        if any((here / d).is_symlink() for d in dirs):
            raise ValueError("Export package contains a symbolic-link directory.")
        for name in files:
            p = here / name
            if p.is_symlink() or not p.is_file():
                raise ValueError("Export package contains a non-regular file.")
            total += p.stat().st_size
    return total / (1024 * 1024)


def measure_latency(
    model: InferenceModel, export_dir: str | Path, config: LatencyConfig, sample: Mapping[str, object]
) -> dict[str, object]:
    """Run Runtime's ``InferenceLatencyBenchmark`` once on independent sample copies.

    Returns:
        Finite latency metrics plus ``artifact_size_mb`` and ``rss_scope``.

    Raises:
        ValueError: If latency is disabled or produces non-finite metrics.
    """
    if not config.enabled:
        raise ValueError("Latency measurement is disabled.")
    from physicalai.benchmark.performance import InferenceLatencyBenchmark  # noqa: PLC0415

    inputs = [deepcopy(dict(sample)) for _ in range(config.warmup_iters + config.max_iters)]
    bench = InferenceLatencyBenchmark(
        max_iters=config.max_iters, warmup_iters=config.warmup_iters, max_duration=config.max_duration_ms
    )
    metrics: dict[str, object] = dict(bench.run(model, cast("list[dict[str, object]]", inputs)))
    metrics["artifact_size_mb"] = artifact_size_mb(export_dir)
    metrics["rss_scope"] = "host_process_only"
    require_finite_json(metrics)
    return metrics


def wilson_interval_pct(successes: int, total: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return the two-sided Wilson score confidence interval in ``[0, 100]``.

    Returns:
        ``(lower_pct, upper_pct)``.

    Raises:
        ValueError: If counts or ``z`` are invalid.
    """
    if isinstance(successes, bool) or isinstance(total, bool) or total < 0 or successes < 0 or successes > total:
        raise ValueError(f"Invalid binomial counts: successes={successes}, total={total}.")
    if not math.isfinite(z) or z <= 0:
        raise ValueError("Wilson z score must be finite and positive.")
    if total == 0:
        return 0.0, 0.0
    p, z2 = successes / total, z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total) / denom
    return round(max(0.0, (center - half) * 100.0), 4), round(min(100.0, (center + half) * 100.0), 4)


def _finite(v: object, label: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"Benchmark {label} must be finite.")
    return float(v)


def _nonneg_int(v: object, label: str) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise ValueError(f"Benchmark {label} must be a non-negative integer.")
    return v


def format_benchmark_results(results: BenchmarkResults, config: BenchmarkConfig) -> tuple[dict[str, object], float]:
    """Format Studio ``BenchmarkResults`` to finite JSON with Wilson CIs.

    Returns:
        ``(payload, aggregate_success_rate_pct)``.

    Raises:
        ValueError: If results are empty or contain invalid / non-finite numbers.
    """
    if not results.task_results:
        raise ValueError("Benchmark returned no task results.")
    entries: list[dict[str, object]] = []
    tot_eps = tot_ok = 0
    reward_sum = length_sum = fps_sum = 0.0
    for task in results.task_results:
        count = _nonneg_int(task.n_episodes, "n_episodes")
        if count < 1:
            raise ValueError("Benchmark task n_episodes must be positive.")
        rows: list[dict[str, object]] = []
        ok = 0
        for idx, ep in enumerate(task.per_episode_data):
            success = ep.get("success", False)
            if not isinstance(success, bool):
                raise TypeError("Episode success must be boolean.")
            ok += int(success)
            ep_idx = _nonneg_int(ep.get("episode_idx", idx), "episode_idx")
            ep_seed = ep.get("seed", config.seed + ep_idx)
            if isinstance(ep_seed, bool) or not isinstance(ep_seed, int):
                raise TypeError("Episode seed must be an integer.")
            rows.append({
                "episode_idx": ep_idx,
                "seed": ep_seed,
                "success": success,
                "sum_reward": _finite(ep.get("sum_reward", 0.0), "sum_reward"),
                "max_reward": _finite(ep.get("max_reward", 0.0), "max_reward"),
                "episode_length": _nonneg_int(ep.get("episode_length", 0), "episode_length"),
                "fps": _finite(ep.get("fps", 0.0), "fps"),
            })
        if rows and len(rows) != count:
            raise ValueError("Per-episode count does not match task n_episodes.")
        if not rows:
            ok = round(_finite(task.success_rate, "success_rate") * count / 100.0)
        avg_r, avg_l, avg_f = (
            _finite(task.avg_reward, "avg_reward"),
            _finite(task.avg_episode_length, "avg_episode_length"),
            _finite(task.avg_fps, "avg_fps"),
        )
        entries.append({
            "task_id": str(task.task_id),
            "task_name": str(task.task_name),
            "n_episodes": count,
            "successes": ok,
            "success_rate": ok * 100.0 / count,
            "wilson_95_ci_pct": list(wilson_interval_pct(ok, count)),
            "avg_reward": avg_r,
            "avg_episode_length": avg_l,
            "avg_fps": avg_f,
            "per_episode": rows,
        })
        tot_eps, tot_ok = tot_eps + count, tot_ok + ok
        reward_sum, length_sum, fps_sum = (
            reward_sum + avg_r * count,
            length_sum + avg_l * count,
            fps_sum + avg_f * count,
        )

    agg_rate = tot_ok * 100.0 / tot_eps
    payload: dict[str, object] = {
        "kind": config.kind,
        "task_suite": config.task_suite,
        "num_episodes_per_task": config.num_episodes,
        "seed": config.seed,
        "aggregate": {
            "n_tasks": len(entries),
            "n_episodes": tot_eps,
            "successes": tot_ok,
            "success_rate": agg_rate,
            "wilson_95_ci_pct": list(wilson_interval_pct(tot_ok, tot_eps)),
            "avg_reward": reward_sum / tot_eps,
            "avg_episode_length": length_sum / tot_eps,
            "avg_fps": fps_sum / tot_eps,
        },
        "tasks": entries,
    }
    require_finite_json(payload)
    return payload, agg_rate


def _episode_map(task: Mapping[str, object], base_seed: int) -> dict[tuple[int, int], Mapping[str, object]]:
    out: dict[tuple[int, int], Mapping[str, object]] = {}
    for row in cast("list[object]", task.get("per_episode", [])):
        if isinstance(row, Mapping):
            idx = row.get("episode_idx")
            seed = row.get("seed", base_seed + idx if isinstance(idx, int) and not isinstance(idx, bool) else None)
            if (
                isinstance(idx, int)
                and not isinstance(idx, bool)
                and isinstance(seed, int)
                and not isinstance(seed, bool)
            ):
                out.setdefault((seed, idx), row)
    return out


def compute_paired_comparisons(
    configs: Sequence[CaseConfig], results: Sequence[CaseResult]
) -> tuple[PairedComparison, ...]:
    """Compare ``native`` (or first case) against other backends on matched seeds & identical benchmark settings.

    Returns:
        Tuple of paired comparisons for tasks with at least one matched seed.
    """
    by_id = {res.id: res for res in results}
    groups: dict[tuple[object, ...], list[tuple[CaseConfig, CaseResult]]] = {}
    for cfg in configs:
        res = by_id.get(cfg.id)
        if (
            res is not None
            and res.benchmark is not None
            and cfg.benchmark is not None
            and res.execution_status == "passed"
        ):
            b = cfg.benchmark
            grp = (
                cfg.engine,
                cfg.policy,
                cfg.source,
                b.kind,
                b.task_suite or "",
                b.effective_max_steps,
                b.observation_height,
                b.observation_width,
            )
            groups.setdefault(grp, []).append((cfg, res))

    comparisons: list[PairedComparison] = []
    for group in groups.values():
        ref_cfg, ref_res = next((pair for pair in group if pair[0].backend == "native"), group[0])
        if ref_cfg.benchmark is None or ref_res.benchmark is None:
            continue
        ref_tasks = {
            str(t["task_id"]): t
            for t in cast("list[Mapping[str, object]]", ref_res.benchmark.get("tasks", []))
            if isinstance(t, Mapping)
        }
        for cand_cfg, cand_res in group:
            if cand_res.id == ref_res.id or cand_cfg.benchmark is None or cand_res.benchmark is None:
                continue
            for task in cast("list[Mapping[str, object]]", cand_res.benchmark.get("tasks", [])):
                task_id = str(task.get("task_id", ""))
                if task_id not in ref_tasks:
                    continue
                refs, cands = (
                    _episode_map(ref_tasks[task_id], ref_cfg.benchmark.seed),
                    _episode_map(task, cand_cfg.benchmark.seed),
                )
                matched = sorted(refs.keys() & cands.keys())
                if not matched:
                    continue
                both = ref_only = cand_only = both_failed = 0
                diffs: list[float] = []
                for ep_key in matched:
                    r_ok, c_ok = refs[ep_key].get("success") is True, cands[ep_key].get("success") is True
                    both, ref_only = both + int(r_ok and c_ok), ref_only + int(r_ok and not c_ok)
                    cand_only, both_failed = (
                        cand_only + int(c_ok and not r_ok),
                        both_failed + int(not r_ok and not c_ok),
                    )
                    diffs.append(
                        _finite(cands[ep_key].get("sum_reward", 0.0), "candidate reward")
                        - _finite(refs[ep_key].get("sum_reward", 0.0), "reference reward")
                    )
                n = len(matched)
                r_rate, c_rate = (both + ref_only) * 100.0 / n, (both + cand_only) * 100.0 / n
                comparisons.append(
                    PairedComparison(
                        policy=ref_res.policy,
                        source=ref_cfg.source,
                        benchmark_kind=ref_cfg.benchmark.kind,
                        task_suite=ref_cfg.benchmark.task_suite,
                        task_id=task_id,
                        reference_case_id=ref_res.id,
                        candidate_case_id=cand_res.id,
                        reference_backend=ref_res.backend,
                        candidate_backend=cand_res.backend,
                        num_paired_episodes=n,
                        matched_seeds=tuple(k[0] for k in matched),
                        reference_success_rate=round(r_rate, 4),
                        candidate_success_rate=round(c_rate, 4),
                        sr_diff_pct=round(c_rate - r_rate, 4),
                        both_succeeded=both,
                        reference_only_succeeded=ref_only,
                        candidate_only_succeeded=cand_only,
                        both_failed=both_failed,
                        mean_reward_diff=round(sum(diffs) / n, 6),
                        max_abs_reward_diff=round(max(abs(d) for d in diffs), 6),
                    ),
                )
    return tuple(comparisons)
