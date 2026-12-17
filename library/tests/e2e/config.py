# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pydantic configuration models for declarative E2E validation suites."""

from __future__ import annotations

import math
import re
from copy import deepcopy
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

CONFIG_SCHEMA_VERSION: Literal[1] = 1
_SAFE_ID_PATTERN = r"^[a-zA-Z0-9_-]{1,64}$"
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}\Z")
_MAX_DEPTH = 32

SafeId = Annotated[str, Field(pattern=_SAFE_ID_PATTERN)]
CommitSha = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
RepoId = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}/[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")]
NonEmptyStr = Annotated[str, Field(pattern=r".*\S.*")]


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


def require_safe_id(value: str, *, label: str) -> str:
    """Validate an identifier safe for use as a path segment (no dots or slashes).

    Returns:
        The validated identifier.

    Raises:
        ValueError: If ``value`` does not match ``[a-zA-Z0-9_-]{1,64}``.
    """
    if _SAFE_ID_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must match [a-zA-Z0-9_-]{{1,64}}.")
    return value


def require_finite_json(value: object, *, _depth: int = 0, _seen: set[int] | None = None) -> None:
    """Reject non-JSON types, non-string keys, non-finite floats, cycles, and deep nesting.

    Raises:
        TypeError: If a value or mapping key is not JSON-compatible.
        ValueError: If a float is non-finite, cyclic, or nested deeper than ``_MAX_DEPTH``.
    """
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Values must contain only finite numbers.")
        return
    if not isinstance(value, (dict, list, tuple)):
        raise TypeError(f"Value of type {type(value).__name__} is not JSON-compatible.")
    seen = _seen if _seen is not None else set()
    if id(value) in seen:
        raise ValueError("Values must not contain cycles.")
    if _depth >= _MAX_DEPTH:
        raise ValueError(f"Nesting exceeds {_MAX_DEPTH} levels.")
    seen.add(id(value))
    try:
        if isinstance(value, dict):
            for k, v in value.items():
                if not isinstance(k, str):
                    raise TypeError("JSON object keys must be strings.")
                require_finite_json(v, _depth=_depth + 1, _seen=seen)
        else:
            for item in value:
                require_finite_json(item, _depth=_depth + 1, _seen=seen)
    finally:
        seen.discard(id(value))


def _deep_merge(base: object, override: object) -> object:
    if isinstance(base, dict) and isinstance(override, dict):
        merged = deepcopy(base)
        for k, v in override.items():
            merged[k] = _deep_merge(merged[k], v) if k in merged else deepcopy(v)
        return merged
    return deepcopy(override)


class HubSourceConfig(_Frozen):
    """Pinned Hugging Face Hub checkpoint source."""

    kind: Literal["hub"] = "hub"
    repo_id: RepoId
    revision: CommitSha
    config_overrides: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_json(self) -> Self:
        require_finite_json(self.config_overrides)
        return self


class TrainSourceConfig(_Frozen):
    """Deterministic short-training checkpoint source."""

    kind: Literal["train"] = "train"
    engine: SafeId = "lerobot"
    policy: SafeId
    dataset_repo_id: RepoId
    dataset_revision: CommitSha
    episodes: tuple[int, ...] | None = None
    steps: int = Field(default=20, ge=1)
    batch_size: int = Field(default=4, ge=1)
    seed: int = 42
    device: NonEmptyStr = "auto"
    policy_settings: dict[str, object] = Field(default_factory=dict)
    extra_settings: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.episodes is not None and any(i < 0 for i in self.episodes):
            raise ValueError("Train source episode indices must be non-negative.")
        require_finite_json((self.policy_settings, self.extra_settings))
        return self


class LocalSourceConfig(_Frozen):
    """Local checkpoint file or directory source."""

    kind: Literal["local"] = "local"
    path: NonEmptyStr
    config_overrides: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_json(self) -> Self:
        require_finite_json(self.config_overrides)
        return self


SourceConfig = Annotated[HubSourceConfig | TrainSourceConfig | LocalSourceConfig, Field(discriminator="kind")]


class BenchmarkConfig(_Frozen):
    """Optional closed-loop simulation benchmark settings."""

    kind: Literal["pusht", "libero"]
    task_suite: str | None = None
    task_ids: tuple[int, ...] | None = None
    num_episodes: int = Field(default=10, ge=1)
    max_steps: int | None = Field(default=None, ge=1)
    seed: int = 100_000
    observation_height: int = Field(default=256, ge=1)
    observation_width: int = Field(default=256, ge=1)
    record_mode: Literal["none", "failures", "successes", "all"] = "none"

    @property
    def effective_max_steps(self) -> int | None:
        """Resolved rollout horizon used for both evaluation and paired comparison grouping."""
        return self.max_steps or 300 if self.kind == "pusht" else self.max_steps

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.kind == "libero" and not (self.task_suite and self.task_suite.strip()):
            raise ValueError("LIBERO benchmark requires a non-empty task_suite.")
        if self.task_ids is not None and any(tid < 0 for tid in self.task_ids):
            raise ValueError("Benchmark task IDs must be non-negative.")
        return self


class LatencyConfig(_Frozen):
    """Runtime inference latency measurement parameters."""

    enabled: bool = True
    warmup_iters: int = Field(default=1, ge=1)
    max_iters: int = Field(default=10, ge=1)
    max_duration_ms: int | None = Field(default=60_000, ge=1)
    task_prompt: str | None = None


class ChecksConfig(_Frozen):
    """Declarative switches for engine-neutral contract checks."""

    enabled: bool = True
    check_discovery: bool = True
    check_torch_free_discovery: bool = True
    check_environment: bool = True
    check_manifest: bool = True
    require_export_verification: bool = False
    check_model_io: bool = True
    deterministic_reset: bool = False
    check_worker_teardown: bool = True
    require_tier3: bool = False
    tier3_timeout_s: float = Field(default=120.0, gt=0)


class CaseConfig(_Frozen):
    """One declarative policy export, runtime, latency, and optional benchmark case."""

    id: SafeId
    engine: SafeId = "lerobot"
    policy: SafeId
    source: SafeId
    backend: SafeId
    device: NonEmptyStr = "auto"
    precision: NonEmptyStr = "default"
    export_options: dict[str, object] = Field(default_factory=dict)
    model_kwargs: dict[str, object] = Field(default_factory=dict)
    expected_chunk_size: int | None = Field(default=None, ge=1)
    min_success_rate: float | None = Field(default=None, ge=0.0, le=100.0)
    caveats: tuple[str, ...] = ()
    benchmark: BenchmarkConfig | None = None
    latency: LatencyConfig = Field(default_factory=LatencyConfig)
    checks: ChecksConfig = Field(default_factory=ChecksConfig)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.min_success_rate is not None and self.benchmark is None:
            raise ValueError("min_success_rate requires a configured benchmark.")
        require_finite_json((self.export_options, self.model_kwargs))
        return self


class SuiteDefaultsConfig(_Frozen):
    """Suite-level partial defaults merged into each case by deep copy."""

    engine: SafeId = "lerobot"
    device: NonEmptyStr | None = None
    precision: NonEmptyStr | None = None
    export_options: dict[str, object] = Field(default_factory=dict)
    model_kwargs: dict[str, object] = Field(default_factory=dict)
    benchmark: dict[str, object] = Field(default_factory=dict)
    latency: dict[str, object] = Field(default_factory=dict)
    checks: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_json(self) -> Self:
        require_finite_json((self.export_options, self.model_kwargs, self.benchmark, self.latency, self.checks))
        return self


class SuiteConfig(_Frozen):
    """Versioned YAML schema describing engine-agnostic E2E cases."""

    schema_version: Literal[1] = CONFIG_SCHEMA_VERSION
    name: NonEmptyStr
    description: str = ""
    defaults: SuiteDefaultsConfig = Field(default_factory=SuiteDefaultsConfig)
    sources: dict[SafeId, SourceConfig]
    cases: tuple[CaseConfig, ...] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _merge_defaults(cls, raw: object) -> object:
        if not isinstance(raw, dict):
            return raw
        copied = deepcopy(raw)
        defaults = copied.get("defaults", {})
        if isinstance(defaults, SuiteDefaultsConfig):
            defaults = defaults.model_dump(exclude_unset=True)
        cases = copied.get("cases")
        if not isinstance(defaults, dict) or not isinstance(cases, (list, tuple)):
            return copied
        merged_cases: list[object] = []
        for case in cases:
            if not isinstance(case, dict):
                merged_cases.append(case)
                continue
            merged = deepcopy(case)
            for k in ("engine", "device", "precision"):
                if k not in merged and defaults.get(k) is not None:
                    merged[k] = deepcopy(defaults[k])
            for sec in ("export_options", "model_kwargs", "benchmark", "latency", "checks"):
                if sec == "benchmark" and sec not in merged:
                    continue
                if isinstance(base := defaults.get(sec), dict):
                    cur = merged.get(sec)
                    merged[sec] = (
                        _deep_merge(base, cur)
                        if isinstance(cur, dict)
                        else (deepcopy(base) if sec not in merged else cur)
                    )
            merged_cases.append(merged)
        copied["cases"] = merged_cases
        return copied

    @model_validator(mode="after")
    def _validate_refs(self) -> Self:
        seen: set[str] = set()
        for case in self.cases:
            if case.id in seen:
                raise ValueError(f"Duplicate suite case id {case.id!r}.")
            seen.add(case.id)
            if case.source not in self.sources:
                raise ValueError(f"Case {case.id!r} references unknown source {case.source!r}.")
            src = self.sources[case.source]
            if isinstance(src, TrainSourceConfig) and src.engine != case.engine:
                raise ValueError(f"Case {case.id!r} engine {case.engine!r} disagrees with train source {src.engine!r}.")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Load a suite from a regular, non-symlink YAML file.

        Returns:
            Validated suite configuration.

        Raises:
            TypeError: If the YAML root is not a mapping.
            ValueError: If the file is a symlink, non-regular file, or invalid schema.
        """
        candidate = Path(path).expanduser()
        if candidate.is_symlink() or not candidate.is_file():
            raise ValueError("Suite YAML must be a regular, non-symlink file.")
        raw = yaml.safe_load(candidate.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise TypeError("Suite YAML root must be a mapping.")
        require_finite_json(raw)
        return cls.model_validate(raw)
