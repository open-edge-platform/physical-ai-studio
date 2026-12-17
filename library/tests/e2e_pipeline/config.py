# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Frozen, engine-neutral configuration models for E2E validation suites."""

from __future__ import annotations

import errno
import math
import os
import re
import stat
from copy import deepcopy
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

CONFIG_SCHEMA_VERSION = 1
_SAFE_ID_RE = re.compile(r"[a-zA-Z0-9._-]{1,64}\Z")
_REPO_ID_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}/[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}\Z")
_COMMIT_RE = re.compile(r"[0-9a-f]{40}\Z")
_MAX_CONFIG_DEPTH = 64


class _FrozenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


def validate_json_value(root: object) -> None:
    """Reject non-JSON values, non-finite numbers, cycles, and excessive nesting.

    Raises:
        TypeError: If a value or object key is not JSON-compatible.
        ValueError: If a value is non-finite, cyclic, or too deeply nested.
    """
    pending: list[tuple[object, bool, int]] = [(root, False, 0)]
    active: set[int] = set()
    finished: set[int] = set()
    while pending:
        value, exiting, depth = pending.pop()
        identity = id(value)
        if exiting:
            active.discard(identity)
            finished.add(identity)
            continue
        if value is None or isinstance(value, (str, bool, int)):
            continue
        if isinstance(value, float):
            if not math.isfinite(value):
                msg = "Configuration values must contain only finite numbers."
                raise ValueError(msg)
            continue
        if not isinstance(value, (dict, list, tuple)):
            msg = f"Configuration value {type(value).__name__} is not JSON-compatible."
            raise TypeError(msg)
        if identity in active:
            msg = "Configuration values must not contain cycles."
            raise ValueError(msg)
        if identity in finished:
            continue
        if depth >= _MAX_CONFIG_DEPTH:
            msg = f"Configuration nesting exceeds {_MAX_CONFIG_DEPTH} levels."
            raise ValueError(msg)
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                msg = "Configuration object keys must be strings."
                raise TypeError(msg)
            children = list(value.values())
        else:
            children = list(value)
        active.add(identity)
        pending.append((value, True, depth))
        pending.extend((child, False, depth + 1) for child in reversed(children))


def _merge_defaults(base: object, override: object) -> object:
    """Recursively merge mappings while isolating defaults from parsed cases.

    Returns:
        A deeply copied merged value.
    """
    if isinstance(base, dict) and isinstance(override, dict):
        merged = deepcopy(base)
        for key, value in override.items():
            merged[key] = _merge_defaults(merged[key], value) if key in merged else deepcopy(value)
        return merged
    return deepcopy(override)


def _require_safe_id(value: str, *, label: str) -> str:
    if _SAFE_ID_RE.fullmatch(value) is None:
        msg = f"{label} must match [a-zA-Z0-9._-]{{1,64}}."
        raise ValueError(msg)
    return value


def _require_pin(value: str, *, label: str) -> str:
    if _COMMIT_RE.fullmatch(value) is None:
        msg = f"{label} requires a 40-character lowercase commit SHA."
        raise ValueError(msg)
    return value


class HubSourceConfig(_FrozenModel):
    """Pinned Hugging Face model source."""

    kind: Literal["hub"] = "hub"
    repo_id: str = Field(min_length=3)
    revision: str
    config_overrides: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_source(self) -> Self:
        if _REPO_ID_RE.fullmatch(self.repo_id) is None:
            msg = "Hub repo_id must be a safe 'namespace/repository' identifier."
            raise ValueError(msg)
        _require_pin(self.revision, label=f"Hub source {self.repo_id!r}")
        validate_json_value(self.config_overrides)
        return self


class TrainSourceConfig(_FrozenModel):
    """Training source using an engine-specific deterministic dispatcher."""

    kind: Literal["train"] = "train"
    engine: str = "lerobot"
    policy: str = Field(min_length=1)
    dataset_repo_id: str = Field(min_length=3)
    dataset_revision: str
    episodes: tuple[int, ...] | None = None
    steps: int = Field(default=20, ge=1)
    batch_size: int = Field(default=4, ge=1)
    seed: int = 42
    device: str = Field(default="auto", min_length=1)
    policy_settings: dict[str, object] = Field(default_factory=dict)
    extra_settings: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_source(self) -> Self:
        _require_safe_id(self.engine, label="Train source engine")
        _require_safe_id(self.policy, label="Train source policy")
        if _REPO_ID_RE.fullmatch(self.dataset_repo_id) is None:
            msg = "dataset_repo_id must be a safe 'namespace/repository' identifier."
            raise ValueError(msg)
        _require_pin(self.dataset_revision, label=f"Train dataset {self.dataset_repo_id!r}")
        if not self.device.strip():
            msg = "Train source device must not be empty."
            raise ValueError(msg)
        if self.episodes is not None and any(index < 0 for index in self.episodes):
            msg = "Train source episode indices must be non-negative."
            raise ValueError(msg)
        validate_json_value((self.policy_settings, self.extra_settings))
        return self


class LocalSourceConfig(_FrozenModel):
    """Local checkpoint source, materialized as a regular file or directory."""

    kind: Literal["local"] = "local"
    path: str = Field(min_length=1)
    config_overrides: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_overrides(self) -> Self:
        validate_json_value(self.config_overrides)
        if not self.path.strip():
            msg = "Local source path must not be empty."
            raise ValueError(msg)
        return self


SourceConfig = Annotated[HubSourceConfig | TrainSourceConfig | LocalSourceConfig, Field(discriminator="kind")]


class BenchmarkConfig(_FrozenModel):
    """Optional closed-loop simulation benchmark configuration."""

    kind: Literal["pusht", "libero"]
    task_suite: str | None = None
    task_ids: tuple[int, ...] | None = None
    num_episodes: int = Field(default=10, ge=1)
    max_steps: int | None = Field(default=None, ge=1)
    seed: int = 100_000
    observation_height: int = Field(default=256, ge=1)
    observation_width: int = Field(default=256, ge=1)
    record_mode: Literal["none", "failures", "successes", "all"] = "none"

    @model_validator(mode="after")
    def _validate_benchmark(self) -> Self:
        if self.kind == "libero" and not (self.task_suite and self.task_suite.strip()):
            msg = "LIBERO benchmark configuration requires a non-empty task_suite."
            raise ValueError(msg)
        if self.task_ids is not None and any(task_id < 0 for task_id in self.task_ids):
            msg = "Benchmark task IDs must be non-negative."
            raise ValueError(msg)
        return self


class LatencyConfig(_FrozenModel):
    """Runtime inference latency measurement parameters."""

    enabled: bool = True
    warmup_iters: int = Field(default=1, ge=1)
    max_iters: int = Field(default=10, ge=1)
    max_duration_ms: int | None = Field(default=60_000, ge=1)
    task_prompt: str | None = None


class ChecksConfig(_FrozenModel):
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

    @model_validator(mode="after")
    def _validate_timeout(self) -> Self:
        if not math.isfinite(self.tier3_timeout_s):
            msg = "tier3_timeout_s must be finite and positive."
            raise ValueError(msg)
        return self


class CaseConfig(_FrozenModel):
    """One declarative policy export, runtime, latency, and optional benchmark case."""

    id: str
    engine: str = "lerobot"
    policy: str = Field(min_length=1)
    source: str = Field(min_length=1)
    backend: str = Field(min_length=1)
    device: str = "auto"
    precision: str = "default"
    export_options: dict[str, object] = Field(default_factory=dict)
    model_kwargs: dict[str, object] = Field(default_factory=dict)
    expected_chunk_size: int | None = Field(default=None, ge=1)
    min_success_rate: float | None = Field(default=None, ge=0.0, le=100.0)
    caveats: tuple[str, ...] = ()
    benchmark: BenchmarkConfig | None = None
    latency: LatencyConfig = Field(default_factory=LatencyConfig)
    checks: ChecksConfig = Field(default_factory=ChecksConfig)

    @model_validator(mode="after")
    def _validate_case(self) -> Self:
        _require_safe_id(self.id, label="Case id")
        _require_safe_id(self.engine, label="Case engine")
        if not self.device.strip():
            msg = "Case device must not be empty."
            raise ValueError(msg)
        if not self.policy.strip() or not self.backend.strip() or not self.source.strip():
            msg = "Case policy, backend, and source must not be empty."
            raise ValueError(msg)
        _require_safe_id(self.policy, label="Case policy")
        _require_safe_id(self.backend, label="Case backend")
        if self.min_success_rate is not None and not math.isfinite(self.min_success_rate):
            msg = "min_success_rate must be finite."
            raise ValueError(msg)
        validate_json_value((self.export_options, self.model_kwargs))
        return self


class SuiteDefaultsConfig(_FrozenModel):
    """Suite-level partial defaults merged into each case by deep copy."""

    engine: str = "lerobot"
    device: str | None = None
    precision: str | None = None
    export_options: dict[str, object] = Field(default_factory=dict)
    model_kwargs: dict[str, object] = Field(default_factory=dict)
    benchmark: dict[str, object] = Field(default_factory=dict)
    latency: dict[str, object] = Field(default_factory=dict)
    checks: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_defaults(self) -> Self:
        _require_safe_id(self.engine, label="Default engine")
        if self.device is not None and not self.device.strip():
            msg = "Default device must not be empty."
            raise ValueError(msg)
        if self.precision is not None and not self.precision.strip():
            msg = "Default precision must not be empty."
            raise ValueError(msg)
        validate_json_value((self.export_options, self.model_kwargs, self.benchmark, self.latency, self.checks))
        return self


class SuiteConfig(_FrozenModel):
    """Versioned YAML schema describing a set of engine-agnostic E2E cases."""

    schema_version: int = Field(default=CONFIG_SCHEMA_VERSION, strict=True)
    name: str = Field(min_length=1)
    description: str = ""
    defaults: SuiteDefaultsConfig = Field(default_factory=SuiteDefaultsConfig)
    sources: dict[str, SourceConfig]
    cases: tuple[CaseConfig, ...] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def _merge_case_defaults(cls, raw: object) -> object:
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
            for field in ("engine", "device", "precision"):
                if field not in merged and defaults.get(field) is not None:
                    merged[field] = deepcopy(defaults[field])
            for section in ("export_options", "model_kwargs", "benchmark", "latency", "checks"):
                base = defaults.get(section)
                if section == "benchmark" and section not in merged:
                    continue
                if isinstance(base, dict):
                    current = merged.get(section, {})
                    if isinstance(current, dict):
                        merged[section] = _merge_defaults(base, current)
                    elif section not in merged:
                        merged[section] = deepcopy(base)
            merged_cases.append(merged)
        copied["cases"] = merged_cases
        return copied

    @model_validator(mode="after")
    def _validate_references(self) -> Self:
        if self.schema_version != CONFIG_SCHEMA_VERSION:
            msg = f"Unsupported suite schema_version {self.schema_version!r}."
            raise ValueError(msg)
        if not self.name.strip():
            msg = "Suite name must not be empty."
            raise ValueError(msg)
        for source_name in self.sources:
            _require_safe_id(source_name, label="Source name")
        seen: set[str] = set()
        for case in self.cases:
            if case.id in seen:
                msg = f"Duplicate suite case id {case.id!r}."
                raise ValueError(msg)
            seen.add(case.id)
            if case.source not in self.sources:
                msg = f"Case {case.id!r} references unknown source {case.source!r}."
                raise ValueError(msg)
            source = self.sources[case.source]
            if isinstance(source, TrainSourceConfig) and source.engine != case.engine:
                msg = f"Case {case.id!r} selects engine {case.engine!r} but its training source uses {source.engine!r}."
                raise ValueError(msg)
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Load a suite from a regular, non-symlink YAML file.

        Returns:
            A validated suite configuration.

        Raises:
            OSError: If the suite file cannot be opened.
            TypeError: If the YAML root is not an object.
            ValueError: If the path is a symlink or the schema is invalid.
        """
        candidate = Path(path).expanduser()
        if candidate.is_symlink():
            msg = "Suite YAML files must not be symbolic links."
            raise ValueError(msg)
        descriptor: int | None = None
        try:
            descriptor = os.open(candidate, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                msg = "Suite YAML path must be a regular file."
                raise ValueError(msg)
            with os.fdopen(descriptor, "r", encoding="utf-8") as stream:
                descriptor = None
                raw = yaml.safe_load(stream)
        except OSError as error:
            if error.errno == errno.ELOOP:  # O_NOFOLLOW rejected a raced symlink.
                msg = "Suite YAML files must not be symbolic links."
                raise ValueError(msg) from error
            raise
        finally:
            if descriptor is not None:
                os.close(descriptor)
        if not isinstance(raw, dict):
            msg = "Suite YAML root must be a mapping."
            raise TypeError(msg)
        try:
            validate_json_value(raw)
            return cls.model_validate(raw)
        except (TypeError, ValueError) as error:
            msg = f"Invalid suite YAML: {error}"
            raise ValueError(msg) from error


__all__ = [
    "CONFIG_SCHEMA_VERSION",
    "BenchmarkConfig",
    "CaseConfig",
    "ChecksConfig",
    "HubSourceConfig",
    "LatencyConfig",
    "LocalSourceConfig",
    "SourceConfig",
    "SuiteConfig",
    "SuiteDefaultsConfig",
    "TrainSourceConfig",
]
