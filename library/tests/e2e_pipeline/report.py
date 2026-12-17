# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Finite, redacted, versioned JSON reports for E2E validation runs."""

from __future__ import annotations

import json
import os
import re
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, NoReturn, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from .config import validate_json_value

REPORT_SCHEMA_VERSION = 1
CheckStatus = Literal["passed", "failed", "skipped"]
ExecutionStatus = Literal["passed", "failed"]
QualityGateStatus = Literal["passed", "failed", "not_configured"]
_SECRET_ASSIGN_RE = re.compile(
    r"(?i)(\b(?:HF_TOKEN|HUGGINGFACE_HUB_TOKEN|HUGGINGFACEHUB_API_TOKEN|OPENAI_API_KEY|GITHUB_TOKEN|"
    r"GITHUB_PAT|API_KEY|ACCESS_TOKEN|PASSWORD|SECRET|TOKEN|AWS_SECRET_ACCESS_KEY)\b\s*[:=]\s*['\"]?)([^'\"\s,;}]+)",
)
_TOKEN_RE = re.compile(r"\b(?:hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")
_QUOTED_PATH_RE = re.compile(r"(['\"])(?:[A-Za-z]:[\\/]|/)[^'\"]+\1")
_ABSOLUTE_PATH_RE = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z]:[\\/]|/)[^\s,;<>\"']+")
_DIAGNOSTIC_LIMIT = 800
_MAX_REPORT_BYTES = 16 * 1024 * 1024

# ruff: noqa: TRY301  # Report readers translate internal validation failures to a stable ValueError.


class _ReportModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


def redact_diagnostic(value: str | None, private_paths: tuple[str, ...] = ()) -> str:
    """Remove credentials and absolute paths from human-readable diagnostics.

    Returns:
        Bounded sanitized text.
    """
    if not value:
        return ""
    for private_path in sorted((path for path in private_paths if path), key=len, reverse=True):
        value = value.replace(private_path, "<path>")
    value = _SECRET_ASSIGN_RE.sub(r"\1<redacted>", value)
    value = _TOKEN_RE.sub("<redacted-token>", value)
    value = _QUOTED_PATH_RE.sub("<path>", value)
    value = _ABSOLUTE_PATH_RE.sub("<path>", value)
    return value[-_DIAGNOSTIC_LIMIT:]


def _reject_json_constant(value: str) -> NoReturn:
    msg = f"Invalid JSON numeric constant {value}."
    raise ValueError(msg)


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            msg = f"Duplicate JSON object key {key!r}."
            raise ValueError(msg)
        result[key] = value
    return result


def _read_report_json(path: Path) -> object:
    if path.is_symlink():
        msg = "Report files must not be symbolic links."
        raise ValueError(msg)
    descriptor: int | None = None
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        file_info = os.fstat(descriptor)
        if not stat.S_ISREG(file_info.st_mode):
            msg = "Report path must be a regular file."
            raise ValueError(msg)
        if file_info.st_size > _MAX_REPORT_BYTES:
            msg = "Report file exceeds the 16 MiB read limit."
            raise ValueError(msg)
        with os.fdopen(descriptor, "r", encoding="utf-8") as stream:
            descriptor = None
            return json.load(
                stream,
                parse_constant=_reject_json_constant,
                object_pairs_hook=_reject_duplicate_keys,
            )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        msg = "Report is not readable finite JSON."
        raise ValueError(msg) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _write_report_json(path: Path, payload: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        msg = "Report files must not be written through symbolic links."
        raise ValueError(msg)
    descriptor: int | None = None
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            descriptor = None
            stream.write(payload)
    except OSError as error:
        msg = "Report could not be written safely."
        raise ValueError(msg) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    return path.resolve(strict=True)


class CheckResult(_ReportModel):
    """Result of one execution or quality-gate check."""

    name: str = Field(min_length=1)
    status: CheckStatus
    message: str = ""
    duration_ms: float = Field(default=0.0, ge=0.0)
    metrics: dict[str, object] = Field(default_factory=dict)
    scope: Literal["execution", "quality"] = "execution"

    @field_validator("message")
    @classmethod
    def _redact_message(cls, value: str) -> str:
        return redact_diagnostic(value)

    @model_validator(mode="after")
    def _safe_contents(self) -> Self:
        validate_json_value(self.metrics)
        return self


class CaseResult(_ReportModel):
    """Execution, quality, and metric results for one suite case."""

    id: str = Field(min_length=1)
    engine: str = Field(min_length=1)
    policy: str = Field(min_length=1)
    backend: str = Field(min_length=1)
    device: str = Field(min_length=1)
    requested_device: str | None = None
    revision: str = "unknown"
    status: ExecutionStatus
    execution_status: ExecutionStatus
    quality_gate_status: QualityGateStatus = "not_configured"
    failure_reason: str | None = None
    caveats: tuple[str, ...] = ()
    duration_s: float = Field(default=0.0, ge=0.0)
    checks: tuple[CheckResult, ...] = ()
    latency: dict[str, object] | None = None
    benchmark: dict[str, object] | None = None
    metrics: dict[str, object] = Field(default_factory=dict)

    @field_validator("failure_reason")
    @classmethod
    def _redact_failure_reason(cls, value: str | None) -> str | None:
        return redact_diagnostic(value) if value is not None else None

    @model_validator(mode="after")
    def _safe_contents(self) -> Self:
        expected = "failed" if self.execution_status == "failed" or self.quality_gate_status == "failed" else "passed"
        if self.status != expected:
            msg = "Case status does not match execution and quality-gate statuses."
            raise ValueError(msg)
        validate_json_value((self.latency, self.benchmark, self.metrics))
        return self


class PairedComparison(_ReportModel):
    """Matched-seed success and reward comparison between two backends."""

    policy: str = Field(min_length=1)
    source: str = Field(min_length=1)
    benchmark_kind: str = Field(min_length=1)
    task_suite: str | None = None
    task_id: str = Field(min_length=1)
    reference_case_id: str = Field(min_length=1)
    candidate_case_id: str = Field(min_length=1)
    reference_backend: str = Field(min_length=1)
    candidate_backend: str = Field(min_length=1)
    num_paired_episodes: int = Field(ge=1)
    matched_seeds: tuple[int | None, ...]
    reference_success_rate: float
    candidate_success_rate: float
    sr_diff_pct: float
    both_succeeded: int = Field(ge=0)
    reference_only_succeeded: int = Field(ge=0)
    candidate_only_succeeded: int = Field(ge=0)
    both_failed: int = Field(ge=0)
    mean_reward_diff: float
    max_abs_reward_diff: float

    @model_validator(mode="after")
    def _validate_counts(self) -> Self:
        if len(self.matched_seeds) != self.num_paired_episodes:
            msg = "Paired comparison seed count must match num_paired_episodes."
            raise ValueError(msg)
        categories = (
            self.both_succeeded + self.reference_only_succeeded + self.candidate_only_succeeded + self.both_failed
        )
        if categories != self.num_paired_episodes:
            msg = "Paired comparison outcome counts must sum to num_paired_episodes."
            raise ValueError(msg)
        return self


class SuiteReport(_ReportModel):
    """Versioned report for one E2E suite execution."""

    schema_version: int = Field(default=REPORT_SCHEMA_VERSION, strict=True)
    generated_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    suite_name: str = Field(min_length=1)
    description: str = ""
    duration_s: float = Field(default=0.0, ge=0.0)
    cases: tuple[CaseResult, ...] = ()
    paired_comparisons: tuple[PairedComparison, ...] = ()
    summary: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_report(self) -> Self:
        if self.schema_version != REPORT_SCHEMA_VERSION:
            msg = f"Unsupported report schema_version {self.schema_version!r}."
            raise ValueError(msg)
        validate_json_value(self.summary)
        return self

    @property
    def execution_status(self) -> ExecutionStatus:
        """Hard pipeline and enabled-check status across cases."""
        return "failed" if any(case.execution_status == "failed" for case in self.cases) else "passed"

    @property
    def quality_gate_status(self) -> QualityGateStatus:
        """Aggregate configured success-rate floor status."""
        if any(case.quality_gate_status == "failed" for case in self.cases):
            return "failed"
        if any(case.quality_gate_status == "passed" for case in self.cases):
            return "passed"
        return "not_configured"

    @property
    def status(self) -> ExecutionStatus:
        """Overall status, including configured quality floors."""
        return "failed" if self.execution_status == "failed" or self.quality_gate_status == "failed" else "passed"

    @property
    def passed(self) -> bool:
        """Whether execution and all configured quality floors passed."""
        return self.status == "passed"

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible dictionary including aggregate statuses."""
        result = self.model_dump(mode="json")
        result.update(
            status=self.status,
            execution_status=self.execution_status,
            quality_gate_status=self.quality_gate_status,
        )
        validate_json_value(result)
        return result

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize stable finite JSON with a trailing newline.

        Returns:
            Finite JSON string.
        """
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, allow_nan=False) + "\n"

    def write(self, path: str | Path) -> Path:
        """Safely write the report to a regular file.

        Returns:
            Resolved output path.
        """
        return _write_report_json(Path(path).expanduser(), self.to_json())

    @classmethod
    def from_dict(cls, payload: object) -> Self:
        """Validate report fields, schema version, and computed aggregate statuses.

        Returns:
            A validated report instance.

        Raises:
            TypeError: If the input is not a JSON object.
            ValueError: If report fields or aggregate statuses are invalid.
        """
        expected_fields = {
            "schema_version",
            "generated_at",
            "suite_name",
            "description",
            "duration_s",
            "cases",
            "paired_comparisons",
            "summary",
            "status",
            "execution_status",
            "quality_gate_status",
        }
        if not isinstance(payload, dict):
            msg = "Suite report must be a JSON object."
            raise TypeError(msg)
        if payload.keys() != expected_fields:
            msg = "Suite report fields do not match report schema v1."
            raise ValueError(msg)
        version = payload["schema_version"]
        if isinstance(version, bool) or version != REPORT_SCHEMA_VERSION:
            msg = f"Unsupported report schema_version {version!r}."
            raise ValueError(msg)
        report = cls.model_validate({
            key: value
            for key, value in payload.items()
            if key
            not in {
                "status",
                "execution_status",
                "quality_gate_status",
            }
        })
        if (
            payload["status"] != report.status
            or payload["execution_status"] != report.execution_status
            or payload["quality_gate_status"] != report.quality_gate_status
        ):
            msg = "Report aggregate statuses do not match its case results."
            raise ValueError(msg)
        return report

    @classmethod
    def read(cls, path: str | Path) -> Self:
        """Read and validate a regular, non-symlink report file.

        Returns:
            The validated report.
        """
        return cls.from_dict(_read_report_json(Path(path).expanduser()))


__all__ = [
    "REPORT_SCHEMA_VERSION",
    "CaseResult",
    "CheckResult",
    "PairedComparison",
    "SuiteReport",
    "redact_diagnostic",
]
