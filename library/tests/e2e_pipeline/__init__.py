# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Engine-neutral E2E and regression validation for Physical AI policies."""

from .checks import (
    check_discovery,
    check_environment_integrity,
    check_export_verification,
    check_manifest,
    check_model_io,
    check_tier3_isolation,
    check_worker_teardown,
)
from .config import (
    BenchmarkConfig,
    CaseConfig,
    ChecksConfig,
    HubSourceConfig,
    LatencyConfig,
    LocalSourceConfig,
    SuiteConfig,
    SuiteDefaultsConfig,
    TrainSourceConfig,
)
from .metrics import (
    artifact_size_mb,
    build_sample_inputs,
    compute_paired_comparisons,
    format_benchmark_results,
    measure_latency,
    wilson_interval_pct,
)
from .report import CaseResult, CheckResult, PairedComparison, SuiteReport
from .suite import ValidationSuite

__all__ = [
    "BenchmarkConfig",
    "CaseConfig",
    "CaseResult",
    "CheckResult",
    "ChecksConfig",
    "HubSourceConfig",
    "LatencyConfig",
    "LocalSourceConfig",
    "PairedComparison",
    "SuiteConfig",
    "SuiteDefaultsConfig",
    "SuiteReport",
    "TrainSourceConfig",
    "ValidationSuite",
    "artifact_size_mb",
    "build_sample_inputs",
    "check_discovery",
    "check_environment_integrity",
    "check_export_verification",
    "check_manifest",
    "check_model_io",
    "check_tier3_isolation",
    "check_worker_teardown",
    "compute_paired_comparisons",
    "format_benchmark_results",
    "measure_latency",
    "wilson_interval_pct",
]
