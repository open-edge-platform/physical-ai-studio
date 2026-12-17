# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Command-line entrypoint for ``python -m tests.e2e_pipeline``."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .suite import ValidationSuite


def main(argv: list[str] | None = None) -> int:
    """Run the selected suite and return a process status code.

    Returns:
        Zero when the suite passes; one when a case fails.
    """
    parser = argparse.ArgumentParser(
        prog="python -m tests.e2e_pipeline",
        description="Run a declarative Physical AI E2E validation suite.",
    )
    parser.add_argument("--suite", type=Path, required=True, help="Path to suite YAML configuration.")
    parser.add_argument("--case", action="append", dest="cases", help="Case ID filter; repeat to select multiple.")
    parser.add_argument("--engine", help="Restrict execution to an engine name.")
    parser.add_argument("--work-dir", type=Path, help="Workspace for checkpoints, exports, videos, and logs.")
    parser.add_argument("--output", type=Path, help="Path to write the versioned JSON report.")
    parser.add_argument("--skip-checks", action="store_true", help="Skip optional contract and isolation checks.")
    parser.add_argument("--skip-benchmark", action="store_true", help="Skip configured simulation benchmarks.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    suite = ValidationSuite.from_yaml(args.suite)
    report = suite.run(
        output_path=args.output,
        work_dir=args.work_dir,
        case_ids=args.cases,
        engine_filter=args.engine,
        skip_checks=args.skip_checks,
        skip_benchmark=args.skip_benchmark,
    )
    if args.output is None:
        print(report.to_json(), end="")  # noqa: T201  # CLI output is the requested report.
    else:
        print(  # noqa: T201  # CLI output summarizes the destination file.
            f"Suite status={report.status} execution={report.execution_status} "
            f"quality={report.quality_gate_status} "
            f"({report.summary['passed_cases']}/{report.summary['total_cases']} cases passed); "
            f"report: {args.output.expanduser().resolve()}",
        )
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main"]
