# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Stateless high-level facade for configuring and running validation suites."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .config import SuiteConfig
from .runner import run_suite, select_cases

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .config import CaseConfig
    from .report import SuiteReport


class ValidationSuite:
    """User-facing facade that preserves the suite file's relative-path base."""

    def __init__(self, config: SuiteConfig, *, base_dir: Path | None = None) -> None:
        """Store the validated config and its relative-source base directory."""
        self.config = config
        self.base_dir = (base_dir or Path.cwd()).expanduser().resolve(strict=True)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ValidationSuite:
        """Load a suite and anchor relative local sources at its YAML parent directory.

        Returns:
            A facade whose local source paths resolve relative to the YAML file.
        """
        source = Path(path).expanduser()
        config = SuiteConfig.from_yaml(source)
        return cls(config, base_dir=source.absolute().parent.resolve(strict=True))

    def select_cases(
        self,
        *,
        case_ids: Sequence[str] | None = None,
        engine_filter: str | None = None,
    ) -> tuple[CaseConfig, ...]:
        """Select configured cases without invoking engines or resolving sources.

        Returns:
            Selected case configs in declaration order.
        """
        return select_cases(self.config, case_ids=case_ids, engine_filter=engine_filter)

    def run(
        self,
        *,
        output_path: str | Path | None = None,
        work_dir: str | Path | None = None,
        case_ids: Sequence[str] | None = None,
        engine_filter: str | None = None,
        skip_checks: bool = False,
        skip_benchmark: bool = False,
    ) -> SuiteReport:
        """Run selected cases and optionally write the unified versioned report.

        Returns:
            The versioned suite report.
        """
        return run_suite(
            self.config,
            base_dir=self.base_dir,
            output_path=output_path,
            work_dir=work_dir,
            case_ids=case_ids,
            engine_filter=engine_filter,
            skip_checks=skip_checks,
            skip_benchmark=skip_benchmark,
        )


__all__ = ["ValidationSuite"]
