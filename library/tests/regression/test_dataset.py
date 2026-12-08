# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The committed regression dataset is what its seeded script writes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.assets import make_regression_dataset
from tests.regression.conftest import DATASET, package_files

pytestmark = pytest.mark.regression


def test_the_script_reproduces_the_committed_dataset(tmp_path: Path) -> None:
    """Compare content, not bytes: parquet writers stamp versions and LeRobot orders stats keys freely."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    generated = make_regression_dataset.make(tmp_path / "regression")

    assert package_files(generated) == package_files(DATASET)
    for name in package_files(DATASET):
        committed, fresh = DATASET / name, generated / name
        if name.endswith(".parquet"):
            assert pq.read_table(fresh).equals(pq.read_table(committed)), f"{name} changed"
        else:
            assert json.loads(fresh.read_text(encoding="utf-8")) == json.loads(committed.read_text(encoding="utf-8"))
    assert sum((DATASET / name).stat().st_size for name in package_files(DATASET)) < 1_000_000
