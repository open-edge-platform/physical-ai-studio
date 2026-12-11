# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures of the regression suite: the fixed dataset, fixed observations and goldens."""

from __future__ import annotations

import io
import json
import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

DATASET = Path(__file__).parents[1] / "assets" / "regression_dataset"
GOLDEN_DIR = Path(__file__).with_name("golden")
# Frames the policies act on: the start, middle and end of two episodes, in dataset order.
FIXED_FRAMES = (0, 10, 19, 40, 50, 59)


@pytest.fixture(scope="session", autouse=True)
def _offline() -> Iterator[None]:
    """Fail instead of reaching the Hugging Face Hub; workers inherit these variables."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HF_HUB_OFFLINE", "1")
        patch.setenv("HF_DATASETS_OFFLINE", "1")
        # Patch import-time cached flags too in case these libraries were imported during collection.
        if (hf_constants := sys.modules.get("huggingface_hub.constants")) is not None:
            patch.setattr(hf_constants, "HF_HUB_OFFLINE", value=True, raising=False)
        if (datasets_config := sys.modules.get("datasets.config")) is not None:
            patch.setattr(datasets_config, "HF_HUB_OFFLINE", value=True, raising=False)
            patch.setattr(datasets_config, "HF_DATASETS_OFFLINE", value=True, raising=False)
        yield


@pytest.fixture(scope="session")
def regression_dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a private copy of the committed dataset, so no run writes beside the committed files."""
    root = tmp_path_factory.mktemp("dataset") / "regression"
    shutil.copytree(DATASET, root)
    return root


def fixed_frames() -> list[dict[str, np.ndarray]]:
    """Read the fixed frames as ``state`` (float32) and ``image`` (uint8, HWC) arrays."""
    import pyarrow.parquet as pq  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    table = pq.read_table(DATASET / "data" / "chunk-000" / "file-000.parquet").to_pydict()
    return [
        {
            "state": np.asarray(table["observation.state"][index], dtype=np.float32),
            "image": np.asarray(Image.open(io.BytesIO(table["observation.images.top"][index]["bytes"])).convert("RGB")),
        }
        for index in FIXED_FRAMES
    ]


def package_files(package: Path) -> list[str]:
    """List a package's files relative to its root."""
    return sorted(path.relative_to(package).as_posix() for path in package.rglob("*") if path.is_file())


class Golden:
    """Expected values of one regression case, stored as JSON in ``golden/<case>.json``.

    Each check records the actual value. With ``--update-golden`` the checks pass, and :meth:`save`,
    called once the test's own parity checks passed, replaces the stored values; keys a run does not
    check, such as a backend that is not installed, keep their stored values.
    """

    def __init__(self, path: Path, *, update: bool) -> None:
        self.path = path
        self.update = update
        self.expected: dict[str, Any] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        self.actual: dict[str, Any] = {}

    def _stored(self, key: str) -> Any:  # noqa: ANN401
        if key not in self.expected:
            pytest.fail(f"{self.path.name} has no {key!r}; record it with --update-golden.")
        return self.expected[key]

    def close(self, key: str, actual: object, *, rtol: float, atol: float) -> None:
        """Compare numbers within the case's drift tolerance."""
        values = np.asarray(actual, dtype=np.float64)
        self.actual[key] = values.tolist()
        if not self.update:
            np.testing.assert_allclose(
                values,
                np.asarray(self._stored(key), dtype=np.float64),
                rtol=rtol,
                atol=atol,
                err_msg=f"{key} drifted from {self.path.name}; rerun with --update-golden if the change is intended.",
            )

    def equal(self, key: str, actual: object) -> None:
        """Compare JSON values, such as a manifest or a file list, exactly."""
        self.actual[key] = json.loads(json.dumps(actual))
        if not self.update:
            assert self.actual[key] == self._stored(key), f"{key} differs from {self.path.name}."

    def save(self) -> None:
        """Write the recorded values back under ``--update-golden``; does nothing otherwise."""
        if self.update and self.actual:
            merged = {**self.expected, **self.actual}
            self.path.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@pytest.fixture
def golden(request: pytest.FixtureRequest) -> Callable[[str], Golden]:
    """Open the golden of a case by name."""
    update = bool(request.config.getoption("--update-golden"))
    return lambda name: Golden(GOLDEN_DIR / f"{name}.json", update=update)
