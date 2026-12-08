# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Device masking for engine workers; the protocol itself is covered by tests/regression."""

from __future__ import annotations

import pytest

from physicalai.engine import visible_devices


def test_visible_devices_index_the_callers_visible_gpus(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert visible_devices("cuda:1") == {"CUDA_VISIBLE_DEVICES": "1"}
    assert visible_devices("auto") == {}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2, 3")
    assert visible_devices("cuda:1") == {"CUDA_VISIBLE_DEVICES": "3"}
    with pytest.raises(ValueError, match="outside"):
        visible_devices("cuda:2")
    with pytest.raises(ValueError, match="not a CUDA device"):
        visible_devices("xpu:0")
