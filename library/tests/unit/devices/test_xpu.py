# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit Tests - XPU Device"""

from unittest.mock import MagicMock, patch

import pytest
import torch
from lightning.pytorch.strategies import StrategyRegistry
from lightning.pytorch.utilities.exceptions import MisconfigurationException

from physicalai.devices.xpu import XPUAccelerator, SingleXPUStrategy, XPUDDPStrategy


class TestXPUAccelerator:
    """Unit tests for XPUAccelerator class."""

    def test_is_available_returns_true_when_xpu_available(self):
        """Test is_available returns True when XPU is available."""
        assert XPUAccelerator.is_available() == torch.xpu.is_available()

    def test_parse_devices_returns_device_indexes_for_integer_count(self):
        """Test parse_devices expands an integer count into XPU device indexes."""
        with (
            patch("torch.xpu.is_available", return_value=True),
            patch("torch.xpu.device_count", return_value=4),
        ):
            assert XPUAccelerator.parse_devices(2) == [0, 1]

    def test_parse_devices_returns_device_indexes_for_numeric_string_count(self):
        """Test CLI numeric device-count strings resolve to XPU device indexes."""
        with (
            patch("torch.xpu.is_available", return_value=True),
            patch("torch.xpu.device_count", return_value=4),
        ):
            assert XPUAccelerator.parse_devices("4") == [0, 1, 2, 3]

    @pytest.mark.parametrize("devices", [0, -1, "0", "-1"])
    def test_parse_devices_rejects_non_positive_integer_count(self, devices):
        """Test parse_devices rejects non-positive integer device counts."""
        with pytest.raises(ValueError, match="at least 1"):
            XPUAccelerator.parse_devices(devices)

    @pytest.mark.parametrize("devices", [3, "3", [2], ["xpu:2"], [torch.device("xpu", 2)]])
    def test_parse_devices_rejects_out_of_range_selection(self, devices):
        """Test parse_devices rejects counts and indices beyond the available XPUs."""
        with (
            patch("torch.xpu.is_available", return_value=True),
            patch("torch.xpu.device_count", return_value=2),
            pytest.raises(ValueError, match="out of range"),
        ):
            XPUAccelerator.parse_devices(devices)

    def test_get_parallel_devices_from_indexes(self):
        """Test get_parallel_devices maps integer indexes to xpu torch.device objects."""
        assert XPUAccelerator.get_parallel_devices([0, 1]) == [
            torch.device("xpu", 0),
            torch.device("xpu", 1),
        ]

    def test_get_parallel_devices_from_device_strings(self):
        """Test get_parallel_devices maps device strings to xpu torch.device objects."""
        assert XPUAccelerator.get_parallel_devices(["xpu:0", "xpu:1"]) == [
            torch.device("xpu", 0),
            torch.device("xpu", 1),
        ]

    @pytest.mark.parametrize(
        ("device", "expected"),
        [
            (torch.device("xpu"), torch.device("xpu", 0)),
            (torch.device("xpu", 2), torch.device("xpu", 2)),
        ],
    )
    def test_get_parallel_devices_from_torch_devices(self, device, expected):
        """Test get_parallel_devices normalizes torch.device objects to explicit indices."""
        assert XPUAccelerator.get_parallel_devices([device]) == [expected]

    def test_get_device_stats_returns_xpu_memory_metrics(self):
        """Test XPU stats are exposed through Lightning's accelerator extension point."""
        properties = MagicMock(total_memory=1024 * 1024)
        with (
            patch("torch.xpu.memory_allocated", return_value=1_048_576 / 4),
            patch("torch.xpu.memory_reserved", return_value=1_048_576 / 2),
            patch("torch.xpu.max_memory_allocated", return_value=1_048_576 / 2),
            patch("torch.xpu.max_memory_reserved", return_value=1_048_576),
            patch("torch.xpu.get_device_properties", return_value=properties),
        ):
            stats = XPUAccelerator().get_device_stats(torch.device("xpu", 0))

        assert stats["memory_allocated_mb"] == 0.25
        assert stats["memory_reserved_mb"] == 0.5
        assert stats["max_memory_allocated_mb"] == 0.5
        assert stats["max_memory_reserved_mb"] == 1.0
        assert stats["memory_reserved_pct"] == 50.0


class TestSingleXPUStrategy:
    """Unit tests for SingleXPUStrategy class."""

    def test_strategy_name(self):
        """Test that the strategy name is correctly set."""
        assert SingleXPUStrategy.strategy_name == "xpu_single"


class TestXPUDDPStrategy:
    """Unit tests for XPUDDPStrategy class."""

    def test_strategy_name(self):
        """Test that the multi-XPU strategy name is correctly set."""
        assert XPUDDPStrategy.strategy_name == "xpu_ddp"

    def test_strategy_is_registered(self):
        """Test that the multi-XPU strategy class is registered in Lightning.

        Uses the registry's internal mapping instead of ``StrategyRegistry.get``, which
        would instantiate the strategy and fail on this runner if XPU is unavailable.
        """
        assert XPUDDPStrategy.strategy_name in StrategyRegistry
        assert StrategyRegistry[XPUDDPStrategy.strategy_name]["strategy"] is XPUDDPStrategy

    def test_uses_function_based_launcher(self):
        """Test queued jobs fork workers instead of relaunching the service script."""
        with patch("torch.xpu.is_available", return_value=True):
            strategy = XPUDDPStrategy()

        assert strategy._start_method == "fork"

    def test_raises_when_xpu_unavailable(self):
        """Test that instantiating without XPU devices raises MisconfigurationException."""
        with patch("torch.xpu.is_available", return_value=False), pytest.raises(MisconfigurationException):
            XPUDDPStrategy()

    @pytest.mark.skipif(not torch.xpu.is_available(), reason="requires XPU devices")
    def test_root_device_uses_parallel_devices(self):
        """Test that root_device follows parallel_devices/local_rank, not a bare rank->index mapping.

        Regression test: an earlier implementation hardcoded
        ``torch.device("xpu", self.local_rank)``, which silently trains on
        the wrong device whenever devices are non-contiguous (e.g. [2, 3]).
        """
        strategy = XPUDDPStrategy()
        strategy.parallel_devices = [torch.device("xpu", 2), torch.device("xpu", 3)]
        with patch.object(type(strategy), "local_rank", new=1):
            assert strategy.root_device == torch.device("xpu", 3)
