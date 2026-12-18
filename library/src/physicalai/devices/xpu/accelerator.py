# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lightning accelerator for XPU device."""

from __future__ import annotations

from contextlib import suppress
from typing import Any

import torch
from lightning.pytorch.accelerators import AcceleratorRegistry
from lightning.pytorch.accelerators.accelerator import Accelerator


class XPUAccelerator(Accelerator):
    """Support for a XPU, optimized for large-scale machine learning."""

    accelerator_name = "xpu"

    @property
    def name(self) -> str:
        """The name of the accelerator."""
        return self.accelerator_name

    def setup_device(self, device: torch.device) -> None:  # noqa: PLR6301
        """Set up the XPU device for computation.

        This method configures the specified XPU device to be used for torch operations.
        It validates that the provided device is of type 'xpu' and then sets it as the
        active device.

        Args:
            device (torch.device): The torch device to set up. Must be of type 'xpu'.

        Raises:
            RuntimeError: If the provided device type is not 'xpu'.

        Example:
            >>> accelerator = XPUAccelerator()
            >>> device = torch.device('xpu:0')
            >>> accelerator.setup_device(device)
        """
        if device.type != "xpu":
            msg = f"Device should be xpu, got {device} instead"
            raise RuntimeError(msg)

        torch.xpu.set_device(device)

    @staticmethod
    def parse_devices(devices: int | str | list | torch.device) -> list:
        """Parse device specification into a list of devices.

        This function normalizes different device specification formats into a consistent
        list format for use with PyTorch device management.

        Args:
            devices (int | str | list | torch.device): Device specification that can be:
                - An integer or numeric string representing the number of devices
                  (e.g., 4 or "4" to use indices [0, 1, 2, 3])
                - A string representing a single device (e.g., 'xpu:0')
                - A list of device specifications or indices
                - A torch.device object

        Returns:
            list: A list containing the device specification(s). If input is already a list,
                it is returned as-is. Otherwise, the input is wrapped in a list.

        Raises:
            ValueError: If an integer device count is less than 1 or exceeds the available devices.
        """
        device_count: int | None = None
        if isinstance(devices, str):
            with suppress(ValueError):
                device_count = int(devices)
        elif isinstance(devices, int):
            device_count = devices
        if device_count is not None:
            if device_count < 1:
                msg = "XPU device count must be at least 1"
                raise ValueError(msg)
            devices = list(range(device_count))

        parsed_devices = devices if isinstance(devices, list) else [devices]
        XPUAccelerator._validate_device_indices(parsed_devices)
        return parsed_devices

    @staticmethod
    def _validate_device_indices(devices: list[int | str | torch.device]) -> None:
        """Validate normalized XPU indices when the runtime can report availability.

        Raises:
            ValueError: If an index is outside the available XPU range.
        """
        if not torch.xpu.is_available():
            return

        available = torch.xpu.device_count()
        for device in devices:
            if isinstance(device, torch.device):
                index = device.index if device.index is not None else 0
            elif isinstance(device, str):
                parsed = torch.device(device)
                index = parsed.index if parsed.index is not None else 0
            else:
                index = device
            if index < 0 or index >= available:
                msg = f"XPU device index {index} is out of range; {available} device(s) available"
                raise ValueError(msg)

    @staticmethod
    def get_parallel_devices(devices: list[int | str | torch.device]) -> list[torch.device]:
        """Convert device specifications to a list of XPU torch devices.

        Args:
            devices (list): A list of device indices, device strings (e.g. "xpu:0"), or
                ``torch.device`` objects, as produced by :meth:`parse_devices`.

        Returns:
            list[torch.device]: A list of torch.device objects configured for XPU with the specified indices.
        """
        parallel_devices: list[torch.device] = []
        for device in devices:
            if isinstance(device, torch.device):
                index = device.index if device.index is not None else 0
                parallel_devices.append(torch.device("xpu", index))
            elif isinstance(device, str):
                parsed = torch.device(device)
                index = parsed.index if parsed.index is not None else 0
                parallel_devices.append(torch.device("xpu", index))
            else:
                parallel_devices.append(torch.device("xpu", device))
        return parallel_devices

    @staticmethod
    def auto_device_count() -> int:
        """Returns number of XPU devices available."""
        return torch.xpu.device_count()

    @staticmethod
    def is_available() -> bool:
        """Check if XPU (Intel GPU) acceleration is available on the system.

        Returns:
            bool: True if XPU devices are available and can be used for computation,
                  False otherwise.
        """
        return torch.xpu.is_available()

    def get_device_stats(self, device: str | torch.device) -> dict[str, Any]:  # noqa: PLR6301
        """Return XPU memory statistics for a device."""
        allocated = torch.xpu.memory_allocated(device)
        reserved = torch.xpu.memory_reserved(device)
        max_allocated = torch.xpu.max_memory_allocated(device)
        max_reserved = torch.xpu.max_memory_reserved(device)
        total_memory = torch.xpu.get_device_properties(device).total_memory

        def to_mb(value: float) -> float:
            return float(value) / (1024.0 * 1024.0)

        def to_pct(value: float) -> float:
            return 0.0 if total_memory <= 0 else float(value) / float(total_memory) * 100.0

        return {
            "memory_allocated_mb": to_mb(allocated),
            "memory_reserved_mb": to_mb(reserved),
            "max_memory_allocated_mb": to_mb(max_allocated),
            "max_memory_reserved_mb": to_mb(max_reserved),
            "memory_allocated_pct": to_pct(allocated),
            "memory_reserved_pct": to_pct(reserved),
            "max_memory_allocated_pct": to_pct(max_allocated),
            "max_memory_reserved_pct": to_pct(max_reserved),
        }

    def teardown(self) -> None:
        """Clean up any state created by the accelerator."""


AcceleratorRegistry.register(
    XPUAccelerator.accelerator_name,
    XPUAccelerator,
    override=True,
    description="Accelerator supporting Intel XPU devices.",
)
