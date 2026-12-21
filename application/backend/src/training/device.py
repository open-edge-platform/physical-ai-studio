# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lightning accelerator/strategy resolution for training runs.

One preference order for every runner. Callers that used to reimplement this
(the studio backend and the standalone trainer service each had their own
version, which disagreed) resolve through here instead so a job trains on the
same device whether it runs in-process or on a remote trainer.

Distinct from :mod:`physicalai.devices`, which resolves ``torch.device``
objects for inference and tensor movement: this module answers the narrower
question of what to pass to :class:`physicalai.train.Trainer`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from physicalai.devices import SingleXPUStrategy

ACCELERATOR_PREFERENCE: tuple[str, ...] = ("xpu", "cuda", "mps", "cpu")
"""Auto-detection order. XPU first: this is the primary supported accelerator."""


def resolve_accelerator(device_type: str | None = None) -> str:
    """Return the Lightning accelerator string for a training run.

    Args:
        device_type: Explicit accelerator (e.g. ``"xpu"``, ``"cuda"``, ``"cpu"``).
            When None the best available accelerator is auto-detected following
            :data:`ACCELERATOR_PREFERENCE`.

    Returns:
        The accelerator name to pass to the trainer.

    Example:
        >>> resolve_accelerator("cpu")
        'cpu'
    """
    if device_type is not None:
        return device_type

    import torch

    if torch.xpu.is_available():
        return "xpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.mps.is_available():
        return "mps"
    return "cpu"


def resolve_strategy(
    device_type: str | None = None,
    device_index: int | list[int] | None = None,
) -> str | SingleXPUStrategy:
    """Return the Lightning strategy for a training run.

    XPU needs its own single-device strategy for one device, and DDP over the
    ``xccl`` backend once more than one device is requested; everything else
    is covered by ``"auto"``.

    Args:
        device_type: Explicit accelerator, or None to auto-detect.
        device_index: Zero-based device index, a list of indices for
            multi-device training, or None for a single auto-picked device.

    Returns:
        An indexed XPU strategy, ``"xpu_ddp"`` for multiple XPUs, or ``"auto"``
        for other accelerators.

    Example:
        >>> resolve_strategy("cpu")
        'auto'
        >>> resolve_strategy("xpu", [0, 1])
        'xpu_ddp'
    """
    if resolve_accelerator(device_type) != "xpu":
        return "auto"
    if isinstance(device_index, list) and len(device_index) > 1:
        return "xpu_ddp"

    from physicalai.devices import SingleXPUStrategy

    if isinstance(device_index, list):
        selected_index = device_index[0] if device_index else 0
    else:
        selected_index = device_index or 0
    # Lightning does not apply `devices` to a single-device strategy's root device.
    return SingleXPUStrategy(device=f"xpu:{selected_index}")


def resolve_devices(device_index: int | list[int] | None = None) -> list[int] | int:
    """Return the Lightning ``devices`` value for a training run.

    Args:
        device_index: Zero-based index of the accelerator to train on, a list
            of indices for multi-device training, or None to let Lightning
            pick one device.

    Returns:
        ``device_index`` as a single-element list when an int is given, the
        list as-is when already a list, otherwise ``1``.

    Example:
        >>> resolve_devices(2)
        [2]
        >>> resolve_devices([0, 1])
        [0, 1]
        >>> resolve_devices()
        1
    """
    if isinstance(device_index, list):
        return device_index
    return [device_index] if device_index is not None else 1
