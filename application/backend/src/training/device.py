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


MULTI_DEVICE_STRATEGY = "ddp_find_unused_parameters_true"
"""Lightning strategy for a run on every device (``all_devices``).

DDP with unused-parameter detection: some *trainable* parameters receive no
gradient in a given step (e.g. SmolVLA's or Pi0.5's ``target_time_mlp_*`` outside
the SnapFlow phase), and plain DDP fails on the first such step. Frozen
parameters (``requires_grad=False``) are not the reason: DDP skips them
already, so freezing more does not remove the need for detection. Named
explicitly because the library only infers it from an explicit device count,
and an all-device run asks for ``devices=-1``.
"""


def resolve_strategy(
    device_type: str | None = None, device_index: int | None = None, *, all_devices: bool = False
) -> str | SingleXPUStrategy:
    """Return the Lightning strategy for a training run.

    XPU needs its own single-device strategy, a run on every device needs
    :data:`MULTI_DEVICE_STRATEGY`, and everything else is covered by ``"auto"``.

    Args:
        device_type: Explicit accelerator, or None to auto-detect.
        device_index: Zero-based XPU index, or None to use XPU 0.
        all_devices: Whether the run trains on every visible device.

    Returns:
        :data:`MULTI_DEVICE_STRATEGY` for a run on every device, an indexed XPU
        strategy, or ``"auto"`` for other accelerators.

    Example:
        >>> resolve_strategy("cpu")
        'auto'
        >>> resolve_strategy("cuda", all_devices=True)
        'ddp_find_unused_parameters_true'
    """
    if all_devices:
        return MULTI_DEVICE_STRATEGY
    if resolve_accelerator(device_type) != "xpu":
        return "auto"

    from physicalai.devices import SingleXPUStrategy

    # Lightning does not apply `devices` to a single-device strategy's root device.
    return SingleXPUStrategy(device=f"xpu:{device_index or 0}")


def resolve_devices(device_index: int | None = None, *, all_devices: bool = False) -> list[int] | int:
    """Return the Lightning ``devices`` value for a training run.

    Args:
        device_index: Zero-based index of the accelerator to train on, or None
            to let Lightning pick one device.
        all_devices: Train on every visible device. Takes precedence over
            ``device_index``.

    Returns:
        ``-1`` (every visible device) when ``all_devices`` is set,
        ``[device_index]`` when an index is given, otherwise ``1``.

    Example:
        >>> resolve_devices(2)
        [2]
        >>> resolve_devices()
        1
        >>> resolve_devices(all_devices=True)
        -1
    """
    if all_devices:
        return -1
    return [device_index] if device_index is not None else 1
