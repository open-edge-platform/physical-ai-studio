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


MULTI_DEVICE_STRATEGY = "ddp"
"""Default Lightning strategy for a run on several devices (``all_devices`` or ``device_indices``).

Named explicitly because the library only infers DDP from an explicit device
count, and a multi-device run asks for ``devices=-1``.
"""

MULTI_DEVICE_UNUSED_PARAMS_STRATEGY = "ddp_find_unused_parameters_true"
"""Lightning strategy for multi-device runs with unused trainable parameters.

Some policies keep *trainable* parameters that receive no gradient in a given
step (e.g. SmolVLA's or Pi0.5's ``target_time_mlp_*`` outside the SnapFlow
phase), and plain DDP fails on the first such step. Frozen parameters
(``requires_grad=False``) are skipped by DDP already, so freezing more does not
remove the need for detection; policies without unused trainable parameters
(like ACT) stay on :data:`MULTI_DEVICE_STRATEGY` to avoid the detection
overhead.
"""


def resolve_strategy(
    device_type: str | None = None,
    device_index: int | None = None,
    *,
    multi_device: bool = False,
    find_unused_parameters: bool = False,
) -> str | SingleXPUStrategy:
    """Return the Lightning strategy for a training run.

    XPU needs its own single-device strategy, a run on several devices needs DDP
    (:data:`MULTI_DEVICE_STRATEGY`, or :data:`MULTI_DEVICE_UNUSED_PARAMS_STRATEGY`
    when ``find_unused_parameters`` is set), and everything else is covered by
    ``"auto"``.

    Args:
        device_type: Explicit accelerator, or None to auto-detect.
        device_index: Zero-based XPU index, or None to use XPU 0.
        multi_device: Whether the run trains with DDP on every visible device.
        find_unused_parameters: Whether DDP should enable unused-parameter
            detection (ignored unless ``multi_device`` is True).

    Returns:
        A DDP strategy for a multi-device run, an indexed XPU strategy, or
        ``"auto"`` for other accelerators.

    Example:
        >>> resolve_strategy("cpu")
        'auto'
        >>> resolve_strategy("cuda", multi_device=True)
        'ddp'
        >>> resolve_strategy("cuda", multi_device=True, find_unused_parameters=True)
        'ddp_find_unused_parameters_true'
    """
    if multi_device:
        return MULTI_DEVICE_UNUSED_PARAMS_STRATEGY if find_unused_parameters else MULTI_DEVICE_STRATEGY
    if resolve_accelerator(device_type) != "xpu":
        return "auto"

    from physicalai.devices import SingleXPUStrategy

    # Lightning does not apply `devices` to a single-device strategy's root device.
    return SingleXPUStrategy(device=f"xpu:{device_index or 0}")


def resolve_devices(device_index: int | None = None, *, multi_device: bool = False) -> list[int] | int:
    """Return the Lightning ``devices`` value for a training run.

    A multi-device run trains on every *visible* device: for a chosen subset
    (``device_indices``), the launcher sets ``CUDA_VISIBLE_DEVICES`` so only
    those devices are visible (see :func:`trainer.devices.visible_devices_for`).

    Args:
        device_index: Zero-based index of the accelerator to train on, or None
            to let Lightning pick one device.
        multi_device: Train on every visible device. Takes precedence over
            ``device_index``.

    Returns:
        ``-1`` (every visible device) when ``multi_device`` is set,
        ``[device_index]`` when an index is given, otherwise ``1``.

    Example:
        >>> resolve_devices(2)
        [2]
        >>> resolve_devices()
        1
        >>> resolve_devices(multi_device=True)
        -1
    """
    if multi_device:
        return -1
    return [device_index] if device_index is not None else 1
