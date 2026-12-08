# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Training target contract shared by local and remote implementations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from exceptions import AllDevicesUnsupportedError
from training.job import MULTI_DEVICE_POLICIES

if TYPE_CHECKING:
    from schemas.job import TrainJobPayload


def require_multi_device_options(
    payload: TrainJobPayload,
    *,
    error_cls: type[AllDevicesUnsupportedError] = AllDevicesUnsupportedError,
) -> None:
    """Reject a multi-GPU job for a policy or option not yet verified under DDP.

    Raises:
        AllDevicesUnsupportedError: For a policy outside
            :data:`~training.job.MULTI_DEVICE_POLICIES`, or with SnapFlow,
            LoRA, or ``compile_model`` enabled.
    """
    if payload.policy.lower() not in MULTI_DEVICE_POLICIES:
        supported = ", ".join(sorted(MULTI_DEVICE_POLICIES))
        raise error_cls(
            f"Training on several GPUs is not available for {payload.policy!r} yet; it supports {supported}."
        )
    options = {
        "SnapFlow distillation": payload.snapflow_enabled,
        "LoRA": payload.lora_enabled,
        "model compilation": payload.compile_model,
    }
    if enabled := [name for name, is_enabled in options.items() if is_enabled]:
        raise error_cls(f"Training on several GPUs does not support {', '.join(enabled)} yet.")


@runtime_checkable
class TrainingTargetHandler(Protocol):
    """Validates and keys a job payload for one training execution target.

    `JobService.submit_train_job` calls `prepare` once, at submission time, to
    reject an invalid target selection and pin any target-specific fields
    (e.g. a resolved remote trainer URL) onto the payload. `TrainingJobHandler`
    calls `target_key` for every runnable job to derive the key that keeps two
    jobs on the same target (local execution or a configured remote trainer)
    from running concurrently.

    Each concrete handler is only ever invoked with the payload variant
    matching its target (`get_training_target_handler` routes on
    `payload.training_target`), so it narrows via `isinstance` internally
    before touching a target-specific field. The signature stays the full
    `TrainJobPayload` union so every handler is substitutable for this
    Protocol regardless of which variant it actually handles.
    """

    async def prepare(self, payload: TrainJobPayload) -> TrainJobPayload:
        """Validate `payload` for this target and return it, pinning target-specific fields."""
        ...

    @staticmethod
    def target_key(payload: TrainJobPayload) -> str:
        """Return the exclusive worker-scheduling key for a payload of this target."""
        ...
