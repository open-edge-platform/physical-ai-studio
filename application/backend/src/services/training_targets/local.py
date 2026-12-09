# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Local training target: runs on the Studio host (single device in-process or multi-GPU via torchrun)."""

from __future__ import annotations

from exceptions import AllDevicesUnsupportedError, InvalidResourceError, UnsupportedDeviceError
from schemas.hardware import DeviceType
from schemas.job import TrainingTarget, TrainJobPayload
from services.system_service import SystemService
from services.training_targets.base import require_multi_device_options
from training.policy_catalog import available_policy_classes


class LocalTrainingTargetHandler:
    """Validates and keys jobs that train on the local machine."""

    async def prepare(self, payload: TrainJobPayload) -> TrainJobPayload:
        """Reject unsupported local devices, policies, and multi-device combinations before saving a job."""
        if payload.device is not None and not SystemService.is_device_supported_for_training(payload.device.type):
            raise UnsupportedDeviceError(
                device_type=payload.device.type,
                supported=SystemService.supported_training_device_types(),
            )
        if payload.policy not in available_policy_classes():
            raise InvalidResourceError("policy", f"{payload.policy!r} is not available on this machine")
        if payload.device is not None and payload.device.is_multi_device:
            self._require_multi_device_support(payload)
        return payload

    @staticmethod
    def _require_multi_device_support(payload: TrainJobPayload) -> None:
        """Reject a local multi-GPU job (``all_devices`` or ``indices``) the host or DDP path cannot run."""
        if payload.base_model_id is not None:
            raise AllDevicesUnsupportedError(
                "Continuing training from an existing model is not supported on several GPUs yet."
            )
        require_multi_device_options(payload)
        reported = {
            device.index
            for device in SystemService.get_training_devices()
            if device.type == DeviceType.CUDA and device.index is not None
        }
        indices = payload.device.indices if payload.device is not None else None
        if indices is None:
            if len(reported) < 2:
                raise AllDevicesUnsupportedError("This machine doesn't have several CUDA GPUs.")
            return
        missing = [index for index in indices if index not in reported]
        if missing:
            raise AllDevicesUnsupportedError(
                f"This machine has no CUDA GPU {', '.join(str(index) for index in missing)}."
            )

    @staticmethod
    def target_key(payload: TrainJobPayload) -> str:  # noqa: ARG004 - shared key, no per-job fields
        return TrainingTarget.LOCAL.value
