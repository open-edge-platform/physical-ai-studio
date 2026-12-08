# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for LocalTrainingTargetHandler validation, including local multi-GPU (DDP)."""

from __future__ import annotations

from unittest.mock import patch
from uuid import uuid4

import pytest

from exceptions import AllDevicesUnsupportedError, UnsupportedDeviceError
from schemas.hardware import DeviceInfo, DeviceType
from schemas.job import LocalTrainJobPayload, TrainingDevice
from services.training_targets.local import LocalTrainingTargetHandler

LOCAL_TARGET = "services.training_targets.local"


def _cuda_devices(count: int) -> list[DeviceInfo]:
    return [
        DeviceInfo(type=DeviceType.CPU, name="CPU", memory=None, index=None),
        *[
            DeviceInfo(type=DeviceType.CUDA, name=f"RTX 3090 #{i}", memory=24_000_000_000, index=i)
            for i in range(count)
        ],
    ]


def _payload(**overrides) -> LocalTrainJobPayload:
    return LocalTrainJobPayload.model_validate(
        {
            "project_id": uuid4(),
            "dataset_id": uuid4(),
            "policy": "act",
            "model_name": "model",
            "device": TrainingDevice(type=DeviceType.CUDA, all_devices=True),
        }
        | overrides
    )


@pytest.mark.anyio
@pytest.mark.parametrize("policy", ["act", "smolvla"])
@pytest.mark.parametrize(
    "device",
    [
        TrainingDevice(type=DeviceType.CUDA, all_devices=True),
        TrainingDevice(type=DeviceType.CUDA, indices=[0, 2]),
    ],
)
async def test_multi_device_is_accepted_with_matching_cuda_gpus(policy: str, device: TrainingDevice) -> None:
    payload = _payload(policy=policy, device=device)
    with (
        patch(f"{LOCAL_TARGET}.SystemService.get_training_devices", return_value=_cuda_devices(3)),
        patch(f"{LOCAL_TARGET}.available_policy_classes", return_value={"act": object, "smolvla": object}),
    ):
        prepared = await LocalTrainingTargetHandler().prepare(payload)

    assert prepared.device is not None
    assert prepared.device.is_multi_device is True


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"policy": "pi05"}, "not available for 'pi05'"),
        ({"policy": "smolvla", "snapflow_enabled": True}, "SnapFlow distillation"),
        ({"policy": "act", "lora_enabled": True}, "LoRA"),
        ({"compile_model": True}, "model compilation"),
    ],
)
async def test_multi_device_rejects_unverified_policies_and_options(overrides: dict, reason: str) -> None:
    for device in (
        TrainingDevice(type=DeviceType.CUDA, all_devices=True),
        TrainingDevice(type=DeviceType.CUDA, indices=[0, 1]),
    ):
        payload = _payload(device=device, **overrides)
        with (
            patch(f"{LOCAL_TARGET}.SystemService.get_training_devices", return_value=_cuda_devices(2)),
            patch(
                f"{LOCAL_TARGET}.available_policy_classes",
                return_value={"act": object, "smolvla": object, "pi05": object},
            ),
            pytest.raises(AllDevicesUnsupportedError, match=reason),
        ):
            await LocalTrainingTargetHandler().prepare(payload)


@pytest.mark.anyio
async def test_all_devices_rejects_single_cuda_gpu() -> None:
    payload = _payload()
    with (
        patch(f"{LOCAL_TARGET}.SystemService.get_training_devices", return_value=_cuda_devices(1)),
        patch(f"{LOCAL_TARGET}.available_policy_classes", return_value={"act": object}),
        pytest.raises(AllDevicesUnsupportedError, match="several CUDA GPUs"),
    ):
        await LocalTrainingTargetHandler().prepare(payload)


@pytest.mark.anyio
async def test_indices_rejects_missing_cuda_gpu() -> None:
    payload = _payload(device=TrainingDevice(type=DeviceType.CUDA, indices=[0, 3]))
    with (
        patch(f"{LOCAL_TARGET}.SystemService.get_training_devices", return_value=_cuda_devices(2)),
        patch(f"{LOCAL_TARGET}.available_policy_classes", return_value={"act": object}),
        pytest.raises(AllDevicesUnsupportedError, match="no CUDA GPU 3"),
    ):
        await LocalTrainingTargetHandler().prepare(payload)


@pytest.mark.anyio
async def test_multi_device_rejects_machine_without_cuda() -> None:
    payload = _payload()
    with (
        patch(f"{LOCAL_TARGET}.SystemService.get_training_devices", return_value=_cuda_devices(0)),
        patch(f"{LOCAL_TARGET}.available_policy_classes", return_value={"act": object}),
        pytest.raises(UnsupportedDeviceError),
    ):
        await LocalTrainingTargetHandler().prepare(payload)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "device",
    [
        TrainingDevice(type=DeviceType.CUDA, all_devices=True),
        TrainingDevice(type=DeviceType.CUDA, indices=[0, 1]),
    ],
)
async def test_multi_device_rejects_retraining_from_base_model(device: TrainingDevice) -> None:
    payload = _payload(base_model_id=uuid4(), device=device)
    with (
        patch(f"{LOCAL_TARGET}.SystemService.get_training_devices", return_value=_cuda_devices(2)),
        patch(f"{LOCAL_TARGET}.available_policy_classes", return_value={"act": object}),
        pytest.raises(AllDevicesUnsupportedError, match="Continuing training from an existing model"),
    ):
        await LocalTrainingTargetHandler().prepare(payload)


@pytest.mark.anyio
async def test_single_gpu_retraining_remains_allowed() -> None:
    payload = _payload(
        base_model_id=uuid4(),
        device=TrainingDevice(type=DeviceType.CUDA, index=0, all_devices=False),
    )
    with (
        patch(f"{LOCAL_TARGET}.SystemService.get_training_devices", return_value=_cuda_devices(2)),
        patch(f"{LOCAL_TARGET}.available_policy_classes", return_value={"act": object}),
    ):
        prepared = await LocalTrainingTargetHandler().prepare(payload)

    assert prepared.base_model_id is not None
