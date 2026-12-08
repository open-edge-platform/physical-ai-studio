# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Remote training target: offloads to a configured direct or managed trainer."""

from __future__ import annotations

import asyncio

from botocore.exceptions import BotoCoreError, ClientError

from exceptions import InvalidResourceError, RemoteAllDevicesUnsupportedError, RemoteResumeUnsupportedError
from schemas.job import RemoteTrainJobPayload, TrainingTarget, TrainJobPayload
from schemas.remote_trainer import AwsBatchConnection, ModalConnection
from services.aws_auth_service import AwsAuthenticationRequiredError, get_credential_provider
from services.aws_batch import _make_session, aws_batch_trainer_url
from services.modal.training import modal_trainer_url, require_modal_loopback
from services.remote_trainer_service import RemoteTrainerService
from training.job import MULTI_DEVICE_POLICIES


class RemoteTrainingTargetHandler:
    """Validates and keys jobs that offload to a configured remote trainer."""

    def __init__(self, remote_trainer_service: RemoteTrainerService) -> None:
        self.remote_trainer_service = remote_trainer_service

    async def prepare(self, payload: TrainJobPayload) -> TrainJobPayload:
        """Resolve the configured trainer and pin its url/name onto the payload.

        Rejects resuming from a base model: the trainer protocol can receive a
        dataset but has no way to upload a base checkpoint.

        `get_training_target_handler` only ever routes a `RemoteTrainJobPayload`
        here (selected by `payload.training_target`), so this narrows via
        `isinstance` before touching `remote_trainer_id`.
        """
        if not isinstance(payload, RemoteTrainJobPayload):
            raise TypeError("RemoteTrainingTargetHandler.prepare requires a RemoteTrainJobPayload")
        if payload.base_model_id is not None:
            raise RemoteResumeUnsupportedError
        remote_trainer = await self.remote_trainer_service.get_remote_trainer(payload.remote_trainer_id)
        if isinstance(remote_trainer.connection, ModalConnection):
            require_modal_loopback()
        if payload.backend_options is not None and payload.backend_options.type != remote_trainer.connection_mode:
            raise InvalidResourceError("backend_options", "Training options must match the selected training target")
        is_batch = isinstance(remote_trainer.connection, AwsBatchConnection | ModalConnection)
        if payload.device is not None and payload.device.is_multi_device:
            await self._require_multi_device_support(payload, is_batch=is_batch)
        if isinstance(remote_trainer.connection, AwsBatchConnection):
            try:
                await asyncio.to_thread(_make_session, remote_trainer.connection)
            except (BotoCoreError, ClientError) as error:
                if issue := get_credential_provider(remote_trainer.connection).diagnose_error(error):
                    raise AwsAuthenticationRequiredError(issue) from error
                raise
        if remote_trainer.url is None and not is_batch:
            raise ValueError(f"Training on {remote_trainer.connection_mode.value} trainers is not available yet")
        catalog = await self.remote_trainer_service.get_policy_catalog(payload.remote_trainer_id)
        if payload.policy not in {policy.id for policy in catalog.available}:
            raise InvalidResourceError("policy", f"{payload.policy!r} is not available on the selected trainer")
        return payload.model_copy(
            update={
                "remote_trainer_url": (
                    aws_batch_trainer_url(remote_trainer.connection)
                    if isinstance(remote_trainer.connection, AwsBatchConnection)
                    else modal_trainer_url(remote_trainer.connection)
                    if isinstance(remote_trainer.connection, ModalConnection)
                    else str(remote_trainer.url)
                ),
                "remote_trainer_name": remote_trainer.name,
                "authentication_issue": None,
                "cancel_requested": False,
                **({"device": None} if is_batch else {}),
            }
        )

    @staticmethod
    def _require_multi_device_options(payload: RemoteTrainJobPayload) -> None:
        """Reject a multi-GPU job for a policy or option not yet verified under DDP.

        Raises:
            RemoteAllDevicesUnsupportedError: For a policy outside
                :data:`~training.job.MULTI_DEVICE_POLICIES`, or with SnapFlow,
                LoRA, or ``compile_model`` enabled.
        """
        if payload.policy.lower() not in MULTI_DEVICE_POLICIES:
            supported = ", ".join(sorted(MULTI_DEVICE_POLICIES))
            raise RemoteAllDevicesUnsupportedError(
                f"Training on several GPUs is not available for {payload.policy!r} yet; it supports {supported}."
            )
        options = {
            "SnapFlow distillation": payload.snapflow_enabled,
            "LoRA": payload.lora_enabled,
            "model compilation": payload.compile_model,
        }
        if enabled := [name for name, is_enabled in options.items() if is_enabled]:
            raise RemoteAllDevicesUnsupportedError(
                f"Training on several GPUs does not support {', '.join(enabled)} yet."
            )

    async def _require_multi_device_support(self, payload: RemoteTrainJobPayload, *, is_batch: bool) -> None:
        """Reject a multi-GPU job (``all_devices`` or ``indices``) the trainer cannot run, before it is queued.

        Raises:
            RemoteAllDevicesUnsupportedError: On AWS Batch or Modal (which drop
                the device and would train on one GPU), for a policy or option not
                verified under DDP (see :meth:`_require_multi_device_options`),
                when the trainer's image lacks the needed capability, when its
                health cannot be confirmed right now, or when it lacks the
                requested CUDA GPUs.
        """
        if is_batch:
            msg = "Training on several GPUs is not available on AWS Batch or Modal trainers."
            raise RemoteAllDevicesUnsupportedError(msg)
        self._require_multi_device_options(payload)
        indices = payload.device.indices if payload.device is not None else None
        label = "all GPUs" if indices is None else "chosen GPUs"
        capability = "all_devices" if indices is None else "device_indices"
        health = await self.remote_trainer_service.check_remote_trainer(payload.remote_trainer_id)
        if health.status not in {"healthy", "degraded"}:
            raise RemoteAllDevicesUnsupportedError(
                f"Can't confirm that this trainer supports training on {label} because it isn't ready."
            )
        if capability not in health.capabilities:
            raise RemoteAllDevicesUnsupportedError(
                f"This trainer's image doesn't support training on {label} yet; update the trainer image."
            )
        reported = {device.index for device in health.devices if device.type == "cuda"}
        if indices is None:
            if len(reported) < 2:
                raise RemoteAllDevicesUnsupportedError("This trainer doesn't have several CUDA GPUs.")
            return
        missing = [index for index in indices if index not in reported]
        if missing:
            raise RemoteAllDevicesUnsupportedError(
                f"This trainer has no CUDA GPU {', '.join(str(index) for index in missing)}."
            )

    @staticmethod
    def target_key(payload: TrainJobPayload) -> str:
        if not isinstance(payload, RemoteTrainJobPayload):
            raise TypeError("RemoteTrainingTargetHandler.target_key requires a RemoteTrainJobPayload")
        trainer_key = f"{TrainingTarget.REMOTE.value}:{payload.remote_trainer_id}"
        if payload.remote_trainer_url and payload.remote_trainer_url.startswith(("aws-batch://", "modal://")):
            return f"batch:{payload.remote_trainer_id}:{payload.policy}"
        # The bare trainer key conflicts with every device key on that trainer (see
        # `TrainingJobHandler.resource_is_busy`), so an all-device job takes the whole trainer.
        if payload.device is None or payload.device.all_devices:
            return trainer_key
        # Chosen GPUs list every index, e.g. `remote:<id>:cuda:0,2,3`; jobs on the same
        # trainer conflict when their index sets overlap (see `TrainingJobHandler.resource_is_busy`).
        if payload.device.indices is not None:
            return f"{trainer_key}:{payload.device.type}:{','.join(str(index) for index in payload.device.indices)}"
        return f"{trainer_key}:{payload.device.type}:{payload.device.index}"
