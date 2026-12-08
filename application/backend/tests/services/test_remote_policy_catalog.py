"""Policy discovery uses the selected trainer's environment, not Studio's."""

from importlib import metadata
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from exceptions import InvalidResourceError, RemoteAllDevicesUnsupportedError
from schemas.hardware import DeviceInfo
from schemas.job import RemoteTrainJobPayload, TrainingDevice
from schemas.remote_trainer import DirectConnection, ModalConnection, RemoteTrainer, RemoteTrainerHealth
from services.remote_trainer_service import RemoteTrainerService
from services.training_targets.remote import RemoteTrainingTargetHandler
from trainer.main import app as trainer_app
from training.policy_catalog import AvailablePolicy, PolicyCatalog


@pytest.mark.asyncio
async def test_remote_catalog_and_submission_do_not_depend_on_local_policy_extras(monkeypatch) -> None:
    trainer_id = uuid4()
    service = RemoteTrainerService.__new__(RemoteTrainerService)
    service.get_remote_trainer = AsyncMock(
        return_value=RemoteTrainer(id=trainer_id, name="gpu", connection=DirectConnection(url="https://trainer.test"))
    )
    catalog = PolicyCatalog(
        available=[AvailablePolicy(id="pi05", name="Pi0.5", description="remote", min_vram=None)],
        backends={"pi05": ["torch"]},
    )
    original_client = httpx.AsyncClient

    def client(*args, **kwargs):
        return original_client(
            *args,
            **kwargs,
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json=catalog.model_dump())),
        )

    monkeypatch.setattr("services.remote_trainer_service.httpx.AsyncClient", client)
    assert (await service.get_policy_catalog(trainer_id)).available[0].id == "pi05"


@pytest.mark.asyncio
async def test_unreachable_remote_catalog_fails_closed(monkeypatch) -> None:
    trainer_id = uuid4()
    service = RemoteTrainerService.__new__(RemoteTrainerService)
    service.get_remote_trainer = AsyncMock(
        return_value=RemoteTrainer(id=trainer_id, name="gpu", connection=DirectConnection(url="https://trainer.test"))
    )
    original_client = httpx.AsyncClient

    def client(*args, **kwargs):
        return original_client(
            *args,
            **kwargs,
            transport=httpx.MockTransport(lambda request: httpx.Response(404)),
        )

    monkeypatch.setattr("services.remote_trainer_service.httpx.AsyncClient", client)
    with pytest.raises(InvalidResourceError, match="Cannot verify"):
        await service.get_policy_catalog(trainer_id)


@pytest.mark.asyncio
async def test_remote_submission_rechecks_policy_before_saving() -> None:
    trainer_id = uuid4()
    service = AsyncMock()
    service.get_remote_trainer.return_value = RemoteTrainer(
        id=trainer_id, name="gpu", connection=DirectConnection(url="https://trainer.test")
    )
    service.get_policy_catalog.return_value = PolicyCatalog(available=[], backends={})
    payload = RemoteTrainJobPayload(
        remote_trainer_id=trainer_id, project_id=uuid4(), dataset_id=uuid4(), policy="pi05", model_name="model"
    )
    with pytest.raises(InvalidResourceError, match="not available"):
        await RemoteTrainingTargetHandler(service).prepare(payload)


def _health(*, status: str = "healthy", capabilities: list[str], cuda: int = 2) -> RemoteTrainerHealth:
    return RemoteTrainerHealth(
        remote_trainer_id=uuid4(),
        status=status,
        checked_at="2026-11-16T09:00:00Z",
        devices=[DeviceInfo(type="cuda", name="RTX 3090", index=i) for i in range(cuda)],
        capabilities=capabilities,
    )


def _all_gpus_submission(health: RemoteTrainerHealth) -> tuple[AsyncMock, RemoteTrainJobPayload]:
    service = AsyncMock()
    service.get_remote_trainer.return_value = RemoteTrainer(
        id=health.remote_trainer_id, name="gpu", connection=DirectConnection(url="https://trainer.test")
    )
    service.get_policy_catalog.return_value = PolicyCatalog(
        available=[AvailablePolicy(id="act", name="ACT", description="", min_vram=None)], backends={}
    )
    service.check_remote_trainer.return_value = health
    payload = RemoteTrainJobPayload(
        remote_trainer_id=health.remote_trainer_id,
        project_id=uuid4(),
        dataset_id=uuid4(),
        policy="act",
        model_name="model",
        device=TrainingDevice(type="cuda", all_devices=True),
    )
    return service, payload


@pytest.mark.asyncio
async def test_all_gpus_is_accepted_by_a_trainer_that_supports_it() -> None:
    service, payload = _all_gpus_submission(_health(capabilities=["all_devices"]))

    prepared = await RemoteTrainingTargetHandler(service).prepare(payload)

    assert prepared.device.all_devices is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "capabilities", "cuda", "reason"),
    [
        ("healthy", [], 2, "update the trainer image"),
        ("starting", ["all_devices"], 2, "isn't ready"),
        ("unreachable", [], 0, "isn't ready"),
        ("healthy", ["all_devices"], 1, "several CUDA GPUs"),
    ],
)
async def test_all_gpus_is_rejected_before_queueing_when_the_trainer_cannot_run_it(
    status: str, capabilities: list[str], cuda: int, reason: str
) -> None:
    """Rejected at submission, the dialog shows why instead of the job failing on the trainer later."""
    service, payload = _all_gpus_submission(_health(status=status, capabilities=capabilities, cuda=cuda))

    with pytest.raises(RemoteAllDevicesUnsupportedError, match=reason):
        await RemoteTrainingTargetHandler(service).prepare(payload)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "device",
    [TrainingDevice(type="cuda", all_devices=True), TrainingDevice(type="cuda", indices=[0, 1])],
)
async def test_multi_gpu_is_rejected_on_modal(device: TrainingDevice) -> None:
    """Modal runs each job on the GPU chosen for it, so it would silently train on one."""
    service, payload = _all_gpus_submission(_health(capabilities=["all_devices", "device_indices"]))
    payload.device = device
    service.get_remote_trainer.return_value = RemoteTrainer(
        id=payload.remote_trainer_id, name="modal", connection=ModalConnection()
    )

    with (
        patch("services.training_targets.remote.require_modal_loopback"),
        pytest.raises(RemoteAllDevicesUnsupportedError, match="AWS Batch or Modal"),
    ):
        await RemoteTrainingTargetHandler(service).prepare(payload)
    service.check_remote_trainer.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "device",
    [TrainingDevice(type="cuda", all_devices=True), TrainingDevice(type="cuda", indices=[0, 1])],
)
@pytest.mark.parametrize(
    ("update", "reason"),
    [
        ({"policy": "pi05"}, "not available for 'pi05'"),
        ({"policy": "smolvla", "snapflow_enabled": True}, "SnapFlow distillation"),
        ({"compile_model": True}, "model compilation"),
    ],
)
async def test_multi_gpu_is_rejected_for_policies_and_options_not_verified_under_ddp(
    device: TrainingDevice, update: dict[str, object], reason: str
) -> None:
    service, payload = _all_gpus_submission(_health(capabilities=["all_devices", "device_indices"]))
    payload = RemoteTrainJobPayload.model_validate({**payload.model_dump(), "device": device.model_dump(), **update})

    with pytest.raises(RemoteAllDevicesUnsupportedError, match=reason):
        await RemoteTrainingTargetHandler(service).prepare(payload)
    service.check_remote_trainer.assert_not_called()


@pytest.mark.asyncio
async def test_smolvla_trains_on_all_gpus() -> None:
    service, payload = _all_gpus_submission(_health(capabilities=["all_devices"]))
    payload = payload.model_copy(update={"policy": "smolvla"})
    service.get_policy_catalog.return_value.available.append(
        AvailablePolicy(id="smolvla", name="SmolVLA", description="", min_vram=None)
    )

    prepared = await RemoteTrainingTargetHandler(service).prepare(payload)

    assert prepared.device.all_devices is True


@pytest.mark.asyncio
async def test_chosen_gpus_are_accepted_by_a_trainer_that_reports_them() -> None:
    service, payload = _all_gpus_submission(_health(capabilities=["all_devices", "device_indices"], cuda=4))
    payload.device = TrainingDevice(type="cuda", indices=[1, 3])

    prepared = await RemoteTrainingTargetHandler(service).prepare(payload)

    assert prepared.device.indices == [1, 3]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "capabilities", "cuda", "reason"),
    [
        ("healthy", ["all_devices"], 4, "update the trainer image"),
        ("starting", ["device_indices"], 4, "isn't ready"),
        ("healthy", ["device_indices"], 3, "no CUDA GPU 3"),
    ],
)
async def test_chosen_gpus_are_rejected_before_queueing_when_the_trainer_cannot_run_them(
    status: str, capabilities: list[str], cuda: int, reason: str
) -> None:
    service, payload = _all_gpus_submission(_health(status=status, capabilities=capabilities, cuda=cuda))
    payload.device = TrainingDevice(type="cuda", indices=[1, 3])

    with pytest.raises(RemoteAllDevicesUnsupportedError, match=reason):
        await RemoteTrainingTargetHandler(service).prepare(payload)


def test_trainer_reports_its_own_policy_extras(monkeypatch) -> None:
    installed_version = metadata.version

    def version(name: str) -> str:
        if name == "sentencepiece":
            raise metadata.PackageNotFoundError(name)
        return installed_version(name)

    monkeypatch.setattr("training.policy_catalog.metadata.version", version)
    response = TestClient(trainer_app).get("/policies")
    assert response.status_code == 200
    ids = {policy["id"] for policy in response.json()["available"]}
    assert "act" in ids
    assert "pi05" not in ids


def test_trainer_rejects_missing_policy_extra(monkeypatch) -> None:
    monkeypatch.setattr("training.policy_catalog.missing_policy_dependencies", lambda name: ["sentencepiece"])
    with patch("training.policy_catalog.available_policy_classes", return_value={}):
        response = TestClient(trainer_app).post("/jobs", json={"spec": {"policy": "pi05"}})
    assert response.status_code == 422
    assert "sentencepiece" in response.json()["detail"]


def test_trainer_rejects_policy_that_cannot_be_imported() -> None:
    with (
        patch("physicalai.policies.list_physicalai_policies", return_value=["act"]),
        patch("physicalai.policies.get_physicalai_policy_class", side_effect=ImportError("missing dependency")),
    ):
        client = TestClient(trainer_app)
        assert client.get("/policies").json()["available"] == []
        response = client.post("/jobs", json={"spec": {"policy": "act"}})
    assert response.status_code == 422
    assert "unavailable" in response.json()["detail"]


def test_trainer_rejects_unknown_policy_before_queueing() -> None:
    response = TestClient(trainer_app).post("/jobs", json={"spec": {"policy": "unknown"}})
    assert response.status_code == 422
    assert "unavailable" in response.json()["detail"]


def test_trainer_rejects_discovered_policy_not_supported_by_studio() -> None:
    with (
        patch("physicalai.policies.list_physicalai_policies", return_value=["cosmos3"]),
        patch("physicalai.policies.get_physicalai_policy_class") as load_policy,
    ):
        client = TestClient(trainer_app)
        assert client.get("/policies").json()["available"] == []
        response = client.post("/jobs", json={"spec": {"policy": "cosmos3"}})

    assert response.status_code == 422
    assert "unavailable" in response.json()["detail"]
    load_policy.assert_not_called()
