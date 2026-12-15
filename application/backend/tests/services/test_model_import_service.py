import io
import json
import zipfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from cli.hf.inspection import inspect_local_model
from exceptions import InvalidArchiveError
from schemas.dataset import Dataset
from schemas.job import TrainJob
from services.model_import_service import ModelImportService

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def project_id():
    return uuid4()


@pytest.fixture
def dataset_id():
    return uuid4()


@pytest.fixture
def settings(tmp_path):
    return SimpleNamespace(
        models_dir=tmp_path / "models",
        data_import_max_uncompressed_bytes=10 * 1024 * 1024,
        data_import_min_free_bytes=0,
    )


@pytest.fixture
def dataset(dataset_id, project_id, tmp_path):
    return Dataset.model_validate(
        {
            "id": str(dataset_id),
            "name": "dataset",
            "path": str(tmp_path / "dataset"),
            "default_task": "task",
            "project_id": str(project_id),
            "environment_id": str(uuid4()),
        }
    )


@pytest.fixture
def job(project_id, dataset_id):
    return TrainJob.model_validate(
        {
            "id": str(uuid4()),
            "project_id": str(project_id),
            "type": "training",
            "status": "completed",
            "payload": {
                "training_target": "local",
                "project_id": str(project_id),
                "dataset_id": str(dataset_id),
                "policy": "act",
                "model_name": "imported",
            },
        }
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_manifest(policy: str = "act", artifact: str = "act.pt", backend: str = "torch") -> dict:
    return {
        "policy": {"name": policy, "source": {"class_path": f"physicalai.policies.{policy}.policy"}},
        "model": {"artifacts": {backend: artifact}},
        "format": "policy_package",
        "version": "1.0",
    }


def _base_files(policy: str = "act", artifact: str = "act.pt") -> dict[str, str]:
    """Minimal valid model files."""
    return {
        "model.ckpt": "checkpoint",
        "exports/torch/manifest.json": json.dumps(_make_manifest(policy, artifact)),
        f"exports/torch/{artifact}": "weights",
    }


def _make_zip(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buf.getvalue()


def _create_model_directory(base_path: Path, files: dict[str, str]) -> Path:
    model_dir = base_path / "source_model"
    for name, content in files.items():
        file_path = model_dir / name
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content)
    return model_dir


@contextmanager
def _mock_services(settings, dataset, job=None):
    """Context manager for common service mocks."""
    get_dataset = AsyncMock(return_value=dataset)
    persist_import = AsyncMock(side_effect=lambda _job, model: model)
    with (
        patch("services.model_import_service.get_settings", return_value=settings),
        patch(
            "services.model_import_service.asyncio.to_thread",
            AsyncMock(side_effect=lambda fn, *a, **k: fn(*a, **k)),
        ),
    ):
        yield ModelImportService(get_dataset=get_dataset, persist_import=persist_import)


# ---------------------------------------------------------------------------
# Directory import tests
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_import_model_directory_success(tmp_path, project_id, dataset_id, settings, dataset, job):
    source_dir = _create_model_directory(tmp_path, _base_files())

    with _mock_services(settings, dataset, job) as service:
        model = await service.import_model_directory(
            source_dir=source_dir,
            project_id=project_id,
            dataset_id=dataset_id,
            model_name="imported",
        )

    assert model.project_id == project_id
    assert model.policy == "act"
    assert Path(model.path).is_dir()
    assert source_dir.exists()  # Default is copy, not move


@pytest.mark.anyio
@pytest.mark.parametrize("exports_only", [False, True])
async def test_import_retained_variant_after_original_removal(
    tmp_path, project_id, dataset_id, settings, dataset, exports_only
):
    prefix = "" if exports_only else "exports/"
    files = {
        f"{prefix}openvino/variants/int8/manifest.json": json.dumps(_make_manifest("act", "act.xml", "openvino")),
        f"{prefix}openvino/variants/int8/act.xml": "graph",
        f"{prefix}openvino/variants/int8/act.bin": "weights",
    }
    if not exports_only:
        files["model.ckpt"] = "checkpoint"
    source_dir = _create_model_directory(tmp_path, files)
    with _mock_services(settings, dataset) as service:
        model = await service.import_model_directory(
            source_dir=source_dir, project_id=project_id, dataset_id=dataset_id, model_name="retained variant"
        )
    assert model.policy == "act"
    assert model.available_backends == ["openvino"]
    assert (Path(model.path) / "exports/openvino/variants/int8/act.bin").read_text() == "weights"


@pytest.mark.anyio
async def test_import_model_directory_move_removes_source(tmp_path, project_id, dataset_id, settings, dataset, job):
    source_dir = _create_model_directory(tmp_path, _base_files())

    with _mock_services(settings, dataset, job) as service:
        model = await service.import_model_directory(
            source_dir=source_dir,
            project_id=project_id,
            dataset_id=dataset_id,
            model_name="imported",
            move=True,
        )

    assert Path(model.path).is_dir()
    assert not source_dir.exists()


@pytest.mark.anyio
async def test_import_model_directory_accepts_openvino_export_without_logger_files(
    tmp_path, project_id, dataset_id, settings, dataset, job
):
    source_dir = _create_model_directory(
        tmp_path,
        {
            "model.ckpt": "checkpoint",
            "exports/openvino/manifest.json": json.dumps(_make_manifest("pi05", "pi05.xml", "openvino")),
            "exports/openvino/pi05.xml": "model",
        },
    )

    with _mock_services(settings, dataset, job) as service:
        model = await service.import_model_directory(
            source_dir=source_dir,
            project_id=project_id,
            dataset_id=dataset_id,
            model_name="imported",
        )

    assert model.policy == "pi05"
    assert Path(model.path, "exports/openvino/pi05.xml").is_file()


@pytest.mark.anyio
async def test_import_model_directory_accepts_exports_directory_without_checkpoint(
    tmp_path, project_id, dataset_id, settings, dataset, job
):
    source_dir = _create_model_directory(
        tmp_path,
        {
            "openvino/manifest.json": json.dumps(_make_manifest("pi05", "pi05.xml", "openvino")),
            "openvino/pi05.xml": "model",
        },
    )

    with _mock_services(settings, dataset, job) as service:
        model = await service.import_model_directory(
            source_dir=source_dir,
            project_id=project_id,
            dataset_id=dataset_id,
            model_name="export-only",
        )

    assert model.policy == "pi05"
    assert Path(model.path, "exports/openvino/pi05.xml").is_file()


@pytest.mark.anyio
async def test_import_model_directory_rejects_nonexistent(tmp_path, project_id, dataset_id):
    service = ModelImportService(get_dataset=AsyncMock(), persist_import=AsyncMock())
    with pytest.raises(InvalidArchiveError, match="does not exist"):
        await service.import_model_directory(
            source_dir=tmp_path / "nonexistent",
            project_id=project_id,
            dataset_id=dataset_id,
            model_name="imported",
        )


@pytest.mark.anyio
@pytest.mark.parametrize("artifact", [r"..\..\..\outside.pt", r"nested\act.pt", "C:/outside.pt", "C:outside.pt"])
@pytest.mark.parametrize("exports_only", [False, True])
async def test_import_model_directory_rejects_windows_artifact_paths(
    tmp_path, project_id, dataset_id, settings, dataset, artifact, exports_only
):
    files = _base_files()
    files["exports/torch/manifest.json"] = json.dumps(_make_manifest(artifact=artifact))
    if exports_only:
        files = {name.removeprefix("exports/"): content for name, content in files.items() if name != "model.ckpt"}
    source_dir = _create_model_directory(tmp_path, files)
    with _mock_services(settings, dataset) as service, pytest.raises(InvalidArchiveError, match="unsafe"):
        await service.import_model_directory(
            source_dir=source_dir,
            project_id=project_id,
            dataset_id=dataset_id,
            model_name="imported",
        )
    assert source_dir.exists()
    assert not settings.models_dir.exists()


@pytest.mark.anyio
async def test_import_model_directory_cleans_up_on_failure(tmp_path, project_id, dataset_id, settings, dataset):
    source_dir = _create_model_directory(tmp_path, _base_files())

    get_dataset = AsyncMock(return_value=dataset)
    persist_import = AsyncMock(side_effect=RuntimeError("fail"))
    with (
        patch("services.model_import_service.get_settings", return_value=settings),
        patch(
            "services.model_import_service.asyncio.to_thread", AsyncMock(side_effect=lambda fn, *a, **k: fn(*a, **k))
        ),
        pytest.raises(RuntimeError, match="fail"),
    ):
        await ModelImportService(get_dataset=get_dataset, persist_import=persist_import).import_model_directory(
            source_dir=source_dir,
            project_id=project_id,
            dataset_id=dataset_id,
            model_name="imported",
        )

    assert not settings.models_dir.exists() or not any(settings.models_dir.iterdir())


@pytest.mark.anyio
@pytest.mark.parametrize("policy_name", ["act", "smolvla", "pi05", "rldx1", "molmoact2", "xr0"])
async def test_import_model_directory_accepts_supported_policies(
    tmp_path, project_id, dataset_id, settings, dataset, job, policy_name
):
    """Archives exported for any selectable policy must import."""
    source_dir = _create_model_directory(tmp_path, _base_files(policy=policy_name, artifact=f"{policy_name}.pt"))

    with _mock_services(settings, dataset, job) as service:
        model = await service.import_model_directory(
            source_dir=source_dir,
            project_id=project_id,
            dataset_id=dataset_id,
            model_name="imported",
        )

    assert model.policy == policy_name


@pytest.mark.anyio
async def test_import_model_directory_rejects_unknown_policy(tmp_path, project_id, dataset_id, settings, dataset, job):
    source_dir = _create_model_directory(tmp_path, _base_files(policy="unknown", artifact="unknown.pt"))

    with _mock_services(settings, dataset, job) as service, pytest.raises(InvalidArchiveError, match="unsupported"):
        await service.import_model_directory(
            source_dir=source_dir,
            project_id=project_id,
            dataset_id=dataset_id,
            model_name="imported",
        )


def _checkpoint_files(export_id: str) -> dict[str, str]:
    entries = [{"id": name, "label": name, "created_at": "2026-04-01T12:00:00Z"} for name in ("final", "pct-50")]
    return {
        "training-manifest.json": json.dumps({"default_checkpoint_id": "final", "checkpoints": entries}),
        "checkpoints/final/model.ckpt": "weights",
        "checkpoints/pct-50/model.ckpt": "intermediate",
        **{f"checkpoints/{export_id}/{name}": content for name, content in _base_files().items()},
    }


@pytest.mark.anyio
@pytest.mark.parametrize("export_id", ["final", "pct-50"])
async def test_import_model_directory_accepts_checkpoint_oriented_layout(
    tmp_path, project_id, dataset_id, settings, dataset, job, export_id
):
    source_dir = _create_model_directory(tmp_path, _checkpoint_files(export_id))
    inspection = inspect_local_model(source_dir)
    assert inspection.importable, inspection.errors
    assert f"checkpoints/{export_id}/exports/torch/act.pt" in inspection.files

    with _mock_services(settings, dataset, job) as service:
        model = await service.import_model_directory(
            source_dir=source_dir,
            project_id=project_id,
            dataset_id=dataset_id,
            model_name="imported",
        )

    assert model.policy == "act"
    assert model.available_backends == (["torch"] if export_id == "final" else [])
    assert (model.export_packages(export_id)["torch", "original"] / "act.pt").read_text() == "weights"
    assert inspect_local_model(Path(model.path)).importable


@pytest.mark.anyio
async def test_checkpoint_exports_must_agree_on_policy(tmp_path, project_id, dataset_id, settings, dataset, job):
    files = _checkpoint_files("final")
    files.update({f"checkpoints/pct-50/{name}": data for name, data in _base_files("pi05").items()})
    source_dir = _create_model_directory(tmp_path, files)
    assert not inspect_local_model(source_dir).importable
    with (
        _mock_services(settings, dataset, job) as service,
        pytest.raises(InvalidArchiveError, match="consistent policy"),
    ):
        await service.import_model_directory(
            source_dir=source_dir, project_id=project_id, dataset_id=dataset_id, model_name="mixed"
        )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "bad_manifest",
    [
        "{not valid json",
        json.dumps({"schema_version": 1, "default_checkpoint_id": "final", "checkpoints": []}),
    ],
)
async def test_import_model_directory_rejects_invalid_training_manifest(
    tmp_path, project_id, dataset_id, settings, dataset, job, bad_manifest
):
    manifest = json.dumps(
        {
            "format": "policy_package",
            "version": "1.0",
            "policy": {"name": "act"},
            "model": {"artifacts": {"torch": "model.pt"}},
        }
    )
    source_dir = _create_model_directory(
        tmp_path,
        {
            "training-manifest.json": bad_manifest,
            "checkpoints/final/model.ckpt": "weights",
            "checkpoints/final/exports/torch/manifest.json": manifest,
            "checkpoints/final/exports/torch/model.pt": "pt-bytes",
        },
    )

    with (
        _mock_services(settings, dataset, job) as service,
        pytest.raises(InvalidArchiveError, match=r"Invalid 'training-manifest\.json'"),
    ):
        await service.import_model_directory(
            source_dir=source_dir,
            project_id=project_id,
            dataset_id=dataset_id,
            model_name="imported",
        )
