"""Unit tests for ModelService."""

import importlib.util
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
import yaml
from lightning.pytorch.core.saving import save_hparams_to_yaml

from schemas.model import Model
from services.model_service import ModelService


def _make_model(snapshot_id=None) -> Model:
    return Model.model_validate(
        {
            "id": str(uuid4()),
            "name": "test-model",
            "policy": "act",
            "path": "/tmp/test-model",
            "project_id": str(uuid4()),
            "dataset_id": str(uuid4()),
            "snapshot_id": str(snapshot_id) if snapshot_id else None,
            "properties": {},
        }
    )


def test_get_hparams_returns_none_when_missing(tmp_path) -> None:
    model = _make_model()
    model.path = str(tmp_path)

    assert ModelService.get_hparams(model) is None


def test_omegaconf_is_installed() -> None:
    """Guard against `omegaconf` silently disappearing from the dependency tree.

    `omegaconf` is only pulled in transitively (via `lightning`, itself
    pulled in through `physicalai-train`/`lerobot`) — it is not pinned
    directly in this project's `pyproject.toml`. If it stops resolving,
    Lightning's `save_hparams_to_yaml` silently falls back to writing
    `hparams.yaml` with unsafe `!!python/tuple` tags for tuple-valued
    hparams (see `test_get_hparams_raises_on_python_tuple_tag`), which then
    crashes `GET /api/models/{model_id}`.

    Unlike the other tests here, which only *simulate* the missing
    dependency via `use_omegaconf=False`, this test asserts the real,
    installed state of the environment and fails immediately, with a clear
    message pointing at the root cause, if `omegaconf` is ever actually
    missing.
    """
    assert importlib.util.find_spec("omegaconf") is not None, (
        "omegaconf is not installed. hparams.yaml writes will silently use "
        "the unsafe YAML dumper, emitting `!!python/tuple` tags that "
        "ModelService.get_hparams cannot parse. Ensure `omegaconf` remains "
        "a resolved dependency."
    )


def test_get_hparams_raises_on_python_tuple_tag(tmp_path) -> None:
    """Regression test for a hparams.yaml written without the omegaconf dependency.

    The reported traceback (``yaml.constructor.ConstructorError: could not
    determine a constructor for the tag 'tag:yaml.org,2002:python/tuple'``)
    happens on the *write* side. Lightning's ``save_hparams_to_yaml`` only
    avoids the unsafe ``!!python/tuple`` tag when ``omegaconf`` is installed:
    it uses ``OmegaConf`` to convert tuple-valued hparams (e.g.
    ``chunk_size: (384, 384)``) to plain lists before dumping. When
    ``omegaconf`` is missing from the training environment, Lightning falls
    back to plain ``yaml.dump``, which tags tuples as ``!!python/tuple``.
    ``ModelService.get_hparams`` correctly uses ``yaml.safe_load``, which
    cannot and should not construct that tag, so it surfaces the malformed
    file as a ``ConstructorError`` instead of silently mis-parsing it.
    """
    model = _make_model()
    model.path = str(tmp_path)
    version_dir = tmp_path / "version_0"
    version_dir.mkdir(parents=True)
    hparams_path = version_dir / "hparams.yaml"

    # `use_omegaconf=False` simulates a training environment where the
    # `omegaconf` dependency is missing/unavailable, reproducing exactly how
    # the malformed hparams.yaml gets written in production.
    save_hparams_to_yaml(
        str(hparams_path),
        {"chunk_size": (384, 384), "learning_rate": 0.0001},
        use_omegaconf=False,
    )
    assert "!!python/tuple" in hparams_path.read_text()

    with pytest.raises(yaml.constructor.ConstructorError):
        ModelService.get_hparams(model)


def test_get_hparams_parses_hparams_written_with_omegaconf(tmp_path) -> None:
    """Healthy-path counterpart: with omegaconf present, no unsafe tag is written.

    When ``omegaconf`` is available (the expected/healthy environment),
    Lightning converts tuple-valued hparams to plain lists via
    ``OmegaConf.save`` instead of falling back to ``yaml.dump``, so no
    ``!!python/tuple`` tag is emitted and ``get_hparams`` parses cleanly.
    """
    model = _make_model()
    model.path = str(tmp_path)
    version_dir = tmp_path / "version_0"
    version_dir.mkdir(parents=True)
    hparams_path = version_dir / "hparams.yaml"

    save_hparams_to_yaml(
        str(hparams_path),
        {"chunk_size": (384, 384), "learning_rate": 0.0001},
    )
    assert "python/tuple" not in hparams_path.read_text()

    hparams = ModelService.get_hparams(model)

    assert hparams == {"chunk_size": [384, 384], "learning_rate": 0.0001}


def test_get_backend_details_reports_incomplete_backend(tmp_path) -> None:
    model = _make_model()
    model.path = str(tmp_path)
    backend_dir = tmp_path / "exports" / "torch"
    backend_dir.mkdir(parents=True)
    details = ModelService.get_backend_details(model)
    assert len(details) == 1
    assert details[0].type == "torch"
    assert details[0].file_count == 0
    assert details[0].variants == []


@pytest.mark.anyio
async def test_delete_model_deletes_snapshot_when_snapshot_id_set() -> None:
    """When model.snapshot_id is set, delete_model should also delete the snapshot row."""
    snapshot_id = uuid4()
    model = _make_model(snapshot_id=snapshot_id)

    mock_model_repo = AsyncMock()
    mock_snapshot_repo = AsyncMock()

    mock_session = AsyncMock()

    with (
        patch("services.model_service.ModelRepository", return_value=mock_model_repo),
        patch("services.model_service.SnapshotRepository", return_value=mock_snapshot_repo),
        patch("services.model_service.shutil.rmtree"),
    ):
        mock_session.execute.return_value = MagicMock(__iter__=lambda _: iter([]))
        await ModelService(mock_session).delete_model(model)

    mock_model_repo.delete_by_id.assert_awaited_once_with(model.id)
    mock_snapshot_repo.delete_by_id.assert_awaited_once_with(model.snapshot_id)


@pytest.mark.anyio
async def test_delete_model_skips_snapshot_delete_when_no_snapshot_id() -> None:
    """When model.snapshot_id is None, snapshot repo delete should NOT be called."""
    model = _make_model(snapshot_id=None)

    mock_model_repo = AsyncMock()
    mock_snapshot_repo = AsyncMock()

    mock_session = AsyncMock()

    with (
        patch("services.model_service.ModelRepository", return_value=mock_model_repo),
        patch("services.model_service.SnapshotRepository", return_value=mock_snapshot_repo),
        patch("services.model_service.shutil.rmtree"),
    ):
        mock_session.execute.return_value = MagicMock(__iter__=lambda _: iter([]))
        await ModelService(mock_session).delete_model(model)

    mock_model_repo.delete_by_id.assert_awaited_once_with(model.id)
    mock_snapshot_repo.delete_by_id.assert_not_awaited()


def _make_train_job(**payload_overrides):
    from schemas.job import LocalTrainJobPayload, TrainingTarget
    from schemas.job import TrainJob as TrainJobSchema

    payload_kwargs = {
        "project_id": uuid4(),
        "dataset_id": uuid4(),
        "policy": "pi05",
        "model_name": "test-model",
        "training_target": TrainingTarget.LOCAL,
        **payload_overrides,
    }
    return TrainJobSchema(
        id=uuid4(),
        project_id=payload_kwargs["project_id"],
        payload=LocalTrainJobPayload(**payload_kwargs),
    )


def test_get_training_summary_omits_lora_fields_when_disabled() -> None:
    train_job = _make_train_job(lora_enabled=False)

    summary = ModelService.get_training_summary(train_job)

    assert summary is not None
    assert summary.lora_enabled is False
    assert (summary.lora_rank, summary.lora_alpha, summary.lora_dropout, summary.lora_use_dora) == (
        None,
        None,
        None,
        None,
    )


def test_get_training_summary_carries_lora_fields_when_enabled() -> None:
    train_job = _make_train_job(lora_enabled=True, lora_rank=16, lora_alpha=32, lora_dropout=0.1, lora_use_dora=True)

    summary = ModelService.get_training_summary(train_job)

    assert summary is not None
    assert summary.lora_enabled is True
    assert (summary.lora_rank, summary.lora_alpha, summary.lora_dropout, summary.lora_use_dora) == (
        16,
        32,
        0.1,
        True,
    )


class TestSnapFlowFlag:
    """`snapflow_enabled` tells the models list which checkpoints are distilled.

    It reads out of the untyped `properties` bag so surfacing it needed no
    migration, but it is exposed as a typed field so the UI does not have to
    reach into that bag to render a badge.
    """

    def test_a_model_without_the_property_is_not_distilled(self) -> None:
        assert _make_model().snapflow_enabled is False

    def test_the_property_drives_the_flag(self) -> None:
        model = _make_model()
        model.properties = {"snapflow_enabled": True}

        assert model.snapflow_enabled is True

    def test_the_flag_is_serialized_for_clients(self) -> None:
        model = _make_model()
        model.properties = {"snapflow_enabled": True}

        assert model.model_dump()["snapflow_enabled"] is True


class TestMilestoneCheckpoints:
    @staticmethod
    def _write_export(checkpoint_dir: Path, backend: str = "openvino") -> None:
        import json

        export_dir = checkpoint_dir / "exports" / backend
        export_dir.mkdir(parents=True)
        artifact = "model.xml" if backend == "openvino" else "model.pt"
        (export_dir / artifact).write_bytes(b"artifact")
        if backend == "openvino":
            (export_dir / "model.bin").write_bytes(b"weights")
        (export_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "format": "policy_package",
                    "version": "1.0",
                    "policy": {"name": "act"},
                    "model": {"artifacts": {backend: artifact}},
                }
            ),
            encoding="utf-8",
        )

    @staticmethod
    def _write_manifest(model_dir: Path) -> None:
        from datetime import UTC, datetime

        from training.manifest import TrainingCheckpointEntry, TrainingManifest, write_training_manifest

        now = datetime.now(UTC)
        write_training_manifest(
            model_dir,
            TrainingManifest(
                default_checkpoint_id="final",
                checkpoints=[
                    TrainingCheckpointEntry(
                        id="pct-50-epoch-3-step-150",
                        label="50% (epoch 3, step 150)",
                        kind="milestone",
                        epoch=3,
                        step=150,
                        percentage=50,
                        created_at=now,
                    ),
                    TrainingCheckpointEntry(
                        id="epoch-2-step-100",
                        label="Epoch 2 (step 100)",
                        kind="milestone",
                        epoch=2,
                        step=100,
                        created_at=now,
                    ),
                    TrainingCheckpointEntry(
                        id="final",
                        label="Final (epoch 6, step 300)",
                        kind="final",
                        epoch=6,
                        step=300,
                        created_at=now,
                    ),
                ],
            ),
        )

    def test_get_checkpoints_reads_manifest_and_per_checkpoint_exports(self, tmp_path) -> None:
        self._write_manifest(tmp_path)
        for checkpoint_id, payload in [
            ("epoch-2-step-100", b"b" * 20),
            ("pct-50-epoch-3-step-150", b"a" * 10),
            ("final", b"c" * 30),
        ]:
            ckpt_dir = tmp_path / "checkpoints" / checkpoint_id
            ckpt_dir.mkdir(parents=True)
            (ckpt_dir / "model.ckpt").write_bytes(payload)

        self._write_export(tmp_path / "checkpoints" / "final", "openvino")
        self._write_export(tmp_path / "checkpoints" / "pct-50-epoch-3-step-150", "torch")

        model = _make_model()
        model.path = str(tmp_path)

        with (
            patch.object(Path, "read_bytes", autospec=True, side_effect=Path.read_bytes) as reads,
            patch("training.policy_catalog.missing_policy_dependencies", return_value=[]) as dependencies,
        ):
            result = ModelService.get_checkpoints(model)
        assert sum(call.args[0].name == "training-manifest.json" for call in reads.call_args_list) == 1
        dependencies.assert_called_once_with(model.policy)

        assert [(item.id, item.is_default, item.size_bytes, [e.type for e in item.exports]) for item in result] == [
            ("epoch-2-step-100", False, 20, []),
            ("pct-50-epoch-3-step-150", False, 10, ["torch"]),
            ("final", True, 30, ["openvino"]),
        ]
        assert model.available_backends == ["openvino"]
        assert ModelService.resolve_export(model, "torch", checkpoint_id="pct-50-epoch-3-step-150") == (
            tmp_path / "checkpoints" / "pct-50-epoch-3-step-150" / "exports" / "torch"
        )

    def test_relative_model_root_offers_exports(self, tmp_path, monkeypatch) -> None:
        from schemas.job import ExportBackend

        monkeypatch.chdir(tmp_path)
        root = Path("storage/models/act")
        self._write_manifest(root)
        weights = root / "checkpoints/final/model.ckpt"
        weights.parent.mkdir(parents=True)
        weights.touch()
        model = _make_model()
        model.path = str(root)
        with patch.object(ModelService, "_supported_backends", return_value=[ExportBackend.TORCH]):
            assert [action.backend for action in ModelService.get_export_actions(model)] == ["torch"]

    def test_legacy_root_layout_has_no_manifest_checkpoints_and_resolves_root_exports(self, tmp_path) -> None:
        (tmp_path / "model.ckpt").write_bytes(b"weights")
        self._write_export(tmp_path, "openvino")
        model = _make_model()
        model.path = str(tmp_path)

        assert ModelService.get_checkpoints(model) == []
        assert model.available_backends == ["openvino"]
        assert ModelService.resolve_export(model, "openvino") == tmp_path / "exports" / "openvino"

    @pytest.mark.anyio
    async def test_delete_checkpoint_removes_directory_and_updates_manifest_while_protecting_default(
        self, tmp_path
    ) -> None:
        from exceptions import InvalidResourceError
        from training.manifest import load_training_manifest

        self._write_manifest(tmp_path)
        for checkpoint_id in ("epoch-2-step-100", "pct-50-epoch-3-step-150", "final"):
            ckpt_dir = tmp_path / "checkpoints" / checkpoint_id
            ckpt_dir.mkdir(parents=True)
            (ckpt_dir / "model.ckpt").write_bytes(b"weights")
        self._write_export(tmp_path / "checkpoints" / "epoch-2-step-100", "openvino")

        source = _make_model()
        source.path = str(tmp_path)

        session = AsyncMock()
        session.execute = AsyncMock(return_value=[])
        service = ModelService(session)
        service.repo = MagicMock()
        service.repo.get_by_id = AsyncMock(return_value=source)

        await service.delete_checkpoint(source.id, "epoch-2-step-100")

        assert not (tmp_path / "checkpoints" / "epoch-2-step-100").exists()
        assert (tmp_path / "checkpoints" / "final" / "model.ckpt").is_file()
        manifest = load_training_manifest(tmp_path)
        assert manifest is not None
        assert [entry.id for entry in manifest.checkpoints] == ["pct-50-epoch-3-step-150", "final"]

        with pytest.raises(InvalidResourceError, match="Cannot delete the default checkpoint"):
            await service.delete_checkpoint(source.id, "final")

        with pytest.raises(InvalidResourceError):
            await service.delete_checkpoint(source.id, "../final")

    @pytest.mark.anyio
    async def test_delete_export_targets_requested_checkpoint_only(self, tmp_path) -> None:
        self._write_manifest(tmp_path)
        for checkpoint_id in ("pct-50-epoch-3-step-150", "final"):
            ckpt_dir = tmp_path / "checkpoints" / checkpoint_id
            ckpt_dir.mkdir(parents=True)
            (ckpt_dir / "model.ckpt").write_bytes(b"weights")
            self._write_export(ckpt_dir, "openvino")

        source = _make_model()
        source.path = str(tmp_path)

        session = AsyncMock()
        session.execute = AsyncMock(return_value=[])
        service = ModelService(session)
        service.repo = MagicMock()
        service.repo.get_by_id = AsyncMock(return_value=source)

        await service.delete_export(source.id, "openvino", "original", checkpoint_id="pct-50-epoch-3-step-150")

        assert not (tmp_path / "checkpoints" / "pct-50-epoch-3-step-150" / "exports" / "openvino").exists()
        assert (tmp_path / "checkpoints" / "final" / "exports" / "openvino" / "manifest.json").is_file()

    def test_get_training_summary_includes_extra_checkpoints_only_when_non_empty(self) -> None:
        empty_summary = ModelService.get_training_summary(_make_train_job())
        assert empty_summary is not None
        assert empty_summary.extra_checkpoints is None

        configured_summary = ModelService.get_training_summary(
            _make_train_job(extra_checkpoints={"percentages": [50, 75], "epochs": [2], "steps": []})
        )
        assert configured_summary is not None
        assert configured_summary.extra_checkpoints is not None
        assert configured_summary.extra_checkpoints.percentages == [50, 75]
        assert configured_summary.extra_checkpoints.epochs == [2]
