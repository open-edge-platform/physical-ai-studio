"""Unit tests for ModelService."""

import importlib.util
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
    def test_get_checkpoints_lists_and_parses_filenames_ignoring_symlinks(self, tmp_path) -> None:
        model = _make_model()
        model.path = str(tmp_path)
        ckpts = tmp_path / "checkpoints"
        ckpts.mkdir()
        (ckpts / "pct-50-epoch-3-step-150.ckpt").write_bytes(b"a" * 10)
        (ckpts / "epoch-2-step-100.ckpt").write_bytes(b"b" * 20)
        (ckpts / "step-200-epoch-4.ckpt").write_bytes(b"c" * 30)
        (ckpts / "notes.txt").write_text("ignored")
        (ckpts / "link.ckpt").symlink_to(ckpts / "epoch-2-step-100.ckpt")

        result = ModelService.get_checkpoints(model)

        assert [(item.filename, item.label, item.step, item.epoch, item.percentage) for item in result] == [
            ("epoch-2-step-100.ckpt", "Epoch 2 (step 100)", 100, 2, None),
            ("pct-50-epoch-3-step-150.ckpt", "50% (epoch 3, step 150)", 150, 3, 50),
            ("step-200-epoch-4.ckpt", "Step 200 (epoch 4)", 200, 4, None),
        ]

    @pytest.mark.anyio
    async def test_promote_checkpoint_creates_standalone_model_without_sharing_snapshot_or_job(
        self, tmp_path, monkeypatch
    ) -> None:
        from exceptions import InvalidResourceError

        source_dir = tmp_path / "models" / "source"
        (source_dir / "checkpoints").mkdir(parents=True)
        (source_dir / "checkpoints" / "pct-50-epoch-3-step-150.ckpt").write_bytes(b"weights")
        (source_dir / "version_0").mkdir()
        (source_dir / "version_0" / "hparams.yaml").write_text("lr: 0.001\n")

        source = _make_model(snapshot_id=uuid4())
        source.path = str(source_dir)
        source.train_job_id = uuid4()
        source.properties = {"lora_enabled": True, "snapflow_enabled": True}

        service = ModelService(AsyncMock())
        service.repo = MagicMock()
        service.repo.get_by_id = AsyncMock(return_value=source)
        service.repo.save = AsyncMock(side_effect=lambda m: m)

        monkeypatch.setattr("services.model_service.get_settings", lambda: MagicMock(models_dir=tmp_path / "models"))

        promoted = await service.promote_checkpoint(source.id, "pct-50-epoch-3-step-150.ckpt")

        assert promoted.id != source.id
        assert promoted.name == "test-model (50% (epoch 3, step 150))"
        assert promoted.parent_model_id == source.id
        assert promoted.snapshot_id is None
        assert promoted.train_job_id is None
        assert promoted.properties["lora_enabled"] is True
        assert promoted.properties["snapflow_enabled"] is False
        assert promoted.properties["source_checkpoint"] == "pct-50-epoch-3-step-150.ckpt"
        assert (tmp_path / "models" / str(promoted.id) / "model.ckpt").read_bytes() == b"weights"
        assert (tmp_path / "models" / str(promoted.id) / "version_0" / "hparams.yaml").is_file()

        with pytest.raises(InvalidResourceError):
            await service.promote_checkpoint(source.id, "../model.ckpt")

    @pytest.mark.anyio
    async def test_promote_checkpoint_truncates_metrics_and_skips_blank_steps(self, tmp_path, monkeypatch) -> None:
        source_dir = tmp_path / "models" / "source"
        (source_dir / "checkpoints").mkdir(parents=True)
        (source_dir / "checkpoints" / "pct-50-epoch-3-step-150.ckpt").write_bytes(b"weights")
        (source_dir / "version_0").mkdir()
        (source_dir / "version_0" / "metrics.csv").write_text(
            "epoch,step,train/loss,val/loss\n"
            "0,0,2.5,\n"
            "1,100,1.5,\n"
            "2,150,1.0,\n"
            "2,150,,0.9\n"
            "2,,0.8,\n"
            "3,200,0.5,\n"
            "4,300,0.2,\n"
        )

        source = _make_model()
        source.path = str(source_dir)
        service = ModelService(AsyncMock())
        service.repo = MagicMock()
        service.repo.get_by_id = AsyncMock(return_value=source)
        service.repo.save = AsyncMock(side_effect=lambda m: m)
        monkeypatch.setattr("services.model_service.get_settings", lambda: MagicMock(models_dir=tmp_path / "models"))

        promoted = await service.promote_checkpoint(source.id, "pct-50-epoch-3-step-150.ckpt")

        metrics_path = tmp_path / "models" / str(promoted.id) / "version_0" / "metrics.csv"
        assert metrics_path.read_text().splitlines() == [
            "epoch,step,train/loss,val/loss",
            "0,0,2.5,",
            "1,100,1.5,",
            "2,150,1.0,",
            "2,150,,0.9",
        ]

    @pytest.mark.anyio
    async def test_promote_checkpoint_omits_metrics_when_step_is_unknown(self, tmp_path, monkeypatch) -> None:
        source_dir = tmp_path / "models" / "source"
        (source_dir / "checkpoints").mkdir(parents=True)
        (source_dir / "checkpoints" / "custom.ckpt").write_bytes(b"weights")
        (source_dir / "version_0").mkdir()
        (source_dir / "version_0" / "hparams.yaml").write_text("lr: 0.001\n")
        (source_dir / "version_0" / "metrics.csv").write_text("epoch,step,train/loss\n0,10,1.0\n")

        source = _make_model()
        source.path = str(source_dir)
        service = ModelService(AsyncMock())
        service.repo = MagicMock()
        service.repo.get_by_id = AsyncMock(return_value=source)
        service.repo.save = AsyncMock(side_effect=lambda m: m)
        monkeypatch.setattr("services.model_service.get_settings", lambda: MagicMock(models_dir=tmp_path / "models"))

        promoted = await service.promote_checkpoint(source.id, "custom.ckpt")

        promoted_dir = tmp_path / "models" / str(promoted.id)
        assert (promoted_dir / "model.ckpt").read_bytes() == b"weights"
        assert (promoted_dir / "version_0" / "hparams.yaml").is_file()
        assert not (promoted_dir / "version_0" / "metrics.csv").exists()

    @pytest.mark.anyio
    async def test_promote_checkpoint_offloads_copy_and_cleans_up_on_cancellation(self, tmp_path, monkeypatch) -> None:
        import asyncio
        import threading

        import services.model_service as model_service_module

        source_dir = tmp_path / "models" / "source"
        (source_dir / "checkpoints").mkdir(parents=True)
        (source_dir / "checkpoints" / "step-10-epoch-1.ckpt").write_bytes(b"weights")

        source = _make_model()
        source.path = str(source_dir)
        service = ModelService(AsyncMock())
        service.repo = MagicMock()
        service.repo.get_by_id = AsyncMock(return_value=source)
        monkeypatch.setattr("services.model_service.get_settings", lambda: MagicMock(models_dir=tmp_path / "models"))

        # Verify file copies execute on a worker thread and cleanup runs when repo.save is cancelled.
        loop_thread = threading.get_ident()
        copy_threads: list[int] = []
        original_copy = model_service_module._copy_promoted_files

        def _recording_copy(*args, **kwargs):
            copy_threads.append(threading.get_ident())
            return original_copy(*args, **kwargs)

        monkeypatch.setattr(model_service_module, "_copy_promoted_files", _recording_copy)
        service.repo.save = AsyncMock(side_effect=asyncio.CancelledError)

        with pytest.raises(asyncio.CancelledError):
            await service.promote_checkpoint(source.id, "step-10-epoch-1.ckpt")

        assert copy_threads == [copy_threads[0]]
        assert copy_threads[0] != loop_thread
        assert [p.name for p in (tmp_path / "models").iterdir()] == ["source"]

        # Verify cancelling mid-copy aborts the worker thread and cleans up target_dir.
        loop = asyncio.get_running_loop()
        copy_started = asyncio.Event()
        worker_done = asyncio.Event()
        original_chunk_copy = model_service_module._copy_file_cancellable

        def _blocking_copy(src, dst, cancel_event):
            loop.call_soon_threadsafe(copy_started.set)
            assert cancel_event.wait(timeout=5.0)
            original_chunk_copy(src, dst, cancel_event)

        def _notifying_copy(*args, **kwargs):
            try:
                return original_copy(*args, **kwargs)
            finally:
                loop.call_soon_threadsafe(worker_done.set)

        monkeypatch.setattr(model_service_module, "_copy_promoted_files", _notifying_copy)
        monkeypatch.setattr(model_service_module, "_copy_file_cancellable", _blocking_copy)
        service.repo.save = AsyncMock(side_effect=lambda m: m)

        task = asyncio.create_task(service.promote_checkpoint(source.id, "step-10-epoch-1.ckpt"))
        await asyncio.wait_for(copy_started.wait(), timeout=5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        await asyncio.wait_for(worker_done.wait(), timeout=5.0)
        assert [p.name for p in (tmp_path / "models").iterdir()] == ["source"]

    @pytest.mark.anyio
    async def test_delete_checkpoint_removes_file_and_prunes_empty_directory(self, tmp_path) -> None:
        from exceptions import ResourceNotFoundError

        ckpts = tmp_path / "checkpoints"
        ckpts.mkdir()
        (ckpts / "epoch-2-step-100.ckpt").write_bytes(b"weights")

        source = _make_model()
        source.path = str(tmp_path)

        service = ModelService(AsyncMock())
        service.repo = MagicMock()
        service.repo.get_by_id = AsyncMock(return_value=source)

        await service.delete_checkpoint(source.id, "epoch-2-step-100.ckpt")

        assert not ckpts.exists()
        with pytest.raises(ResourceNotFoundError):
            await service.delete_checkpoint(source.id, "epoch-2-step-100.ckpt")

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
