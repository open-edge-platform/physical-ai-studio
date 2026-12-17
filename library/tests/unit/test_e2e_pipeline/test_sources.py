# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint source path, pin, and fail-closed tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from httpx import RequestError

from tests.e2e_pipeline.config import HubSourceConfig, LocalSourceConfig, TrainSourceConfig
from tests.e2e_pipeline.sources import resolve_source

_REVISION = "b" * 40


def test_local_directory_is_copied_and_overrides_only_staged_config(tmp_path: Path) -> None:
    base = tmp_path / "suite"
    source = base / "checkpoint"
    source.mkdir(parents=True)
    config = source / "config.json"
    config.write_text('{"type":"act","chunk_size":8}', encoding="utf-8")
    weights = source / "model.safetensors"
    weights.write_bytes(b"weights")
    work = tmp_path / "work"

    path, revision = resolve_source(
        "model_source",
        LocalSourceConfig(path="./checkpoint", config_overrides={"n_action_steps": 4}),
        work_root=work,
        base_dir=base,
    )

    assert path.is_dir()
    assert revision == "local"
    assert json.loads((path / "config.json").read_text(encoding="utf-8")) == {
        "type": "act",
        "chunk_size": 8,
        "n_action_steps": 4,
    }
    assert json.loads(config.read_text(encoding="utf-8")) == {"type": "act", "chunk_size": 8}
    assert (path / "model.safetensors").read_bytes() == b"weights"


def test_local_regular_file_checkpoint_is_supported(tmp_path: Path) -> None:
    base = tmp_path / "suite"
    base.mkdir()
    checkpoint = base / "first-party.ckpt"
    checkpoint.write_bytes(b"safe checkpoint bytes")
    staged, revision = resolve_source(
        "model_source",
        LocalSourceConfig(path="first-party.ckpt"),
        work_root=tmp_path / "work",
        base_dir=base,
    )

    assert staged.is_file()
    assert staged.name == checkpoint.name
    assert staged.read_bytes() == checkpoint.read_bytes()
    assert revision == "local"


def test_local_sources_fail_closed_on_missing_paths_and_symlinks(tmp_path: Path) -> None:
    base = tmp_path / "suite"
    base.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    nested = outside / "weights.safetensors"
    nested.write_bytes(b"x")
    link_root = base / "linked-root"
    link_root.symlink_to(outside, target_is_directory=True)
    real_dir = base / "real"
    real_dir.mkdir()
    (real_dir / "external.safetensors").symlink_to(nested)

    for path in ("linked-root", "real", "missing"):
        with pytest.raises((ValueError, FileNotFoundError), match="symbolic link|No such file"):
            resolve_source(
                "local_source",
                LocalSourceConfig(path=path),
                work_root=tmp_path / "work" / path,
                base_dir=base,
            )

    with pytest.raises(ValueError, match="escapes"):
        resolve_source(
            "local_source",
            LocalSourceConfig(path="../outside"),
            work_root=tmp_path / "work-escape",
            base_dir=base,
        )


def test_local_file_rejects_directory_overrides(tmp_path: Path) -> None:
    base = tmp_path / "suite"
    base.mkdir()
    (base / "model.ckpt").write_bytes(b"weights")
    with pytest.raises(ValueError, match="only to a local checkpoint directory"):
        resolve_source(
            "s",
            LocalSourceConfig(path="model.ckpt", config_overrides={"x": 1}),
            work_root=tmp_path / "work",
            base_dir=base,
        )


def test_hub_download_is_pinned_and_allowlisted(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import huggingface_hub

    snapshot = tmp_path / "cache" / "models--org--model" / "snapshots" / _REVISION
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text('{"type":"act"}', encoding="utf-8")
    (snapshot / "weights.safetensors").write_bytes(b"weights")
    calls: list[dict[str, object]] = []

    def fake_download(**kwargs: object) -> str:
        calls.append(dict(kwargs))
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download)
    staged, revision = resolve_source(
        "hub_source",
        HubSourceConfig(repo_id="org/model", revision=_REVISION),
        work_root=tmp_path / "work",
        base_dir=tmp_path,
    )

    assert staged.is_dir()
    assert (staged / "weights.safetensors").is_file()
    assert revision == f"org/model@{_REVISION}"
    assert calls == [
        {
            "repo_id": "org/model",
            "repo_type": "model",
            "revision": _REVISION,
            "allow_patterns": ["*.safetensors", "*.json", "*.txt", "*.md"],
        }
    ]


def test_hub_snapshots_allow_only_internal_hugging_face_blob_symlinks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import huggingface_hub

    hub = tmp_path / "hub"
    repository = hub / "models--org--model"
    snapshot = repository / "snapshots" / _REVISION
    (repository / "blobs").mkdir(parents=True)
    (hub / "blobs").mkdir(parents=True)
    snapshot.mkdir(parents=True)
    blob = hub / "blobs" / "weights-hash"
    blob.write_bytes(b"hub blob")
    (snapshot / "weights.safetensors").symlink_to(blob)
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **_kwargs: str(snapshot))

    staged, _revision = resolve_source(
        "hub_source",
        HubSourceConfig(repo_id="org/model", revision=_REVISION),
        work_root=tmp_path / "work",
        base_dir=tmp_path,
    )

    assert (staged / "weights.safetensors").read_bytes() == b"hub blob"
    assert not (staged / "weights.safetensors").is_symlink()

    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"outside")
    (snapshot / "weights.safetensors").unlink()
    (snapshot / "weights.safetensors").symlink_to(outside)
    with pytest.raises(RuntimeError, match="outside the Hub blob stores"):
        resolve_source(
            "hub_source",
            HubSourceConfig(repo_id="org/model", revision=_REVISION),
            work_root=tmp_path / "other-work",
            base_dir=tmp_path,
        )


def test_hub_download_errors_never_become_skips(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import huggingface_hub

    def fail_download(**_kwargs: object) -> str:
        raise RequestError("offline HF_TOKEN=hf_" + "x" * 40)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fail_download)
    with pytest.raises(RuntimeError, match="Pinned Hub model org/model") as error:
        resolve_source(
            "hub_source",
            HubSourceConfig(repo_id="org/model", revision=_REVISION),
            work_root=tmp_path / "work",
            base_dir=tmp_path,
        )
    assert "hf_" not in str(error.value)
    assert "<redacted>" in str(error.value)


def test_unknown_train_engine_has_clear_dispatcher_error(tmp_path: Path) -> None:
    source = TrainSourceConfig(
        engine="future-engine",
        policy="tiny",
        dataset_repo_id="org/dataset",
        dataset_revision=_REVISION,
    )
    with pytest.raises(ValueError, match="No training source resolver.*future-engine.*lerobot"):
        resolve_source("train_source", source, work_root=tmp_path / "work", base_dir=tmp_path)


def test_hub_snapshot_copies_only_allowlisted_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import huggingface_hub

    snapshot = tmp_path / "shared-cache-snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}", encoding="utf-8")
    (snapshot / "weights.safetensors").write_bytes(b"safe weights")
    (snapshot / ".gitattributes").write_text("*.safetensors filter=lfs", encoding="utf-8")
    (snapshot / "weights.pkl").write_bytes(b"unallowlisted")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **_kwargs: str(snapshot))

    staged, _revision = resolve_source(
        "hub_source",
        HubSourceConfig(repo_id="org/model", revision=_REVISION),
        work_root=tmp_path / "work",
        base_dir=tmp_path,
    )

    assert (staged / "config.json").is_file()
    assert (staged / "weights.safetensors").read_bytes() == b"safe weights"
    assert not (staged / ".gitattributes").exists()
    assert not (staged / "weights.pkl").exists()


def test_hub_snapshot_with_no_allowlisted_files_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import huggingface_hub

    snapshot = tmp_path / "unallowlisted-snapshot"
    snapshot.mkdir()
    (snapshot / ".gitattributes").write_text("*.pkl filter=lfs", encoding="utf-8")
    (snapshot / "weights.pkl").write_bytes(b"unallowlisted")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **_kwargs: str(snapshot))

    with pytest.raises(RuntimeError, match="no allowlisted files"):
        resolve_source(
            "hub_source",
            HubSourceConfig(repo_id="org/model", revision=_REVISION),
            work_root=tmp_path / "work",
            base_dir=tmp_path,
        )
