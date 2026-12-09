# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path

import pytest

from physicalai.engine import copy_files, staged_package


def _checkpoint(root: Path) -> Path:
    (root / "processor").mkdir(parents=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    (root / "model.safetensors").write_bytes(b"weights")
    (root / "processor" / "stats.json").write_text("{}", encoding="utf-8")
    (root / "optimizer.pt").write_bytes(b"state")
    return root


def test_staged_package_round_trip_copies_listed_files_and_refuses_links(tmp_path: Path) -> None:
    """A package appears only once complete, holds only allowlisted regular files, and a failure leaves nothing."""
    checkpoint = _checkpoint(tmp_path / "checkpoint")
    output = tmp_path / "exports" / "package"

    with staged_package(output, sources=(checkpoint,)) as package:
        copied = copy_files(checkpoint, package / "model", ("*.json", "*.safetensors"))
        assert not output.exists()

    assert copied == ["config.json", "model.safetensors", "processor/stats.json"]
    assert sorted(path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()) == [
        "model/config.json",
        "model/model.safetensors",
        "model/processor/stats.json",
    ]
    assert [path.name for path in output.parent.iterdir()] == ["package"]

    (checkpoint / "linked.json").symlink_to(checkpoint / "config.json")
    refused = tmp_path / "exports" / "refused"
    with pytest.raises(ValueError, match="symbolic link"), staged_package(refused, sources=(checkpoint,)) as package:
        copy_files(checkpoint, package / "model")
    assert sorted(path.name for path in output.parent.iterdir()) == ["package"]
    assert copy_files(checkpoint, tmp_path / "out", ("*.safetensors",)) == ["model.safetensors"]


def test_staged_package_rejects_existing_and_nested_outputs(tmp_path: Path) -> None:
    checkpoint = _checkpoint(tmp_path / "checkpoint")

    with pytest.raises(FileExistsError), staged_package(checkpoint):
        pass
    with pytest.raises(ValueError, match="contain one another"), staged_package(checkpoint / "export", sources=(checkpoint,)):
        pass
