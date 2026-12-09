# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Write Runtime policy packages from native checkpoints.

Studio owns the export side of the export/load contract, so these helpers live with the engine.
Exporters build a package in a staging folder and copy only the checkpoint files they list, so an
interrupted export leaves nothing behind and a package never links to files outside itself::

    with staged_package(output_dir, sources=(checkpoint,)) as package:
        copy_files(checkpoint, package / "act.lerobot", ("config.json", "*.safetensors"))
        Manifest(...).save(package / "manifest.json")
"""

from __future__ import annotations

import fnmatch
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator


@contextmanager
def staged_package(output_dir: str | Path, *, sources: Iterable[str | Path] = ()) -> Iterator[Path]:
    """Build a package in a staging folder beside *output_dir*, and move it there once complete.

    Args:
        output_dir: New package folder. Its parent is created when missing.
        sources: Folders the package is built from; neither they nor the package may contain the other.

    Yields:
        The empty staging folder to populate. It is removed if the block raises.

    Raises:
        FileExistsError: If *output_dir* already exists.
        ValueError: If the package and a source folder contain one another.
    """
    destination = Path(output_dir).expanduser()
    if destination.exists() or destination.is_symlink():
        msg = f"Export directory already exists: {destination}"
        raise FileExistsError(msg)
    destination = destination.resolve()
    for source in sources:
        root = Path(source).expanduser().resolve()
        if destination.is_relative_to(root) or root.is_relative_to(destination):
            msg = f"Export directory and source {root} must not contain one another."
            raise ValueError(msg)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}.", dir=destination.parent) as temporary:
        staged = Path(temporary) / "package"
        staged.mkdir()
        yield staged  # ruff: ignore[fallible-context-manager]  # TemporaryDirectory removes a partial package.
        staged.rename(destination)


def copy_files(source: str | Path, destination: str | Path, patterns: Iterable[str] = ("*",)) -> list[str]:
    """Copy the files under *source* whose relative path matches a pattern.

    Patterns use :func:`fnmatch.fnmatchcase` on ``/``-separated relative paths, where ``*`` also
    matches ``/``. Symbolic links are rejected, so a package holds only regular files.

    Args:
        source: Checkpoint folder.
        destination: Folder that receives the files, keeping their relative paths.
        patterns: Allowlist of relative paths; the default copies every file.

    Returns:
        The relative paths of the copied files, sorted.

    Raises:
        ValueError: If a matching path is a symbolic link.
    """
    root = Path(source).expanduser().resolve(strict=True)
    target = Path(destination)
    allowed = tuple(patterns)
    copied: list[str] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if not any(fnmatch.fnmatchcase(relative, pattern) for pattern in allowed):
            continue
        if path.is_symlink():
            msg = f"Checkpoint path {relative} is a symbolic link; materialize the checkpoint first."
            raise ValueError(msg)
        if path.is_file():
            (target / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target / relative)
            copied.append(relative)
    return copied


__all__ = ["copy_files", "staged_package"]
