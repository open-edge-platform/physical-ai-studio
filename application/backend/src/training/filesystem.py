# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Path checks shared by Studio and the standalone trainer."""

from pathlib import Path


def resolve_within(root: Path, relative: Path) -> Path:
    """Validate a child path without changing how the caller addressed the root."""
    path = root / relative
    absolute_root = root.absolute()
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or not path.resolve().is_relative_to(root.resolve())
        or any(
            parent.is_symlink() for parent in (path, *path.parents) if parent.absolute().is_relative_to(absolute_root)
        )
    ):
        raise ValueError("Paths must stay inside their directory and must not contain symbolic links")
    return path
