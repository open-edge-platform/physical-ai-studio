# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Isolated worker handler for LeRobot bundle export.

Plain Python module executed inside ``envs/export/`` by ``physicalai.isolate.Worker``.
Needs zero imports from ``physicalai``.
"""

from __future__ import annotations

import importlib
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

_CHECK_DEVICE_ENV = "PHYSICALAI_LEROBOT_OV_CHECK_DEVICE"
_ENABLEMENT_OV_PACKAGE = "physicalai_lerobot_policy_plugin.enablements.openvino"
# TODO(samet-akcay): #1578 (CVS-201816) drop ET-OV patch once OV fixes GroupNorm.  # ruff: ignore[line-contains-todo]
_ET_OV_PATCH_PACKAGE = "_physicalai_lerobot_ov_groupnorm_patch"
_PATCH_MARKER = "physicalai_groupnorm_patched"
_ET_OV_PATCH_INIT = f"""\
\"\"\"Transient lerobot-export plugin patching ExecuTorchOpenVINOConfig.compile for GroupNorm.\"\"\"

from ._groupnorm import decompose_group_norm

_PATCH_MARKER = {_PATCH_MARKER!r}


def install():
    from lerobot.export.backends.executorch_openvino import ExecuTorchOpenVINOConfig

    current_compile = ExecuTorchOpenVINOConfig.compile
    if getattr(current_compile, _PATCH_MARKER, False):
        return lambda: None

    def _wrapped_compile(self, program, path):
        decompose_group_norm(program)
        return current_compile(self, program, path)

    setattr(_wrapped_compile, _PATCH_MARKER, True)
    ExecuTorchOpenVINOConfig.compile = _wrapped_compile

    def _restore():
        if ExecuTorchOpenVINOConfig.compile is _wrapped_compile:
            ExecuTorchOpenVINOConfig.compile = current_compile

    return _restore


_restore = install()
"""


def _stage_openvino_enablement(staging_root: Path, enablement_dir: str | None) -> str | None:
    """Copy the bundled OpenVINO enablement into its persistent importable package path.

    Returns:
        Staging root path to prepend to ``sys.path``, or ``None`` when no enablement dir was passed.

    Raises:
        FileNotFoundError: If *enablement_dir* does not exist.
        ValueError: If *enablement_dir* contains a symbolic link.
    """
    if not enablement_dir:
        return None
    source = Path(enablement_dir).expanduser().resolve()
    if not source.is_dir():
        msg = f"OpenVINO enablement directory not found: {source}"
        raise FileNotFoundError(msg)
    for item in source.rglob("*"):
        if item.is_symlink():
            msg = f"OpenVINO enablement contains symbolic link: {item}"
            raise ValueError(msg)
    package_parts = _ENABLEMENT_OV_PACKAGE.split(".")
    parent = staging_root
    for part in package_parts[:-1]:
        parent /= part
        parent.mkdir(parents=True, exist_ok=True)
        (parent / "__init__.py").write_text("", encoding="utf-8")
    shutil.copytree(source, parent / package_parts[-1])
    return str(staging_root)


def _requested_ov_device(arguments: Sequence[str]) -> str | None:
    for index, arg in enumerate(arguments):
        if arg.startswith("--backend.ov_device="):
            return arg.split("=", 1)[1].strip() or None
        if arg == "--backend.ov_device" and index + 1 < len(arguments):
            return arguments[index + 1].strip() or None
    return None


def _needs_openvino_plugin(arguments: Sequence[str]) -> bool:
    return any(
        arg == "--backend.type=openvino"
        or (arg == "--backend.type" and index + 1 < len(arguments) and arguments[index + 1] == "openvino")
        for index, arg in enumerate(arguments)
    )


def _has_backend_plugin_arg(arguments: Sequence[str]) -> bool:
    return any(
        arg == "--backend.discover_packages_path" or arg.startswith("--backend.discover_packages_path=")
        for arg in arguments
    )


def _needs_executorch_openvino_patch(arguments: Sequence[str]) -> bool:
    return any(
        arg == "--backend.type=executorch_openvino"
        or (arg == "--backend.type" and index + 1 < len(arguments) and arguments[index + 1] == "executorch_openvino")
        for index, arg in enumerate(arguments)
    )


def _resolve_groupnorm_source(enablement_dir: str | None) -> Path:
    if not enablement_dir:
        msg = "OpenVINO enablement directory is required for ExecuTorch OpenVINO GroupNorm decomposition."
        raise ValueError(msg)
    raw_dir = Path(enablement_dir).expanduser()
    if raw_dir.is_symlink():
        msg = f"OpenVINO enablement directory must not be a symbolic link: {raw_dir}"
        raise ValueError(msg)
    source_dir = raw_dir.resolve()
    if not source_dir.is_dir():
        msg = f"OpenVINO enablement directory not found: {source_dir}"
        raise FileNotFoundError(msg)
    groupnorm_path = source_dir / "_groupnorm.py"
    if groupnorm_path.is_symlink():
        msg = f"OpenVINO GroupNorm helper must not be a symbolic link: {groupnorm_path}"
        raise ValueError(msg)
    if not groupnorm_path.is_file():
        msg = f"OpenVINO GroupNorm helper not found: {groupnorm_path}"
        raise FileNotFoundError(msg)
    return groupnorm_path


def _stage_executorch_openvino_patch(staging_root: Path, enablement_dir: str | None) -> str:
    """Stage a transient ``lerobot-export`` plugin so compile subprocesses patch ``ExecuTorchOpenVINOConfig``.

    Returns:
        Importable plugin package name created inside *staging_root*.
    """
    groupnorm_source = _resolve_groupnorm_source(enablement_dir)
    package_dir = staging_root / _ET_OV_PATCH_PACKAGE
    package_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(groupnorm_source, package_dir / "_groupnorm.py")
    (package_dir / "__init__.py").write_text(_ET_OV_PATCH_INIT, encoding="utf-8")
    return _ET_OV_PATCH_PACKAGE


def _evict_staged_patch_modules(patch_package: str) -> None:
    prefix = f"{patch_package}."
    for name in list(sys.modules):
        if name == patch_package or name.startswith(prefix):
            sys.modules.pop(name, None)


@contextmanager
def _patched_executorch_openvino_compile(patch_package: str) -> Iterator[None]:
    _evict_staged_patch_modules(patch_package)
    importlib.invalidate_caches()
    patch_module = importlib.import_module(patch_package)
    restore = getattr(patch_module, "_restore", None)
    try:
        yield
    finally:
        if callable(restore):
            restore()
        _evict_staged_patch_modules(patch_package)


def export(
    argv: Sequence[str],
    *,
    openvino_enablement_dir: str | None = None,
) -> dict[str, str]:
    """Execute ``lerobot-export`` inside ``envs/export/`` and return the staged bundle path.

    Returns:
        Mapping with ``output_dir`` and ``checkpoint`` pointing to the exported bundle.
    """
    from lerobot.scripts import lerobot_export  # ruff: ignore[import-outside-top-level]
    from lerobot.utils import init_logging  # ruff: ignore[import-outside-top-level]

    init_logging()
    export_args = list(argv)
    previous_pythonpath = os.environ.get("PYTHONPATH")
    previous_check_device = os.environ.get(_CHECK_DEVICE_ENV)
    added_sys_path: str | None = None
    needs_ov_plugin = _needs_openvino_plugin(export_args)
    needs_et_ov_patch = _needs_executorch_openvino_patch(export_args)
    with tempfile.TemporaryDirectory(prefix="physicalai-lerobot-enablement-") as staging:
        staging_path = Path(staging)
        staged_parent = (
            _stage_openvino_enablement(staging_path, openvino_enablement_dir) if not needs_et_ov_patch else None
        )
        patch_package: str | None = None
        if needs_et_ov_patch:
            patch_package = _stage_executorch_openvino_patch(staging_path, openvino_enablement_dir)
            staged_parent = staged_parent or staging
            export_args.append(f"--backend.groupnorm_discover_packages_path={patch_package}")
        if staged_parent is not None:
            entries = [staged_parent, *([previous_pythonpath] if previous_pythonpath else [])]
            os.environ["PYTHONPATH"] = os.pathsep.join(entries)
            sys.path.insert(0, staged_parent)
            added_sys_path = staged_parent
            if needs_ov_plugin and not _has_backend_plugin_arg(export_args):
                export_args.append(f"--backend.discover_packages_path={_ENABLEMENT_OV_PACKAGE}")
        ov_device = _requested_ov_device(export_args)
        if ov_device is not None:
            os.environ[_CHECK_DEVICE_ENV] = ov_device
        try:
            with _patched_executorch_openvino_compile(patch_package) if patch_package is not None else nullcontext():
                bundle_dir = lerobot_export.export(export_args)
        finally:
            if previous_check_device is None:
                os.environ.pop(_CHECK_DEVICE_ENV, None)
            else:
                os.environ[_CHECK_DEVICE_ENV] = previous_check_device
            if previous_pythonpath is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = previous_pythonpath
            if added_sys_path is not None and added_sys_path in sys.path:
                sys.path.remove(added_sys_path)
    return {"output_dir": str(bundle_dir), "checkpoint": str(bundle_dir)}
