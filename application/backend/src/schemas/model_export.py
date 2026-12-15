# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Portable backend exports, named variants, and package-local filesystem access."""

import json
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Literal, Self
from uuid import UUID

from pydantic import BaseModel

from training.manifest import ResolvedCheckpoint, resolve_model_checkpoint
from utils.filesystem import FileTree
from utils.model_manifest import VARIANT_IDS, VariantId

__all__ = ["ExportPackage", "VariantId", "VariantInfo", "VariantOperation"]

VariantOperation = Literal["int8_sym", "export"]


class VariantInfo(BaseModel):
    schema_version: Literal[1] = 1
    id: VariantId
    weight_compression: Literal["int8_sym"] | None = None
    created_at: datetime | None = None
    job_id: UUID | None = None


@dataclass(frozen=True)
class ExportPackage:
    """A lazily read package snapshot; create a new instance after changing its files."""

    directory: Path
    backend: str
    variant: VariantId = "original"

    @classmethod
    def for_model(
        cls,
        model_path: Path,
        backend: str,
        variant: VariantId = "original",
        *,
        checkpoint_id: str | None = None,
    ) -> Self:
        """Resolve a package location for a model checkpoint, rejecting unknown names and symbolic links."""
        return cls.for_checkpoint(resolve_model_checkpoint(model_path, checkpoint_id), backend, variant)

    @classmethod
    def for_checkpoint(cls, checkpoint: ResolvedCheckpoint, backend: str, variant: VariantId = "original") -> Self:
        """Resolve a package within an already selected checkpoint."""
        from schemas.job import ExportBackend

        if backend not in ExportBackend or variant not in VARIANT_IDS:
            raise ValueError("Unknown export backend or variant")
        relative = Path(backend) if variant == "original" else Path(backend) / "variants" / variant
        return cls(FileTree(checkpoint.exports_dir.absolute()).resolve(relative), backend, variant)

    @classmethod
    def published(cls, checkpoint: ResolvedCheckpoint) -> dict[tuple[str, VariantId], Self]:
        """Collect complete packages once for details, actions and inference."""
        from schemas.job import ExportBackend

        packages: dict[tuple[str, VariantId], Self] = {}
        if not checkpoint.exports_dir.is_dir():
            return packages
        for backend in ExportBackend:
            for variant in VARIANT_IDS:
                try:
                    package = cls.for_checkpoint(checkpoint, backend, variant)
                    packages[backend, package.info.id] = package
                except (OSError, ValueError, KeyError, TypeError):
                    continue
        return packages

    @cached_property
    def files(self) -> tuple[Path, ...]:
        """Package files, excluding sibling variants."""
        return tuple(FileTree(self.directory).files(exclude=("variants",)))

    @cached_property
    def manifest(self) -> dict:
        """The manifest, validated against the package's local artifact files."""
        path = FileTree(self.directory).resolve(Path("manifest.json"))
        manifest = json.loads(path.read_text(encoding="utf-8"))
        artifacts = manifest["model"]["artifacts"]
        if not isinstance(artifacts, dict) or self.backend not in artifacts:
            raise ValueError("Missing backend artifact")
        if self.backend == "openvino" and (
            not isinstance(artifacts[self.backend], str) or Path(artifacts[self.backend]).suffix != ".xml"
        ):
            raise ValueError("OpenVINO policy artifact must be XML")
        files = {path.relative_to(self.directory).as_posix() for path in self.files}

        def require_file(value: str) -> None:
            relative = Path(value)
            if relative.is_absolute() or ".." in relative.parts or relative.as_posix() not in files:
                raise ValueError(f"Missing or unsafe export artifact: {value}")
            if relative.suffix == ".xml" and relative.with_suffix(".bin").as_posix() not in files:
                raise ValueError(f"Missing weights for export artifact: {value}")

        for artifact in artifacts.values():
            if not isinstance(artifact, str):
                raise ValueError("Artifact paths must be strings")
            require_file(artifact)

        def validate_components(value: object) -> None:
            if isinstance(value, dict):
                for key, item in value.items():
                    if key == "artifact" and isinstance(item, str):
                        require_file(item)
                    else:
                        validate_components(item)
            elif isinstance(value, list):
                for item in value:
                    validate_components(item)

        validate_components(manifest["model"])
        return manifest

    @property
    def is_complete(self) -> bool:
        """Whether the package has a valid manifest and all required artifacts."""
        try:
            self.manifest
        except (KeyError, TypeError, ValueError, OSError):
            return False
        return True

    @property
    def artifact(self) -> Path:
        return self.directory / self.manifest["model"]["artifacts"][self.backend]

    @property
    def info(self) -> VariantInfo:
        """Read metadata without requiring it on existing original exports."""
        studio = self.manifest.get("studio", {})
        if not isinstance(studio, dict):
            raise ValueError("Manifest studio metadata must be an object")
        metadata = studio.get("variant")
        if metadata is None and self.variant == "original":
            # Checkpoint exports created before variant support use this metadata key.
            metadata = {"id": "original", **studio["export"]} if "export" in studio else None
        if metadata is not None:
            info = VariantInfo.model_validate(metadata)
            return info.model_copy(update={"id": self.variant})
        return VariantInfo(
            id=self.variant,
            weight_compression="int8_sym" if self.variant == "int8" else None,
        )
