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

from pydantic import BaseModel, ConfigDict, model_validator

from utils.filesystem import FileTree

VariantId = Literal["original", "int8", "rtc", "rtc-int8"]
VariantOperation = Literal["int8_sym", "export", "rtc"]
VARIANT_IDS: frozenset[VariantId] = frozenset({"original", "int8", "rtc", "rtc-int8"})
BACKENDS = frozenset({"openvino", "onnx", "torch", "executorch"})


def target_variant(source: VariantId, operation: VariantOperation) -> VariantId:
    """Name the resulting feature combination independently of operation order."""
    if operation == "export":
        return "original"
    rtc = source in {"rtc", "rtc-int8"} or operation == "rtc"
    compressed = source in {"int8", "rtc-int8"} or operation == "int8_sym"
    return "rtc-int8" if rtc and compressed else "rtc" if rtc else "int8"


class VariantRequest(BaseModel):
    """Create a format from an existing OpenVINO export."""

    model_config = ConfigDict(extra="forbid")
    source_variant: VariantId = "original"
    operation: Literal["int8_sym", "rtc"] = "int8_sym"

    @model_validator(mode="after")
    def validate_source(self) -> "VariantRequest":
        if self.operation == "rtc" and self.source_variant not in {"original", "int8"}:
            raise ValueError("The source format already supports RTC")
        if self.operation == "int8_sym" and self.source_variant not in {"original", "rtc"}:
            raise ValueError("The source format is already compressed")
        return self


class VariantInfo(BaseModel):
    schema_version: Literal[1] = 1
    id: VariantId
    source_variant: VariantId = "original"
    rtc_enabled: bool = False
    checkpoint_kind: Literal["ordinary", "snapflow"] | None = None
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
    def for_model(cls, model_path: Path, backend: str, variant: VariantId = "original") -> Self:
        """Resolve a package location, rejecting unknown names and symbolic links."""
        if backend not in BACKENDS or variant not in VARIANT_IDS:
            raise ValueError("Unknown export backend or variant")
        relative = Path("exports") / backend
        if variant != "original":
            relative = relative / "variants" / variant
        return cls(FileTree(model_path.absolute()).resolve(relative), backend, variant)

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
        rtc = any(
            isinstance(feature, dict) and feature.get("init_args", feature).get("name") == "prev_chunk_left_over"
            for feature in self.manifest["model"].get("input_features", [])
        )
        if metadata is None and self.variant == "original":
            # Checkpoint exports created before variant support use this metadata key.
            metadata = {"id": "original", **studio["export"]} if "export" in studio else None
        if metadata is not None:
            info = VariantInfo.model_validate(metadata)
            return info.model_copy(update={"id": self.variant, "rtc_enabled": info.rtc_enabled or rtc})
        return VariantInfo(
            id=self.variant,
            rtc_enabled=rtc or self.variant in {"rtc", "rtc-int8"},
            weight_compression="int8_sym" if self.variant in {"int8", "rtc-int8"} else None,
        )

    @property
    def chunk_size(self) -> int | None:
        """Read the declared action chunk size rather than guessing a policy default."""
        for feature in self.manifest["model"].get("output_features", []):
            if not isinstance(feature, dict):
                continue
            args = feature.get("init_args", feature)
            shape = args.get("shape", [])
            if args.get("name") == "action" and shape and isinstance(shape[0], int) and shape[0] > 0:
                return shape[0]
        return None
