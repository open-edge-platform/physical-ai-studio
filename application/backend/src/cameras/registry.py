"""Registry-backed construction of Studio's built-in cameras."""

from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from physicalai.config import Config
from physicalai_studio_plugin import CameraCatalogDefinition, validate_camera_payload_ui

from cameras.basler import studio_catalog as basler
from cameras.genicam import studio_catalog as genicam
from cameras.ipcam import studio_catalog as ipcam
from cameras.realsense import studio_catalog as realsense
from cameras.usb_camera import studio_catalog as usb_camera

if TYPE_CHECKING:
    from physicalai.capture import Camera as PhysicalAICamera

    from schemas.project_camera import Camera


class CameraCatalogRegistry:
    """One definition per persisted driver; registration never opens hardware."""

    def __init__(self) -> None:
        self._definitions: dict[str, CameraCatalogDefinition[Any]] = {}
        for catalog in (usb_camera, realsense, basler, ipcam, genicam):
            catalog.register_physicalai_studio_plugin(self)

    def register_camera(self, definition: CameraCatalogDefinition[Any]) -> None:
        """Register a definition, rejecting duplicate driver names."""
        if definition.type in self._definitions:
            raise ValueError(f"Duplicate camera catalog registration for type: {definition.type}")
        if definition.camera_payload is not None:
            validate_camera_payload_ui(definition.camera_payload)
        self._definitions[definition.type] = definition

    def get_definition(self, driver: str) -> CameraCatalogDefinition[Any] | None:
        """Look up a persisted camera driver."""
        return self._definitions.get(driver)

    def list_definitions(self) -> list[CameraCatalogDefinition[Any]]:
        """List definitions in registration order."""
        return list(self._definitions.values())

    def supports(self, driver: str) -> bool:
        """Whether this driver has a registered builder."""
        definition = self.get_definition(driver)
        return (
            definition is not None and definition.camera_builder is not None and definition.camera_payload is not None
        )

    def build_camera(self, camera: Camera) -> PhysicalAICamera:
        """Validate and construct a camera without connecting it."""
        definition = self.get_definition(camera.driver)
        if definition is None or definition.camera_builder is None or definition.camera_payload is None:
            supported = sorted(candidate.type for candidate in self.list_definitions() if self.supports(candidate.type))
            raise ValueError(f"Unsupported camera driver {camera.driver!r}; expected one of {supported}")
        if not camera.fingerprint:
            raise ValueError("Camera must be reselected")
        descriptor = SimpleNamespace(
            type=camera.driver,
            fingerprint=camera.fingerprint,
            payload=definition.camera_payload.model_validate(camera_payload(camera)),
        )
        return definition.camera_builder(descriptor)

    def build_camera_config(self, camera: Camera) -> Config:
        """Return the unconnected camera's construction recipe."""
        return Config.from_instance(self.build_camera(camera))


@lru_cache
def get_camera_catalog_registry() -> CameraCatalogRegistry:
    """Return the process-wide built-in camera registry."""
    return CameraCatalogRegistry()


def camera_payload(camera: Camera) -> dict[str, Any]:
    """Read payload values from concrete and catalog-defined cameras."""
    return camera.payload if isinstance(camera.payload, dict) else camera.payload.model_dump()
