"""Unit tests for the in-memory camera catalog registry."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from physicalai.config import export_config, instantiate
from physicalai_studio_plugin import CameraCatalogDefinition
from pydantic import BaseModel, ConfigDict, Field

from cameras.registry import CameraCatalogRegistry
from schemas.project_camera import CameraAdapter


class FakeCameraPayload(BaseModel):
    width: int = Field(..., ge=160)
    height: int = Field(..., ge=120)
    fps: int = Field(..., ge=1)


def camera(driver="custom", fingerprint=None, payload=None):
    return CameraAdapter.validate_python(
        {
            "driver": driver,
            "name": "Camera",
            "hardware_name": "Camera",
            "fingerprint": fingerprint or {"serial": "test-camera"},
            "payload": payload or {"width": 640, "height": 480, "fps": 30},
        }
    )


def test_registration_rejects_duplicates_and_supports_unregister():
    registry = CameraCatalogRegistry()
    definition = CameraCatalogDefinition(
        type="custom", display_name="Custom", camera_payload=FakeCameraPayload, camera_builder=Mock()
    )
    registry.register_camera(definition)
    with pytest.raises(ValueError, match="Duplicate"):
        registry.register_camera(definition)
    assert registry.supports("custom")
    assert not registry.supports("simulation")

    registry.unregister_camera("custom")
    assert registry.get_definition("custom") is None
    assert not registry.supports("custom")


def test_missing_plugins_do_not_make_saved_rows_unreadable():
    from repositories.mappers.project_camera_mapper import ProjectCameraMapper

    registry = CameraCatalogRegistry()
    saved = camera()
    restored = ProjectCameraMapper.from_schema(ProjectCameraMapper.to_schema(saved))
    assert restored.payload == saved.payload
    assert not registry.supports(restored.driver)


@export_config
class FakeCamera:
    def __init__(self, width: int):
        self.width = width


def test_builder_receives_typed_payload():
    registry = CameraCatalogRegistry()
    received = []

    def build(descriptor):
        received.append(descriptor)
        return FakeCamera(descriptor.payload.width)

    registry.register_camera(
        CameraCatalogDefinition(
            type="custom",
            display_name="Custom",
            camera_payload=FakeCameraPayload,
            camera_builder=build,
        )
    )
    row = SimpleNamespace(
        driver="custom", fingerprint={"id": "custom"}, payload=FakeCameraPayload(width=640, height=480, fps=30)
    )
    result = registry.build_camera_config(row)
    assert instantiate(result).width == 640
    assert len(received) == 1
    assert received[0].type == "custom"
    assert received[0].fingerprint == row.fingerprint
    assert received[0].payload == row.payload


def test_builder_errors_propagate():
    registry = CameraCatalogRegistry()
    registry.register_camera(
        CameraCatalogDefinition(
            type="custom",
            display_name="Custom",
            camera_payload=FakeCameraPayload,
            camera_builder=Mock(side_effect=ValueError("missing serial")),
        )
    )
    with pytest.raises(ValueError, match="reselected"):
        registry.build_camera_config(camera().model_copy(update={"fingerprint": None}))
    with pytest.raises(ValueError, match="missing serial"):
        registry.build_camera_config(camera("custom", fingerprint={"id": "not-a-serial"}))
    with pytest.raises(ValueError, match="Unsupported"):
        registry.build_camera_config(camera().model_copy(update={"driver": "unknown"}))


def test_unsupported_driver_lists_only_installed_builders():
    registry = CameraCatalogRegistry()
    registry.register_camera(
        CameraCatalogDefinition(
            type="external", display_name="External", camera_payload=FakeCameraPayload, camera_builder=Mock()
        )
    )
    registry.register_camera(
        CameraCatalogDefinition(type="no_payload", display_name="No payload", camera_builder=Mock())
    )

    with pytest.raises(ValueError, match=r"expected one of \['external'\]"):
        registry.build_camera_config(SimpleNamespace(driver="unknown"))


def test_registration_rejects_invalid_sdk_layout():
    class InvalidPayload(BaseModel):
        model_config = ConfigDict(json_schema_extra={"x-physicalai-ui": [{"kind": "field", "name": "missing"}]})

    registry = CameraCatalogRegistry()
    with pytest.raises(ValueError, match="must reference an existing payload field"):
        registry.register_camera(
            CameraCatalogDefinition(type="invalid", display_name="Invalid", camera_payload=InvalidPayload)
        )
    assert registry.get_definition("invalid") is None
