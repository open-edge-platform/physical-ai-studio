"""Registry construction preserves the existing camera recipes."""

from types import SimpleNamespace

import pytest
from physicalai.config import Config, export_config, instantiate

from cameras.catalog import CameraCatalogDefinition, CatalogCamera
from cameras.registry import CameraCatalogRegistry
from schemas.project_camera import CameraAdapter, USBCameraPayload


def camera(driver="usb_camera", fingerprint=None, payload=None):
    return CameraAdapter.validate_python(
        {
            "driver": driver,
            "name": "Camera",
            "hardware_name": "Camera",
            "fingerprint": fingerprint or {"serial": "test-camera"},
            "payload": payload or {"width": 640, "height": 480, "fps": 30},
        }
    )


@pytest.mark.parametrize(
    "driver,class_path,identity",
    [
        ("usb_camera", "physicalai.capture.UVCCamera", {"device": {"serial": "test-camera"}}),
        ("realsense", "physicalai.capture.RealSenseCamera", {"serial_number": "test-camera", "enable_depth": False}),
        ("basler", "physicalai.capture.BaslerCamera", {"serial_number": "test-camera"}),
        ("ipcam", "physicalai.capture.IPCamera", {"url": "http://127.0.0.1:5000/mjpeg"}),
    ],
)
def test_config_matches_existing_constructor_recipe(driver, class_path, identity):
    payload = {"width": 640, "height": 480, "fps": 30}
    if driver == "ipcam":
        payload.update(identity)
    expected = Config(class_path, {"width": 640, "height": 480, "fps": 30, **identity})
    registry = CameraCatalogRegistry()
    actual = registry.build_camera_config(camera(driver, payload=payload))
    assert actual.to_dict() == Config.from_instance(instantiate(expected)).to_dict()
    assert not instantiate(actual).is_connected


def test_registration_rejects_duplicates_and_does_not_open_hardware():
    registry = CameraCatalogRegistry()
    assert [definition.type for definition in registry.list_definitions()] == [
        "usb_camera",
        "realsense",
        "basler",
        "ipcam",
    ]
    with pytest.raises(ValueError, match="Duplicate"):
        registry.register_camera(registry.get_definition("usb_camera"))
    assert not registry.supports("genicam")
    assert not registry.supports("simulation")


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
            camera_payload=USBCameraPayload,
            camera_builder=build,
        )
    )
    row = SimpleNamespace(
        driver="custom", fingerprint={"id": "custom"}, payload=USBCameraPayload(width=640, height=480, fps=30)
    )
    result = registry.build_camera_config(row)
    assert instantiate(result).width == 640
    assert received == [CatalogCamera(type="custom", fingerprint=row.fingerprint, payload=row.payload)]


def test_builder_errors_propagate():
    registry = CameraCatalogRegistry()
    with pytest.raises(ValueError, match="reselected"):
        registry.build_camera_config(camera().model_copy(update={"fingerprint": None}))
    with pytest.raises(ValueError, match="serial"):
        registry.build_camera_config(camera("basler", fingerprint={"id": "not-a-serial"}))
    with pytest.raises(ValueError, match="Unsupported"):
        registry.build_camera_config(camera().model_copy(update={"driver": "unknown"}))


def test_unsupported_driver_lists_only_registered_builders():
    registry = CameraCatalogRegistry()
    registry.register_camera(
        CameraCatalogDefinition(
            type="custom",
            display_name="Custom",
            camera_payload=USBCameraPayload,
            camera_builder=lambda descriptor: FakeCamera(descriptor.payload.width),
        )
    )
    registry.register_camera(
        CameraCatalogDefinition(type="schema_only", display_name="Schema only", camera_payload=USBCameraPayload)
    )

    with pytest.raises(ValueError, match=r"expected one of \['basler', 'custom', 'ipcam', 'realsense', 'usb_camera'\]"):
        registry.build_camera_config(camera().model_copy(update={"driver": "unknown"}))
