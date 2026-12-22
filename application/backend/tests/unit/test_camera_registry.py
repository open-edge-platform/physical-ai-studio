"""Registry construction preserves the existing camera recipes."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from physicalai.config import Config, export_config, instantiate
from physicalai_studio_plugin import CameraCatalogDefinition, CameraFormat
from pydantic import BaseModel, ConfigDict

from cameras.registry import CameraCatalogRegistry, register_builtin_cameras
from plugins.catalog_registry import get_camera_catalog_registry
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


def _builtin_registry() -> CameraCatalogRegistry:
    registry = CameraCatalogRegistry()
    register_builtin_cameras(registry)
    return registry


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
    registry = get_camera_catalog_registry()
    actual = registry.build_camera_config(camera(driver, payload=payload))
    assert actual.to_dict() == Config.from_instance(instantiate(expected)).to_dict()
    assert not instantiate(actual).is_connected


def test_registration_rejects_duplicates_and_supports_unregister():
    registry = _builtin_registry()
    assert [definition.type for definition in registry.list_definitions()] == [
        "usb_camera",
        "realsense",
        "basler",
        "ipcam",
    ]
    with pytest.raises(ValueError, match="Duplicate"):
        registry.register_camera(registry.get_definition("usb_camera"))
    assert not registry.supports("simulation")

    registry.unregister_camera("usb_camera")
    assert registry.get_definition("usb_camera") is None
    assert not registry.supports("usb_camera")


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
    assert received == [SimpleNamespace(type="custom", fingerprint=row.fingerprint, payload=row.payload)]


def test_builder_errors_propagate():
    registry = get_camera_catalog_registry()
    with pytest.raises(ValueError, match="reselected"):
        registry.build_camera_config(camera().model_copy(update={"fingerprint": None}))
    with pytest.raises(ValueError, match="serial"):
        registry.build_camera_config(camera("basler", fingerprint={"id": "not-a-serial"}))
    with pytest.raises(ValueError, match="Unsupported"):
        registry.build_camera_config(camera().model_copy(update={"driver": "unknown"}))


async def test_catalog_probe_keeps_usb_discovery_off_loop(monkeypatch):
    import threading

    from physicalai.capture import DeviceInfo

    loop_thread = threading.get_ident()
    threads = []
    runtime = Mock()
    runtime.discover.side_effect = lambda **_kwargs: (
        threads.append(threading.get_ident())
        or [DeviceInfo(device_id="0", index=0, name="USB", driver="uvc", hardware_payload={"id": "usb"})]
    )
    monkeypatch.setattr("cameras._capture_probe.import_module", lambda _module: SimpleNamespace(UVCCamera=runtime))
    repair = Mock(side_effect=lambda: threads.append(threading.get_ident()))
    monkeypatch.setattr("utils.v4l2_frame_interval.fix_zero_frame_intervals", repair)
    devices = await get_camera_catalog_registry().get_definition("usb_camera").probe.discover(only_usable=False)
    assert devices[0].fingerprint == {"id": "usb"}
    runtime.discover.assert_called_once_with(only_usable=False)
    assert len(threads) == 2 and loop_thread not in threads


async def test_basler_probe_preserves_existing_profile_choices():
    probe = get_camera_catalog_registry().get_definition("basler").probe
    assert await probe.query_formats({"serial": "test"}) == [
        CameraFormat(640, 480, 30),
        CameraFormat(768, 480, 30),
        CameraFormat(1920, 1200, 30),
    ]


def test_unsupported_driver_lists_only_registered_builders():
    registry = _builtin_registry()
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
    registry.register_camera(
        CameraCatalogDefinition(type="no_payload", display_name="No payload", camera_builder=Mock())
    )

    with pytest.raises(ValueError, match=r"expected one of \['basler', 'custom', 'ipcam', 'realsense', 'usb_camera'\]"):
        registry.build_camera_config(camera().model_copy(update={"driver": "unknown"}))


def test_registration_rejects_invalid_sdk_layout():
    class InvalidPayload(BaseModel):
        model_config = ConfigDict(json_schema_extra={"x-physicalai-ui": [{"kind": "field", "name": "missing"}]})

    registry = CameraCatalogRegistry()
    with pytest.raises(ValueError, match="must reference an existing payload field"):
        registry.register_camera(
            CameraCatalogDefinition(type="invalid", display_name="Invalid", camera_payload=InvalidPayload)
        )
    assert registry.get_definition("invalid") is None
