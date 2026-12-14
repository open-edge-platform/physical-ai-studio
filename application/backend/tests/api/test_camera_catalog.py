"""Schema-driven camera APIs without external camera packages or hardware."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from physicalai_studio_plugin import CameraCatalogDefinition, CameraDeviceInfo, CameraFormat
from pydantic import ValidationError

from api.project_camera import _validate_catalog_camera
from cameras.registry import CameraCatalogRegistry, get_camera_catalog_registry
from main import app
from repositories.mappers.project_camera_mapper import ProjectCameraMapper
from schemas.project_camera import CameraAdapter, USBCameraPayload


@pytest.fixture
def catalog(monkeypatch):
    registry = CameraCatalogRegistry()
    registry.register_camera(
        CameraCatalogDefinition(
            type="custom",
            display_name="Custom",
            camera_payload=USBCameraPayload,
            camera_builder=Mock(),
            probe=SimpleNamespace(
                discover=AsyncMock(return_value=[CameraDeviceInfo({"id": "custom"}, "Custom Camera")]),
                query_formats=AsyncMock(return_value=[CameraFormat(640, 480, 30), CameraFormat(640, 480, 15)]),
            ),
        )
    )
    registry.register_camera(
        CameraCatalogDefinition(type="no_payload", display_name="No payload", camera_builder=Mock())
    )
    app.dependency_overrides[get_camera_catalog_registry] = lambda: registry
    monkeypatch.setattr("api.project_camera.get_camera_catalog_registry", lambda: registry)
    yield registry
    app.dependency_overrides.pop(get_camera_catalog_registry, None)


def test_catalog_lists_types_and_schemas_without_constructing_cameras(catalog):
    client = TestClient(app)
    entries = client.get("/api/cameras/catalog").json()
    assert next(entry for entry in entries if entry["type"] == "custom")["configurable"]
    assert not next(entry for entry in entries if entry["type"] == "genicam")["configurable"]
    assert not next(entry for entry in entries if entry["type"] == "no_payload")["configurable"]
    assert client.get("/api/cameras/catalog/no_payload/schema").status_code == 404
    schema = client.get("/api/cameras/catalog/custom/schema")
    assert schema.status_code == 200
    assert schema.json()["properties"]["width"]["minimum"] == 160
    catalog.get_definition("custom").camera_builder.assert_not_called()


def test_builtin_layouts_expose_only_the_previous_form_controls(catalog):
    client = TestClient(app)
    for driver in ("usb_camera", "realsense", "basler"):
        schema = client.get(f"/api/cameras/catalog/{driver}/schema").json()
        assert [control["kind"] for control in schema["x-physicalai-ui"]] == ["camera_device", "stream_profile"]
        assert schema["x-physicalai-ui"][1]["bind"] == {"width": "width", "height": "height", "fps": "fps"}
        assert {"width", "height", "fps"} <= schema["properties"].keys()

    ip_schema = client.get("/api/cameras/catalog/ipcam/schema").json()
    assert ip_schema["x-physicalai-ui"] == [{"kind": "field", "name": "url", "fingerprint_key": "url"}]
    assert ip_schema["x-physicalai-form-defaults"] == {"width": 640, "height": 480, "fps": 30, "url": ""}
    assert ip_schema["properties"]["fps"]["default"] == 25


def test_discovery_only_calls_the_selected_probe_and_groups_profiles(catalog):
    client = TestClient(app)
    response = client.get("/api/cameras/catalog/custom/discover?all=true")
    assert response.status_code == 200
    assert response.json()[0]["fingerprint"] == {"id": "custom"}
    catalog.get_definition("custom").probe.discover.assert_awaited_once_with(only_usable=False)
    response = client.get("/api/cameras/catalog/custom/formats", params={"fingerprint": '{"id":"custom"}'})
    assert response.json() == [{"width": 640, "height": 480, "fps": [15, 30]}]


def test_dynamic_camera_is_validated_and_round_trips_through_storage(catalog):
    camera = CameraAdapter.validate_python(
        {
            "driver": "custom",
            "name": "Custom",
            "hardware_name": "Custom",
            "fingerprint": {"id": "custom"},
            "payload": {"width": 640, "height": 480, "fps": 30},
        }
    )
    validated = _validate_catalog_camera(camera)
    assert ProjectCameraMapper.from_schema(ProjectCameraMapper.to_schema(validated)).payload == validated.payload
    with pytest.raises(ValidationError):
        _validate_catalog_camera(camera.model_copy(update={"payload": {"width": 1, "height": 480, "fps": 30}}))


def test_generic_fallback_does_not_bypass_known_driver_validation():
    with pytest.raises(ValidationError):
        CameraAdapter.validate_python(
            {
                "driver": "usb_camera",
                "name": "Invalid",
                "hardware_name": "USB",
                "fingerprint": {"id": "usb"},
                "payload": {"width": 1, "height": 480, "fps": 30},
            }
        )


@pytest.mark.parametrize("fingerprint", ["invalid", "[]", "{}", "null"])
def test_format_identity_validation(catalog, fingerprint):
    response = TestClient(app).get("/api/cameras/catalog/custom/formats", params={"fingerprint": fingerprint})
    assert response.status_code == 422
