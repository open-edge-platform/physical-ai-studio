"""Schema-driven camera APIs with installed plugins and mocked hardware."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from physicalai_studio_plugin import CameraCatalogDefinition, CameraDeviceInfo, CameraFormat
from pydantic import BaseModel, Field, ValidationError

from api.project_camera import _validate_catalog_camera
from cameras.registry import CameraCatalogRegistry
from main import app
from plugins.catalog_registry import get_camera_catalog_registry
from repositories.mappers.project_camera_mapper import ProjectCameraMapper
from schemas.project_camera import CameraAdapter


class FakeCameraPayload(BaseModel):
    width: int = Field(..., ge=160)
    height: int = Field(..., ge=120)
    fps: int = Field(..., ge=1)


@pytest.fixture
def catalog(monkeypatch):
    registry = CameraCatalogRegistry()
    registry.register_camera(
        CameraCatalogDefinition(
            type="custom",
            display_name="Custom",
            camera_payload=FakeCameraPayload,
            camera_builder=Mock(),
            probe=SimpleNamespace(
                discover=AsyncMock(return_value=[CameraDeviceInfo({"id": "custom"}, "Custom Camera")]),
                query_formats=AsyncMock(return_value=[CameraFormat(640, 480, 30), CameraFormat(640, 480, 15)]),
            ),
        )
    )
    registry.register_camera(
        CameraCatalogDefinition(
            type="other",
            display_name="Other",
            camera_payload=FakeCameraPayload,
            camera_builder=Mock(),
            probe=SimpleNamespace(discover=AsyncMock(return_value=[])),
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
    assert not next(entry for entry in entries if entry["type"] == "no_payload")["configurable"]
    assert client.get("/api/cameras/catalog/no_payload/schema").status_code == 404
    schema = client.get("/api/cameras/catalog/custom/schema")
    assert schema.status_code == 200
    assert schema.json()["properties"]["width"]["minimum"] == 160
    catalog.get_definition("custom").camera_builder.assert_not_called()


def test_catalog_orders_discoverable_entries_before_manual_alphabetically(catalog):
    catalog.register_camera(
        CameraCatalogDefinition(
            type="manual_a",
            display_name="Alpha Manual",
            camera_payload=FakeCameraPayload,
            camera_builder=Mock(),
        )
    )
    client = TestClient(app)
    entries = client.get("/api/cameras/catalog").json()
    assert entries == sorted(
        entries,
        key=lambda entry: (not entry["discoverable"], entry["display_name"].lower(), entry["type"]),
    )
    discoverable_indices = [i for i, entry in enumerate(entries) if entry["discoverable"]]
    manual_indices = [i for i, entry in enumerate(entries) if not entry["discoverable"]]
    assert discoverable_indices and manual_indices
    assert max(discoverable_indices) < min(manual_indices)


def test_discovery_only_calls_the_selected_probe(catalog):
    client = TestClient(app)
    response = client.get("/api/cameras/catalog/custom/discover?all=true")
    assert response.status_code == 200
    assert response.json()[0]["fingerprint"] == {"id": "custom"}
    catalog.get_definition("custom").probe.discover.assert_awaited_once_with(only_usable=False)
    catalog.get_definition("other").probe.discover.assert_not_awaited()


@pytest.mark.parametrize("all_devices", [True, False])
def test_hardware_discovery_includes_custom_cameras_even_if_another_probe_fails(catalog, all_devices):
    catalog.get_definition("other").probe.discover.side_effect = ImportError("SDK unavailable")
    probe = catalog.get_definition("custom").probe
    probe.discover.return_value.append(CameraDeviceInfo({}, "Missing fingerprint"))

    response = TestClient(app).get("/api/hardware/cameras", params={"all": str(all_devices).lower()})

    assert response.status_code == 200
    assert response.json() == [
        {
            "driver": "custom",
            "name": "Custom Camera",
            "fingerprint": {"id": "custom"},
            "default_stream_profile": {"width": 640, "height": 480, "fps": 30},
        }
    ]
    probe.discover.assert_awaited_once_with(only_usable=not all_devices)


@pytest.mark.parametrize("url", ["/api/cameras/catalog/custom/formats", "/api/cameras/supported_formats/custom"])
def test_both_format_routes_use_the_catalog_probe(catalog, url):
    response = TestClient(app).get(url, params={"fingerprint": '{"id":"custom"}'})
    assert response.status_code == 200
    assert response.json() == [{"width": 640, "height": 480, "fps": [15, 30]}]
    catalog.get_definition("custom").probe.query_formats.assert_awaited_once_with({"id": "custom"})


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


def test_generic_fallback_does_not_bypass_known_driver_validation(catalog):
    with pytest.raises(ValidationError):
        _validate_catalog_camera(
            CameraAdapter.validate_python(
                {
                    "driver": "custom",
                    "name": "Invalid",
                    "hardware_name": "Custom",
                    "fingerprint": {"id": "custom"},
                    "payload": {"width": 1, "height": 480, "fps": 30},
                }
            )
        )


@pytest.mark.parametrize("fingerprint", ["invalid", "[]", "{}", "null"])
def test_format_identity_validation(catalog, fingerprint):
    response = TestClient(app).get("/api/cameras/catalog/custom/formats", params={"fingerprint": fingerprint})
    assert response.status_code == 422
    catalog.get_definition("custom").probe.query_formats.assert_not_awaited()


def test_probe_rejects_malformed_fingerprint(catalog):
    catalog.get_definition("custom").probe.query_formats.side_effect = ValueError("Missing serial number")
    response = TestClient(app).get("/api/cameras/catalog/custom/formats", params={"fingerprint": '{"id":"custom"}'})
    assert response.status_code == 422
    assert response.json()["detail"] == "Missing serial number"
