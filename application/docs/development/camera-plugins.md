---
sidebar_position: 3
---

# Camera Plugins

Camera plugins add camera integrations to Physical AI Studio without requiring
changes to Studio itself. A plugin provides a Python entry point, one or more
`CameraCatalogDefinition` objects, and the code needed to discover devices,
query stream profiles, and build each camera driver.

This page covers installing and using camera plugins, then developing a plugin.
For how Runtime handles camera drivers, device identity, and `SharedCamera`, see
[Cameras](https://github.com/openvinotoolkit/physicalai/blob/main/docs/explanation/cameras.md).

## Install a Curated Plugin

Curated camera plugins are listed on Studio's **Plugins** page (for example,
**USB Camera Plugin**, **RealSense Camera Plugin**, **Basler Camera Plugin**,
and **IP Camera Plugin**).

1. Open **Plugins** from the main navigation.
2. Select **Install** next to the camera plugin you want to use.
3. Wait for the installation to finish.
4. Restart Studio when prompted.

The restart is required because Python entry points and the camera catalog are
loaded when the backend starts.

## Use a Plugin Camera

After the plugin has been installed and Studio has restarted:

1. Open a project.
2. Open **Cameras** and select **Add camera**.
3. Select the camera driver supplied by the plugin.
4. Pick a discovered device (or enter connection details), select a stream
   profile, verify the preview feed, and save the camera.

The camera picker and configuration form update automatically from the plugin's
catalog definition and Pydantic payload model.

## Install an Unofficial Plugin

Install an unofficial camera plugin directly into the backend environment:

```bash
cd application/backend
uv add physicalai-my-camera-plugin
uv sync
```

Install from Git:

```bash
cd application/backend
uv add "physicalai-my-camera-plugin @ git+https://github.com/example/physicalai-my-camera-plugin.git"
```

For a local editable plugin, add it from `application/backend`:

```bash
cd application/backend
uv add --editable ../../physicalai-my-camera-plugin
uv sync
```

Alternatively, test a local checkout without editing `pyproject.toml` using
`uv run --with-editable`; see [Contributing](contributing.md#testing-local-runtime-and-plugin-changes).

Restart Studio after installation. The plugin must declare the
`physicalai.studio.catalog_plugins` entry point. It appears in the camera picker
after restart, but does not appear on the **Plugins** page unless it is added to
Studio's curated manifest.

For Docker deployments, installing a package into a running container is not
persistent across rebuilds or image updates. Build the plugin into a custom
image or use a development setup.

## Plugin Structure

A minimal camera plugin has this structure:

```text
physicalai-my-camera-plugin/
├── pyproject.toml
├── README.md
├── src/
│   └── physicalai_my_camera_plugin/
│       ├── __init__.py
│       ├── _camera.py
│       └── studio_catalog.py
└── tests/
```

The packages in [`openvinotoolkit/physicalai/plugins/cameras`](https://github.com/openvinotoolkit/physicalai/tree/main/plugins/cameras)
(`physicalai-uvc-plugin`, `physicalai-realsense-plugin`,
`physicalai-basler-plugin`, and `physicalai-ip-camera-plugin`) provide complete
examples covering hardware discovery, stream-profile queries, and manual URL
streams.

Install the plugin SDK:

```bash
uv add physicalai-studio-plugin
```

Declare the Studio entry point in `pyproject.toml`:

```toml
[project.entry-points."physicalai.studio.catalog_plugins"]
my-camera = "physicalai_my_camera_plugin.studio_catalog:register_physicalai_studio_plugin"
```

## The `studio_catalog.py` Interface

The entry-point callable receives Studio's catalog registry (`CameraCatalogRegistry`,
or `CatalogRegistry` if the package registers both robots and cameras). Register
one `CameraCatalogDefinition` for each camera type:

```python
from __future__ import annotations

from typing import TYPE_CHECKING

from physicalai_studio_plugin import (
    CameraCatalogDefinition,
    CatalogCamera,
    camera_payload_ui,
)
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from physicalai.capture import Camera
    from physicalai_studio_plugin import CameraCatalogRegistry


class MyCameraPayload(BaseModel):
    width: int = Field(..., ge=160, le=4096, description="Frame width in pixels.")
    height: int = Field(..., ge=120, le=2160, description="Frame height in pixels.")
    fps: int = Field(..., ge=1, le=120, description="Frames per second.")

    model_config = ConfigDict(
        json_schema_extra=camera_payload_ui([
            {"kind": "camera_device"},
            {
                "kind": "stream_profile",
                "bind": {"width": "width", "height": "height", "fps": "fps"},
            },
        ])
    )


def build_my_camera(camera: CatalogCamera[MyCameraPayload]) -> Camera:
    # Keep hardware SDK imports lazy so catalog registration never opens devices.
    from ._camera import MyCamera

    payload = camera.payload
    return MyCamera(
        device=camera.fingerprint,
        width=payload.width,
        height=payload.height,
        fps=payload.fps,
    )


def register_physicalai_studio_plugin(registry: CameraCatalogRegistry) -> None:
    registry.register_camera(
        CameraCatalogDefinition(
            type="my_camera",
            display_name="My Camera",
            camera_payload=MyCameraPayload,
            camera_builder=build_my_camera,
            probe=MyCameraProbe(),
        )
    )
```

`CameraCatalogDefinition` fields have these responsibilities:

- `type`: stable, globally unique driver identifier persisted in Studio projects.
  Do not casually rename it.
- `display_name`: human-readable name shown in the Studio UI.
- `camera_payload`: Pydantic model defining this camera type's configuration.
- `camera_builder`: **synchronous** callable receiving `CatalogCamera[Payload]`
  (with `.type`, `.fingerprint`, and `.payload`) and returning a plain,
  unconnected `physicalai.capture.Camera`.
- `probe`: optional `CameraProbe` for hardware discovery, supported stream
  profiles, and online checks.

Key rules for `camera_builder`:

- **Do not probe or open hardware** inside `camera_builder` or during module
  import.
- **Return the plain driver**, not `SharedCamera`. Studio owns the shared
  publisher process and wraps the driver using `Config.from_instance(...)`.
- **Decorate the camera class with `@export_config`** from `physicalai.config`
  so Studio can serialize its construction recipe for both `SharedCamera` and
  exported `runtime.yaml` files.

The full SDK reference is in
[`openvinotoolkit/physicalai/plugins/physicalai-studio-plugin/README.md`](https://github.com/openvinotoolkit/physicalai/blob/main/plugins/physicalai-studio-plugin/README.md).

## Device Discovery and Stream Profiles (`CameraProbe`)

Implement `CameraProbe` structurally when your camera supports hardware
discovery or querying supported resolutions and frame rates:

```python
import asyncio
from typing import Any

from physicalai_studio_plugin import CameraDeviceInfo, CameraFormat, CameraProbe


class MyCameraProbe(CameraProbe[MyCameraPayload]):
    async def discover(self, *, only_usable: bool = True) -> list[CameraDeviceInfo]:
        def _discover() -> list[CameraDeviceInfo]:
            from ._camera import MyCamera

            return [
                CameraDeviceInfo(
                    fingerprint=device.hardware_payload,
                    hardware_name=device.name,
                )
                for device in MyCamera.discover(only_usable=only_usable)
                if device.hardware_payload
            ]

        return await asyncio.to_thread(_discover)

    async def query_formats(
        self,
        fingerprint: dict[str, Any],
        payload: MyCameraPayload | None = None,
    ) -> list[CameraFormat]:
        from ._camera import MyCamera

        profiles = await asyncio.to_thread(MyCamera.query_formats, fingerprint)
        return [CameraFormat(width=w, height=h, fps=fps) for w, h, fps in profiles]

    async def is_online(
        self,
        fingerprint: dict[str, Any],
        payload: MyCameraPayload,
    ) -> bool:
        from ._camera import MyCamera

        return await asyncio.to_thread(MyCamera.is_online, fingerprint)
```

- `discover(only_usable=True)` returns `CameraDeviceInfo(fingerprint, hardware_name)`
  records without starting capture streams; `only_usable=False` includes devices
  currently in use.
- `query_formats(fingerprint, payload)` returns `CameraFormat(width, height, fps)`
  stream profiles for the selected device.
- `is_online(fingerprint, payload)` checks whether the saved fingerprint still
  resolves to an attached device.
- Offload blocking SDK calls with `asyncio.to_thread(...)` so the backend event
  loop stays responsive.

Omit `probe` for manual-endpoint cameras (such as IP/RTSP streams) that do not
support local hardware discovery.

## Using a Camera Plugin With the Physical AI Runtime

Your `camera_builder` returns a standard `physicalai.capture.Camera` driver
decorated with `@export_config`. Studio uses `Config.from_instance(...)` to:

1. Hand the camera's construction recipe to a `SharedCamera` publisher process
   during previews, recording, and in-app inference.
2. Serialize the camera into `runtime.yaml` when you export an environment or
   model deployment bundle for `physicalai run`.

Install the same camera plugin package in the Physical AI Runtime environment
before running the downloaded `runtime.yaml`.

## Render the Camera Form

Studio generates the camera form from the Pydantic payload model's JSON Schema.
Standard Pydantic metadata (`title`, `description`, `default`, `enum`, bounds)
controls labels, help text, and validation.

Use `camera_field_ui(...)` for field-level options (required override, advanced
visibility, contextual help) and `camera_payload_ui(...)` for explicit form
layout. Supported item kinds:

- `camera_device`: renders Studio's discovered-camera device picker (populates
  `fingerprint`).
- `stream_profile`: renders Studio's resolution and FPS pickers and writes into
  the payload fields specified by `bind` (`{"width": ..., "height": ..., "fps": ...}`).
- `field`: places a payload field. For manual cameras without `camera_device`,
  pass `"fingerprint_key": "<key>"` so Studio mirrors that field's value into
  `camera.fingerprint` (for example, `{"kind": "field", "name": "url", "fingerprint_key": "url"}`).
- `section`: groups items under an optional heading.
- `info`: renders read-only guidance or warnings.

Pass `form_defaults={...}` to `camera_payload_ui(...)` to seed Studio's new-camera
form without altering the Pydantic payload model's defaults:

```python
model_config = ConfigDict(
    json_schema_extra=camera_payload_ui(
        [{"kind": "field", "name": "url", "fingerprint_key": "url"}],
        form_defaults={"width": 640, "height": 480, "fps": 30, "url": ""},
    )
)
```

Studio validates `camera_payload_ui(...)` metadata during catalog registration.
Call `validate_camera_payload_ui(MyCameraPayload)` in your plugin's unit tests
to catch invalid bindings or field references before publishing.

## Add a Plugin to the Plugins Page

The entry point controls runtime discovery. The curated manifest controls what
appears on Studio's **Plugins** page and what the UI is allowed to install.

Add a reviewed entry to `application/backend/src/plugins/manifest.json`:

```json
{
  "id": "physicalai-my-camera-plugin",
  "name": "My Camera Plugin",
  "description": "Integration for My Camera.",
  "repo_url": "https://github.com/example/physicalai-my-camera-plugin",
  "install_source": "physicalai-my-camera-plugin>=0.1.0",
  "cameras": [
    {
      "type": "my_camera",
      "display_name": "My Camera"
    }
  ]
}
```

The `id` must match the Python distribution name, and `install_source` must be a
valid, reviewed requirement passed to `uv`. Restart the backend after editing
the manifest.

## Testing

Verify entry-point registration and payload UI schema validation in your plugin
tests without requiring attached hardware:

```python
from physicalai_studio_plugin import CameraCatalogDefinition, validate_camera_payload_ui


def test_camera_plugin_registration() -> None:
    from physicalai_my_camera_plugin.studio_catalog import (
        MyCameraPayload,
        register_physicalai_studio_plugin,
    )

    validate_camera_payload_ui(MyCameraPayload)

    registered: list[CameraCatalogDefinition] = []

    class _FakeRegistry:
        def register_camera(self, definition: CameraCatalogDefinition) -> None:
            registered.append(definition)

    register_physicalai_studio_plugin(_FakeRegistry())
    assert [d.type for d in registered] == ["my_camera"]
```

## Troubleshooting

### The plugin is installed but its cameras are missing

Restart Studio. Entry points and the catalog are loaded at backend startup.
Verify the `physicalai.studio.catalog_plugins` entry-point group, import path,
and that `register_physicalai_studio_plugin` calls `registry.register_camera(...)`.

### The plugin is missing from the Plugins page

Manual `uv add` installation does not add a plugin to the curated UI. Add a
reviewed entry to `application/backend/src/plugins/manifest.json`.

### Building the camera fails with `ConfigError`

Decorate your `physicalai.capture.Camera` subclass with `@export_config` from
`physicalai.config` so `Config.from_instance(...)` can serialize its
construction recipe for `SharedCamera` and runtime exports.

### Saving or opening a manual camera fails with `Camera must be reselected`

Studio requires a non-empty `camera.fingerprint`. For cameras without a
`camera_device` picker, set `"fingerprint_key"` on a required field in
`camera_payload_ui(...)` so Studio populates `fingerprint` from that field.

### Registration fails with a duplicate camera type

Choose a globally unique, stable `CameraCatalogDefinition.type`. A failed plugin
registration is rolled back atomically so half-registered definitions are not
left behind.

### The plugin disappears after a Docker rebuild

Packages installed into a running container are not persistent. Build them into
a custom image or use a development setup.
