---
sidebar_position: 4
---

# Camera plugins

Contract and curated catalog reference for Physical AI Studio camera plugins (`physicalai-studio-plugin`). For step-by-step installation, see [Plugins](../how-to/plugins.md); for authoring walkthroughs, see [Camera plugins development](../development/camera-plugins.md).

## Entry point and registration

Camera plugins share the `physicalai.studio.catalog_plugins` entry-point group:

```toml
[project.entry-points."physicalai.studio.catalog_plugins"]
my-camera = "physicalai_my_camera_plugin.studio_catalog:register_physicalai_studio_plugin"
```

- The entry-point callable receives `CameraCatalogRegistry` (or `CatalogRegistry` when registering both robots and cameras) and calls `registry.register_camera(definition)`.
- Duplicate `type` values raise `ValueError`; registration is atomic per entry point.
- `camera_builder` is **synchronous** and must return a plain, unconnected `physicalai.capture.Camera` without probing hardware (keep capture SDK imports lazy).
- Camera classes must be decorated with `@export_config` (`physicalai.config`) so Studio can pass `Config.from_instance(...)` to `SharedCamera` and serialize `runtime.yaml`.
- Studio requires a non-empty `camera.fingerprint` before building a camera (`Camera must be reselected` if missing).

## `CameraCatalogDefinition`

| Field | Type | Required | Responsibility |
| ----- | ---- | -------- | -------------- |
| `type` | `str` | Yes | Globally unique, stable driver identifier persisted in Studio projects |
| `display_name` | `str` | Yes | Human-readable label shown in the Studio UI |
| `camera_builder` | `(CatalogCamera[P]) -> Camera` | No | Synchronous builder returning an unconnected `physicalai.capture.Camera` |
| `camera_payload` | `type[BaseModel]` | No | Pydantic configuration model used for validation and form generation |
| `probe` | `CameraProbe[P]` | No | Optional async discovery, format querying, and online-status checks |

### `CameraProbe` and supporting types

| Symbol | Signature / Fields | Responsibility |
| ------ | ------------------ | -------------- |
| `CatalogCamera[P]` | `type: str`, `fingerprint: dict[str, object]`, `payload: P` | Typed descriptor passed to `camera_builder` |
| `CameraDeviceInfo` | `fingerprint: dict[str, object]`, `hardware_name: str` | Device record returned by `CameraProbe.discover(only_usable=True)` |
| `CameraFormat` | `width: int`, `height: int`, `fps: int` | Stream profile returned by `CameraProbe.query_formats(fingerprint, payload)` |
| `CameraProbe.is_online` | `async (fingerprint, payload) -> bool` | Checks whether the saved fingerprint still resolves to an attached device |

## Payload UI schema (`camera_payload_ui` / `camera_field_ui`)

Use `camera_field_ui(...)` on `Field(..., json_schema_extra=...)` for per-field overrides and `camera_payload_ui([...], form_defaults={...})` on `ConfigDict(json_schema_extra=...)` for form layout. Studio validates metadata on registration; validate in plugin tests with `validate_camera_payload_ui(PayloadModel)`.

| Item `kind` | Purpose |
| ----------- | ------- |
| `camera_device` | Renders Studio's discovered-device picker and populates `camera.fingerprint` |
| `stream_profile` | Renders resolution/FPS pickers and writes into payload fields via `bind` (`width`, `height`, `fps`) |
| `field` | Renders a payload field; supports `fingerprint_key` to populate `camera.fingerprint` for manual cameras (e.g. stream URLs) |
| `section` | Groups nested UI items under an optional heading |
| `info` | Renders read-only guidance or warnings |

## Curated camera plugins

Curated camera plugins are declared in `application/backend/src/plugins/manifest.json` and appear on Studio's **Plugins** page:

| Package ID | Registered camera `type` | Display name | Notes |
| ---------- | ------------------------ | ------------ | ----- |
| `physicalai-uvc-plugin` | `usb_camera` | USB Camera | Local USB/V4L2 cameras with hardware discovery and stream-profile probing |
| `physicalai-realsense-plugin` | `realsense` | RealSense | Intel RealSense cameras |
| `physicalai-basler-plugin` | `basler` | Basler | Basler industrial cameras |
| `physicalai-ip-camera-plugin` | `ipcam` | IP Camera | Manual RTSP/HTTP streams; also used by simulation cameras |

## Related

- [Camera plugins development](../development/camera-plugins.md)
- [Robot plugins reference](robot-plugins.md)
- [Runtime cameras explanation](https://github.com/openvinotoolkit/physicalai/blob/main/docs/explanation/cameras.md)
- [`physicalai-studio-plugin` SDK reference](https://github.com/openvinotoolkit/physicalai/blob/main/plugins/physicalai-studio-plugin/README.md)
