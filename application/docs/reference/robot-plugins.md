---
sidebar_position: 3
---

# Robot plugins

Contract and curated catalog reference for Physical AI Studio robot plugins (`physicalai-studio-plugin`). For step-by-step installation, see [Plugins](../how-to/plugins.md); for authoring walkthroughs, see [Robot plugins development](../development/robot-plugins.md).

## Entry point and registration

Studio discovers plugins at backend startup from the Python entry-point group `physicalai.studio.catalog_plugins`:

```toml
[project.entry-points."physicalai.studio.catalog_plugins"]
my-robot = "physicalai_my_robot_plugin.studio_catalog:register_physicalai_studio_plugin"
```

- The entry-point callable receives `RobotCatalogRegistry` (or `CatalogRegistry` when registering both robots and cameras) and calls `registry.register_robot(definition)`.
- Duplicate `type` values raise `ValueError`.
- Registration is atomic per entry point: if an entry point raises an exception, Studio rolls back all robot and camera types registered by that entry point.
- Robot drivers returned by `robot_builder` must be decorated with `@export_config` (`physicalai.config`) so Studio can serialize them via `Config.from_instance(...)` for `SharedRobot` and `runtime.yaml` exports.

## `RobotCatalogDefinition`

| Field | Type | Required | Responsibility |
| ----- | ---- | -------- | -------------- |
| `type` | `str` | Yes | Globally unique, stable identifier persisted in Studio projects and API paths |
| `display_name` | `str` | Yes | Human-readable label shown in the Studio UI |
| `role` | `"follower" \| "leader"` | Yes | Follower executes actions; leader supplies teleoperation input |
| `robot_builder` | `async (CatalogRobot[P], CatalogRobotFactory) -> Robot` | No | Async builder returning an unconnected `physicalai.robot.interface.Robot` driver |
| `robot_payload` | `type[BaseModel]` | No | Pydantic configuration model used for validation and form generation |
| `probe` | `RobotProbe[P]` | No | Structural protocol (`discover`, `identify`, `is_online`) for hardware checks |
| `asset` | `RobotAsset` | No | URDF path, package map, joint map, and root resolver for 3D preview |
| `zero_calibration` | `RobotZeroCalibration[R]` | No | Guided zero-pose calibration (`instructions`, `release`, `set_zero`, `zero_tolerance_deg`) |
| `simulation` | `SimulationLaunch[P]` | No | Subprocess launch contract, scenes, seeds, standalone argv, and optional `AutopilotSpec` |

`adapter_options` (`RobotAdapterOptions`) is deprecated and ignored by Studio; new plugins should not set it.

## Payload UI schema (`robot_payload_ui` / `robot_field_ui`)

Use `robot_field_ui(...)` on `Field(..., json_schema_extra=...)` for per-field overrides (`required`, `advanced_configuration`, `info`) and `robot_payload_ui([...])` on `ConfigDict(json_schema_extra=...)` for explicit layout. Validate definitions in tests with `validate_robot_payload_ui(PayloadModel)`.

| Item `kind` | Purpose |
| ----------- | ------- |
| `section` | Groups nested UI items under an optional heading |
| `field` | Renders a standard Pydantic payload field |
| `connection` | Renders Studio's serial-device selector and owns its `bind` fields (`connection`, `serial_number`) |
| `ip_address` | Renders Studio's IP address input for a string field |
| `calibration` | Renders Studio's calibration JSON upload control for an object field |
| `info` | Renders read-only guidance or warnings |

## Curated robot plugins

Curated plugins are declared in `application/backend/src/plugins/manifest.json` and appear on Studio's **Plugins** page:

| Package ID | Default install | Registered robot types |
| ---------- | --------------- | ---------------------- |
| `physicalai-so101-plugin` | Yes | `SO101_Follower`, `SO101_Leader`, `BimanualSO101_Follower`, `BimanualSO101_Leader` |
| `physicalai-trossen-plugin` | Yes (Linux/macOS) | `Trossen_WidowXAI_Follower`, `Trossen_WidowXAI_Leader`, `Trossen_Bimanual_WidowXAI_Follower`, `Trossen_Bimanual_WidowXAI_Leader` |
| `physicalai-rebot-b601-plugin` | Curated (installable) | `ReBot_B601_DM_Follower`, `ReBot_B601_RS_Follower` |
| `physicalai-stararm-plugin` | Curated (installable) | `StarArm_102_LD_Leader`, `StarArm_102_HD_Leader`, `StarArm_102_FL_Follower` |
| `physicalai-openarm-plugin` | Curated (installable) | `OpenArm_Follower`, `OpenArm_Leader`, `BimanualOpenArm_Follower`, `BimanualOpenArm_Leader` |
| `physicalai-mujoco-plugin` | Curated / `--extra mujoco` | Discovered at runtime (MuJoCo simulation scenarios) |
| `physicalai-lerobot-plugin` | Curated (installable) | Discovered at runtime from LeRobot |

## Related

- [Robot plugins development](../development/robot-plugins.md)
- [Robot plugin architecture](../explanation/robot-plugin-architecture.md)
- [Camera plugins reference](camera-plugins.md)
- [`physicalai-studio-plugin` SDK reference](https://github.com/openvinotoolkit/physicalai/blob/main/plugins/physicalai-studio-plugin/README.md)
