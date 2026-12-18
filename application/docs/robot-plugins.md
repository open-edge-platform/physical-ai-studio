# Robot Plugins

Robot plugins add robots to Physical AI Studio without requiring changes to
Studio itself. A plugin provides a Python entry point, one or more catalog
definitions, and the code needed to build and connect each robot.

This page covers installing and using plugins, then developing a plugin. For the
internal design and lifecycle, see [Robot Plugin Architecture](./explanation/robot-plugin-architecture.md).

## Install a Curated Plugin

Curated plugins are listed on Studio's **Plugins** page.

1. Open **Plugins** from the main navigation.
2. Select **Install** next to the plugin you want to use.
3. Wait for the installation to finish.
4. Restart Studio when prompted.

The restart is required because Python entry points and the robot catalog are
loaded when the backend starts.

[//]: # "Screenshot suggestion: Plugins page showing available and installed plugin rows with an Install button."
[//]: # "Screenshot suggestion: Plugin installation progress followed by the restart-required prompt."

## Use A Plugin Robot

After the plugin has been installed and Studio has restarted:

1. Open a project.
2. Open **Robots** and select **Add robot**.
3. Select the follower or leader robot type supplied by the plugin.
4. Complete the configuration form and save the robot.

The robot picker and robot form are automatically updated after installation
and restart. The form is generated from the plugin's catalog definition and
payload model, so different robot types can expose different configuration
fields and connection controls.

A **follower** executes actions during teleoperation or inference. A **leader**
provides input for teleoperation.

[//]: # "Screenshot suggestion: Robot type picker showing a newly available plugin robot after restart."
[//]: # "Screenshot suggestion: Plugin-provided robot configuration form with a connection selector and advanced options."

## Install An Unofficial Plugin

An unofficial plugin can be installed directly into the backend environment.
This is useful for private integrations, experiments, and plugins that have not
been added to Studio's curated list.

From the Studio repository:

```bash
cd application/backend
uv add physicalai-my-robot-plugin
uv sync
```

Install from Git:

```bash
cd application/backend
uv add "physicalai-my-robot-plugin @ git+https://github.com/example/physicalai-my-robot-plugin.git"
```

For a local editable plugin, add it directly from the backend directory:

```bash
cd application/backend
uv add --editable ../../physicalai-my-robot-plugin
uv sync
```

This adds the dependency and its path source to `pyproject.toml`. You can also
write the equivalent source override manually:

```toml
[tool.uv.sources]
physicalai-my-robot-plugin = { path = "../../physicalai-my-robot-plugin", editable = true }
```

Then run `uv sync` and restart Studio. Direct installation still requires the
plugin to declare the `physicalai.studio.catalog_plugins` entry point. It will
appear in the robot picker after restart, but it will not appear on the
**Plugins** page unless it is added to Studio's curated manifest.

For Docker deployments, installing a package into a running container is not a
persistent deployment method. Rebuilding or replacing the container can remove
the package. Use a custom image or a development setup when the plugin must
survive container replacement.

## Plugin Structure

A minimal plugin can have this structure:

```text
physicalai-my-robot-plugin/
├── pyproject.toml
├── README.md
├── src/
│   └── physicalai_my_robot_plugin/
│       ├── __init__.py
│       └── studio_catalog.py
├── urdf/                    # optional robot models and meshes
└── tests/
```

The packages in [`openvinotoolkit/physicalai/packages`][physicalai-packages]
contain complete examples. They demonstrate multiple robot types, serial
discovery, payload validation, URDF assets, and driver builders.

[physicalai-packages]: https://github.com/openvinotoolkit/physicalai/tree/main/packages

Install the SDK used by a plugin with:

```bash
uv add physicalai-studio-plugin
```

Declare the Studio entry point in `pyproject.toml`:

```toml
[project.entry-points."physicalai.studio.catalog_plugins"]
my-robot = "physicalai_my_robot_plugin.studio_catalog:register_physicalai_studio_plugin"
```

## The `studio_catalog.py` Interface

The entry-point callable receives Studio's catalog registry. Register one
`RobotCatalogDefinition` for every robot type:

```python
from typing import Any

from physicalai_studio_plugin import (
    CatalogRobot,
    CatalogRobotFactory,
    RobotCatalogDefinition,
)
from physicalai.robot.interface import Robot
from pydantic import BaseModel


class MyRobotPayload(BaseModel):
    connection_string: str = ""


async def build_my_robot(
    robot: CatalogRobot[MyRobotPayload],
    factory: CatalogRobotFactory,
) -> Robot:
    # Resolve the configured connection and return a Physical AI Robot.
    raise NotImplementedError


def register_physicalai_studio_plugin(registry: Any) -> None:
    registry.register_robot(
        RobotCatalogDefinition(
            type="MyRobot_Follower",
            display_name="My Robot Follower",
            role="follower",
            robot_payload=MyRobotPayload,
            robot_builder=build_my_robot,
        )
    )
```

The example shows the important contract; a real plugin should implement the
builder rather than raise `NotImplementedError`. Add a `RobotProbe` when the
robot supports discovery, identification, or online-status checks.

`RobotCatalogDefinition` fields have these responsibilities:

- `type`: stable, globally unique identifier persisted in Studio projects.
- `display_name`: human-readable name shown in the UI.
- `role`: `follower` or `leader`.
- `robot_payload`: Pydantic model defining configuration data.
- `robot_builder`: async callable that returns a Physical AI robot driver.
- `probe`: optional discovery, identification, and online-status implementation.
- `asset`: optional URDF, mesh, and joint-map information.
- `adapter_options`: optional control and effort-forwarding behavior.
- `zero_calibration`: optional zero-pose calibration Studio runs when the robot is added.

The `type` value must not be casually renamed. It is stored in project data and
must remain unique across all installed plugins.

The full SDK reference is in
[`openvinotoolkit/physicalai/plugins/physicalai-studio-plugin/README.md`](https://github.com/openvinotoolkit/physicalai/blob/main/plugins/physicalai-studio-plugin/README.md).

## Offer Zero-Pose Calibration

Some arms are calibrated by storing a zero pose on their motors rather than in a
calibration file. Set `zero_calibration` on the definition to have Studio run a
guided calibration when the robot is added:

```python
import asyncio

from physicalai_studio_plugin import RobotZeroCalibration


async def release(robot: MyRobot) -> None:
    await asyncio.to_thread(robot.disable_torque)


async def set_zero(robot: MyRobot) -> None:
    await asyncio.to_thread(robot.set_zero_position)


zero_calibration = RobotZeroCalibration(
    instructions="Move the arm to its rest pose and close the gripper.",
    release=release,
    set_zero=set_zero,
)
```

After **Begin Calibration**, Studio builds the driver with `robot_builder`,
connects to it directly, and calls `release` so the arm can be moved by hand.
It shows `instructions` (beside a live 3D view when the robot type has a
`RobotAsset`), calls `set_zero` when the user
confirms the pose, and checks that every joint reads within
`zero_tolerance_deg` of zero before the robot can be saved. Users can skip the
step for an arm that is already calibrated. Calibration needs exclusive access
to the arm, so stop any session using it first.

## Offer A Home Pose

For joints such as a slow gripper, expose `hold_command_mask` with one boolean
per joint in driver order. A true entry keeps the last command when control
stops, even when no home pose is configured.

A driver can give its robot a home pose by exposing `home_positions`: one value
per entry of `joint_names`, in the same order and units as its observations and
actions, or `None` for no home pose. Use NaN for a joint the pose leaves where
it is, such as a gripper. Studio never sends such a joint to a measured value:
when a control stops or the arm goes home, it keeps its last command.

For independent gripper motion, expose `pre_home_positions` (NaN for
unchanged joints) and an async `prepare_home()` that dispatches the hand
command and then awaits confirmation. Studio starts the trajectory without
waiting for confirmation and reports failures without interrupting homing.
The FR3's **Open gripper while homing** option is on by default for both
Send To Home Pose and Auto-home. **Held objects may drop along the path.**
Turning it off keeps the last hand command. A plain stop does not open the hand.

```python
import numpy as np


class MyRobot:
    @property
    def home_positions(self) -> np.ndarray | None:
        return np.array([0.0, -45.0, 90.0, np.nan])
```

Studio reads it from the driver `robot_builder` returns, so take the pose from
the robot's payload to let users set it in the robot form. For a follower with a
home pose, the session shows an **Auto-home** switch under **Teleoperate**.
While it is on, switching teleoperation off moves the follower to the pose
instead of holding it where it is; switching Auto-home off stops a move that is
under way. The record screen's **Send To Home Pose** button starts the same move
at any time outside an episode, and ends teleoperation if it is on.

The switch starts switched off. A driver that also exposes `auto_home` as `True`
has it start switched on, so take that from the robot's payload as well to let
users choose the default in the robot form:

```python
class MyRobot:
    @property
    def auto_home(self) -> bool:
        return True
```

The move is a straight line in joint space with no collision checking, slow
enough that the joint with the furthest to go moves 15 units a second. Choose a
pose the robot can reach safely from anywhere in its workspace.

## Apply Saved Settings While Connected

When a robot is saved while a runtime session uses it, the session builds a
driver from the saved settings and compares it with the one that is running.
Studio checks that the robot still supports its assigned role. A settings
notice does not replace the live viewer. If a live update times out, reload
the environment before starting control or homing: the driver may have
already started applying the change.

Deferred settings, including the home pose, stay separate from the active
robot until a successful reload. Saving the original settings cancels a
pending change. A follower can
take some of them sooner, without reconnecting, by exposing `apply_settings`:

```python
from collections.abc import Mapping
from typing import Any


class MyRobot:
    def apply_settings(self, config: Mapping[str, Any]) -> bool:
        ...
```

`config` is the `physicalai.config` dictionary of the driver built from the
saved settings: its `class_path` and `init_args`. Return `True` once the
connected driver runs with all of them. Return `False`, having changed nothing,
if it has to be reconnected; the session then asks the user to reload the
environment. A driver without the method is always reconnected.

Studio only calls it while nothing moves the follower: no control is running
and it is not on its way home. It is called in the robot worker, between two
ticks of its loop, so keep it short.

## Using A Robot Plugin With The Physical AI Runtime

A Studio plugin builds and returns a standard `physicalai.robot.interface.Robot`
driver. When you download an environment's runtime configuration for
teleoperation, or download a model export with its runtime recipe, Studio
serializes that driver into `runtime.yaml`. The resulting configuration can be
run with `physicalai run` on a machine with the plugin package installed.

Install the same plugin distribution in the Physical AI Runtime environment
before running the downloaded configuration.

## Render The Robot Form

Studio renders a plugin's robot form from the Pydantic payload model's JSON
Schema. Standard Pydantic metadata provides most of the UI:

- `title` becomes a field label.
- `description` becomes help text.
- `default` pre-fills a value.
- `enum` renders a selection control.
- Required fields and validation come from the model.
- Nested Pydantic models render recursively.

Use `robot_field_ui(...)` for Studio-specific field behavior, including required
override, advanced field visibility, and contextual help:

```python
from physicalai_studio_plugin import robot_field_ui
from pydantic import Field

timeout: float = Field(
    default=10.0,
    json_schema_extra=robot_field_ui(
        {
            "required": True,
            "info": {
                "title": "Timeout",
                "description": "Maximum wait time (seconds) before the operation fails.",
                "link_url": "https://example.com/docs/timeouts",
                "variant": "info",
            },
        }
    ),
)
```

The `info` object renders a `ContextualHelp` control next to the field and
supports:

- `description` (required): body text shown in the help popover.
- `title` (optional): heading shown above the description.
- `link_url` (optional): when present, Studio shows a **Learn more** external link.
- `variant` (optional): contextual-help style (`info` or `help`).

Use `robot_payload_ui(...)` when fields need ordering, sections, guidance, or a
first-party connection control. The supported item kinds are:

- `section`: groups items under an optional heading.
- `field`: places a normal payload field.
- `connection`: renders Studio's serial-device selector and owns its bindings.
- `ip_address`: renders Studio's IP address control for a string field.
- `calibration`: renders Studio's calibration JSON upload control for an object field.
- `info`: renders read-only guidance or warnings.

Field-like UI items (`field`, `connection`, `ip_address`, `calibration`) can
also include an `info` object to render contextual help next to the control.
If both item-level `info` and field-level `robot_field_ui(...).info` are
provided, item-level `info` takes precedence.

```python
from physicalai_studio_plugin import robot_payload_ui
from pydantic import BaseModel, ConfigDict


class MyRobotPayload(BaseModel):
    connection_string: str = ""
    serial_number: str = ""

    model_config = ConfigDict(
        json_schema_extra=robot_payload_ui(
            [
                {
                    "kind": "connection",
                    "label": "Select robot",
                    "device_discovery": True,
                    "bind": {
                        "connection": "connection_string",
                        "serial_number": "serial_number",
                    },
                },
            ]
        )
    )
```

Connection bindings are relative to the payload model that declares them. A
nested payload should define its own connection metadata instead of using a
dotted path such as `left_arm.connection_string`.

Explicit UI items customize only the fields they place or own. Fields that are
not mentioned continue to render automatically from JSON Schema.

[//]: # "Screenshot suggestion: Plugin form showing a connection item, a section, an advanced-options switch, and inline information text."

## Add A Plugin To The Plugins Page

The entry point controls runtime discovery. The curated manifest controls what
appears on Studio's **Plugins** page and what the UI is allowed to install.

Add a reviewed entry to
`application/backend/src/plugins/manifest.json`:

```json
{
  "id": "physicalai-my-robot-plugin",
  "name": "My Robot Plugin",
  "description": "Integration for My Robot.",
  "repo_url": "https://github.com/example/physicalai-my-robot-plugin",
  "install_source": "physicalai-my-robot-plugin>=0.1.0",
  "robots": [
    {
      "type": "MyRobot_Follower",
      "display_name": "My Robot Follower",
      "role": "follower"
    }
  ]
}
```

The `id` must match the Python distribution name. `install_source` is the
requirement passed to `uv`; it must be a valid and reviewed package, Git, or
path source. The manifest's robot list supplies user-facing information before
installation. A plugin such as LeRobot can discover additional definitions at
runtime, so its manifest list may be empty.

After changing the manifest, restart the backend so the updated curated list is
loaded.

## Troubleshooting

### The plugin is installed but its robots are missing

Restart Studio. Entry points and the catalog are loaded at backend startup.
If the robots are still missing, verify the entry-point group, import path, and
that `register_physicalai_studio_plugin` calls `registry.register_robot(...)`.

### The plugin is missing from the Plugins page

Manual `uv add` installation does not add a plugin to the curated UI. Add a
reviewed entry to `application/backend/src/plugins/manifest.json`.

### The form has missing or duplicated fields

Check the Pydantic model's JSON Schema metadata and the names used by
`robot_payload_ui(...)`. Connection items own their bound fields, and nested
models must define bindings relative to themselves.

### Registration fails with a duplicate robot type

Choose a globally unique and stable `RobotCatalogDefinition.type`. Do not reuse
an identifier from another plugin or rename an identifier already persisted in
project data.

### Local plugin changes do not appear

Run `uv sync` if the dependency source changed, then restart Studio. Changes to
`studio_catalog.py`, payload models, and entry points are not reliably picked up
by a running backend.

### A robot cannot connect

Check the payload values, driver dependencies, serial permissions, probe
implementation, and `CatalogRobotFactory` connection resolution. A successful
catalog registration does not guarantee that the physical device is reachable.

### The URDF preview fails

Check the `RobotAsset` URDF path, package map, joint map, and root resolver. An
asset is optional: a plugin without one can still be configured and used, but
Studio cannot show a 3D preview.

### The plugin disappears after a Docker rebuild

Packages installed into a running container are not persistent. Build them into
a custom image or use a development setup with the plugin source available.
