---
sidebar_position: 10
---

# Plugins

Studio discovers robot, camera, and simulation integrations through Python plugins. Default installations include common USB/RealSense/Basler cameras and SO101/Trossen robots; install additional integrations from the **Plugins** page without changing Studio's source code.

## Install a curated plugin

1. Open **Plugins** from the main navigation.
2. Select **Install** next to the plugin you need (for example, **IP Camera Plugin**, **Mujoco Robot Plugin**, **ReBot Robot Plugin**, **Stararm 102 Robot Plugin**, **OpenArm Robot Plugin**, or **LeRobot Robot Plugin**).
3. Wait for installation to finish.
4. Restart Studio when prompted.

A restart is required because Python entry points and the robot/camera catalogs load at backend startup. After restart, the plugin's robots or cameras appear automatically in **Robots** and **Cameras**.

:::note Docker persistence

Installing a plugin into a running Docker container does not persist across container rebuilds or image upgrades. For persistent Docker deployments, build the plugin into a custom image or use a development setup.

:::

## Install an unofficial plugin

If a plugin is not listed on the **Plugins** page, install it directly into `application/backend/` with `uv add <package-or-git-url>` and restart Studio. The plugin must declare the `physicalai.studio.catalog_plugins` entry point.

## Next

- Configure installed hardware in [Environments](environments.md).
- Run Studio without physical hardware in [Simulation](simulation.md).
- Build or publish your own plugin in [Robot plugins](../development/robot-plugins.md) or [Camera plugins](../development/camera-plugins.md).
