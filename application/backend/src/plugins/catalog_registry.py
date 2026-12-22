"""Unified catalog registry that discovers and loads external catalog plugins once."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from importlib.metadata import entry_points
from typing import Any, cast

from loguru import logger
from packaging.utils import canonicalize_name
from physicalai_studio_plugin import CameraCatalogDefinition, RobotCatalogDefinition
from physicalai_studio_plugin import CatalogRegistry as CatalogRegistryProtocol

from cameras.registry import CameraCatalogRegistry, register_builtin_cameras
from robots.catalog.registry import RobotCatalogRegistry

CATALOG_PLUGIN_ENTRYPOINT_GROUP = "physicalai.studio.catalog_plugins"

RegisterPluginCallable = Callable[["CatalogRegistry"], None]


class CatalogRegistry(CatalogRegistryProtocol):
    """Discover catalog plugin entry points once and forward registrations by kind."""

    def __init__(
        self,
        robots: RobotCatalogRegistry | None = None,
        cameras: CameraCatalogRegistry | None = None,
    ) -> None:
        self.robots = robots if robots is not None else RobotCatalogRegistry()
        self.cameras = cameras if cameras is not None else CameraCatalogRegistry()
        self._robot_distributions: dict[str, str] = {}
        self._camera_distributions: dict[str, str] = {}

    def register_robot(self, definition: RobotCatalogDefinition | Any) -> None:
        """Forward a robot catalog definition to the robot registry."""
        self.robots.register_robot(definition)

    def register_camera(self, definition: CameraCatalogDefinition[Any]) -> None:
        """Forward a camera catalog definition to the camera registry."""
        self.cameras.register_camera(definition)

    def get_robot_distribution(self, robot_type: str) -> str | None:
        """Return the canonical distribution name that contributed a robot type, if any."""
        return self._robot_distributions.get(robot_type)

    def get_camera_distribution(self, driver: str) -> str | None:
        """Return the canonical distribution name that contributed a camera driver, if any."""
        return self._camera_distributions.get(driver)

    def robot_types_for_distribution(self, distribution: str) -> list[str]:
        """Return robot types registered by the given distribution."""
        canonical = canonicalize_name(distribution)
        return [robot_type for robot_type, owner in self._robot_distributions.items() if owner == canonical]

    def camera_types_for_distribution(self, distribution: str) -> list[str]:
        """Return camera types registered by the given distribution."""
        canonical = canonicalize_name(distribution)
        return [driver for driver, owner in self._camera_distributions.items() if owner == canonical]

    def load_external_plugins(self) -> None:
        """Discover and invoke every catalog plugin entry point, rolling back failed plugins atomically."""
        try:
            discovered_entry_points = list(entry_points(group=CATALOG_PLUGIN_ENTRYPOINT_GROUP))
        except Exception:
            logger.exception(
                "Failed to discover catalog plugins from entry point group '{}'",
                CATALOG_PLUGIN_ENTRYPOINT_GROUP,
            )
            return

        for plugin in discovered_entry_points:
            try:
                register_plugin = plugin.load()
            except Exception:
                logger.exception("Failed to load catalog plugin entry point '{}' ({})", plugin.name, plugin.value)
                continue

            if not callable(register_plugin):
                logger.error(
                    "Catalog plugin entry point '{}' loaded non-callable object ({})",
                    plugin.name,
                    type(register_plugin).__name__,
                )
                continue

            robots_before = {definition.type for definition in self.robots.list_definitions()}
            cameras_before = {definition.type for definition in self.cameras.list_definitions()}
            plugin_callable: RegisterPluginCallable = cast("RegisterPluginCallable", register_plugin)
            try:
                plugin_callable(self)
            except Exception:
                # A failed plugin must not leave half-registered robots or cameras behind.
                for robot_type in {definition.type for definition in self.robots.list_definitions()} - robots_before:
                    self.robots.unregister_robot(robot_type)
                for driver in {definition.type for definition in self.cameras.list_definitions()} - cameras_before:
                    self.cameras.unregister_camera(driver)
                logger.exception("Catalog plugin entry point '{}' failed during registration", plugin.name)
                continue

            added_robots = [
                definition.type for definition in self.robots.list_definitions() if definition.type not in robots_before
            ]
            added_cameras = [
                definition.type
                for definition in self.cameras.list_definitions()
                if definition.type not in cameras_before
            ]

            distribution = getattr(plugin, "dist", None)
            distribution_name = getattr(distribution, "name", None)
            if isinstance(distribution_name, str) and distribution_name:
                canonical = canonicalize_name(distribution_name)
                for robot_type in added_robots:
                    self._robot_distributions[robot_type] = canonical
                for driver in added_cameras:
                    self._camera_distributions[driver] = canonical
            elif added_robots or added_cameras:
                logger.warning(
                    "Catalog plugin entry point '{}' has no owning distribution; "
                    "contributed types cannot be attributed",
                    plugin.name,
                )


@lru_cache
def get_catalog_registry() -> CatalogRegistry:
    """Return the process-wide catalog registry with built-in cameras and installed plugins loaded once."""
    registry = CatalogRegistry()
    register_builtin_cameras(registry.cameras)
    registry.load_external_plugins()
    return registry


def get_robot_catalog_registry() -> RobotCatalogRegistry:
    """Return the process-wide robot catalog registry."""
    return get_catalog_registry().robots


def get_camera_catalog_registry() -> CameraCatalogRegistry:
    """Return the process-wide camera catalog registry."""
    return get_catalog_registry().cameras
