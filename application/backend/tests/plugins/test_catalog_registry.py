"""Unit tests for the unified CatalogRegistry plugin loader."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from physicalai_studio_plugin import CameraCatalogDefinition, RobotCatalogDefinition
from pydantic import BaseModel, Field

from plugins.catalog_registry import CatalogRegistry, get_catalog_registry


class _FakeCameraPayload(BaseModel):
    width: int = Field(..., ge=160)


class _FakeEntryPoint:
    def __init__(self, name: str, value: str, loader, dist=None):
        self.name = name
        self.value = value
        self._loader = loader
        self.dist = dist

    def load(self):
        return self._loader()


def test_continues_when_plugin_discovery_fails() -> None:
    registry = CatalogRegistry()
    with patch("plugins.catalog_registry.entry_points", side_effect=RuntimeError("boom")):
        registry.load_external_plugins()

    assert registry.robots.list_definitions() == []
    assert registry.cameras.list_definitions() == []


def test_skips_bad_plugins_and_loads_remaining_plugins() -> None:
    called: list[str] = []

    def _raises_on_load():
        raise RuntimeError("cannot import")

    def _returns_non_callable():
        return 123

    def _raises_on_register():
        def _plugin(_registry):
            raise RuntimeError("register failed")

        return _plugin

    def _good_plugin():
        def _plugin(_registry):
            called.append("ok")

        return _plugin

    discovered = [
        _FakeEntryPoint("broken-load", "plugin.module:bad_load", _raises_on_load),
        _FakeEntryPoint("non-callable", "plugin.module:not_callable", _returns_non_callable),
        _FakeEntryPoint("broken-register", "plugin.module:broken_register", _raises_on_register),
        _FakeEntryPoint("good", "plugin.module:register", _good_plugin),
    ]

    registry = CatalogRegistry()
    with patch("plugins.catalog_registry.entry_points", return_value=discovered):
        registry.load_external_plugins()

    assert called == ["ok"]
    assert registry.robots.list_definitions() == []
    assert registry.cameras.list_definitions() == []


def test_mixed_plugin_forwards_registrations_once_and_canonicalizes_distribution() -> None:
    calls = 0

    def _register(registry: CatalogRegistry) -> None:
        nonlocal calls
        calls += 1
        registry.register_robot(
            RobotCatalogDefinition(type="Demo_Follower", display_name="Demo Follower", role="follower")
        )
        registry.register_camera(
            CameraCatalogDefinition(
                type="demo_cam",
                display_name="Demo Cam",
                camera_payload=_FakeCameraPayload,
                camera_builder=Mock(),
            )
        )

    point = _FakeEntryPoint("mixed", "demo:register", lambda: _register, dist=SimpleNamespace(name="Demo_Plugin"))
    registry = CatalogRegistry()
    with patch("plugins.catalog_registry.entry_points", return_value=[point]):
        registry.load_external_plugins()

    assert calls == 1
    assert registry.robots.get_definition("Demo_Follower") is not None
    assert registry.cameras.get_definition("demo_cam") is not None
    assert registry.get_robot_distribution("Demo_Follower") == "demo-plugin"
    assert registry.get_camera_distribution("demo_cam") == "demo-plugin"
    assert registry.robot_types_for_distribution("Demo_Plugin") == ["Demo_Follower"]
    assert registry.robot_types_for_distribution("demo-plugin") == ["Demo_Follower"]
    assert registry.camera_types_for_distribution("Demo_Plugin") == ["demo_cam"]
    assert registry.camera_types_for_distribution("demo-plugin") == ["demo_cam"]


def test_failed_mixed_plugin_rolls_back_both_robots_and_cameras_atomically() -> None:
    def _register(registry: CatalogRegistry) -> None:
        registry.register_robot(
            RobotCatalogDefinition(type="Partial_Robot", display_name="Partial Robot", role="follower")
        )
        registry.register_camera(
            CameraCatalogDefinition(type="partial_cam", display_name="Partial Cam", camera_payload=_FakeCameraPayload)
        )
        raise ValueError("Broken plugin")

    point = _FakeEntryPoint("broken", "broken:register", lambda: _register, dist=SimpleNamespace(name="broken-plugin"))
    registry = CatalogRegistry()
    with patch("plugins.catalog_registry.entry_points", return_value=[point]):
        registry.load_external_plugins()

    assert registry.robots.get_definition("Partial_Robot") is None
    assert registry.robots.list_definitions() == []
    assert registry.cameras.get_definition("partial_cam") is None
    assert registry.cameras.list_definitions() == []
    assert registry.robot_types_for_distribution("broken-plugin") == []
    assert registry.camera_types_for_distribution("broken-plugin") == []


def test_so101_types_are_discovered_from_the_installed_plugin() -> None:
    registry = get_catalog_registry()

    expected_types = {"SO101_Follower", "SO101_Leader"}
    discovered_types = [definition.type for definition in registry.robots.list_definitions()]

    assert {robot_type for robot_type in discovered_types if robot_type in expected_types} == expected_types
    assert all(discovered_types.count(robot_type) == 1 for robot_type in expected_types)
    distributions = {registry.get_robot_distribution(robot_type) for robot_type in expected_types}
    assert distributions == {"physicalai-so101-plugin"}


@pytest.mark.skipif(sys.platform == "win32", reason="The Trossen plugin is not supported on Windows.")
def test_trossen_types_are_discovered_from_the_installed_plugin() -> None:
    registry = get_catalog_registry()

    expected_types = {
        "Trossen_WidowXAI_Follower",
        "Trossen_WidowXAI_Leader",
        "Trossen_Bimanual_WidowXAI_Follower",
        "Trossen_Bimanual_WidowXAI_Leader",
    }

    assert expected_types <= {definition.type for definition in registry.robots.list_definitions()}
    assert {registry.get_robot_distribution(robot_type) for robot_type in expected_types} == {
        "physicalai-trossen-plugin"
    }
