from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any

import pytest
from physicalai_studio_plugin import RobotCatalogDefinition

from robots.catalog.registry import RobotCatalogRegistry


def test_registration_rejects_duplicates_and_supports_unregister() -> None:
    registry = RobotCatalogRegistry()
    definition: RobotCatalogDefinition[Any] = RobotCatalogDefinition(
        type="Demo_Follower", display_name="Demo Follower", role="follower"
    )

    registry.register_robot(definition)
    assert registry.get_definition("Demo_Follower") is definition
    with pytest.raises(ValueError, match="Duplicate"):
        registry.register_robot(definition)

    registry.unregister_robot("Demo_Follower")
    assert registry.get_definition("Demo_Follower") is None
    assert registry.list_definitions() == []


def test_coerce_definition_keeps_every_catalog_field() -> None:
    # A duck-typed (legacy) definition must keep optional fields such as
    # zero_calibration instead of falling back to their defaults.
    values = {field.name: object() for field in dataclasses.fields(RobotCatalogDefinition)}
    values |= {"type": "Legacy_Follower", "display_name": "Legacy", "role": "follower", "asset": None}

    definition = RobotCatalogRegistry._coerce_definition(SimpleNamespace(**values))

    assert isinstance(definition, RobotCatalogDefinition)
    for name, value in values.items():
        assert getattr(definition, name) is value, name
