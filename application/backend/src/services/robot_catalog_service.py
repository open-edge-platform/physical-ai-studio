from physicalai_studio_plugin import RobotCatalogDefinition

from exceptions import ResourceNotFoundError, ResourceType
from plugins.catalog_registry import get_robot_catalog_registry
from robots.catalog.registry import RobotCatalogRegistry


class RobotCatalogService:
    def __init__(self, registry: RobotCatalogRegistry | None = None) -> None:
        self._registry: RobotCatalogRegistry = registry if registry is not None else get_robot_catalog_registry()

    @property
    def registry(self) -> RobotCatalogRegistry:
        """Return the process-wide catalog registry."""
        return self._registry

    def list_entries(self) -> list[RobotCatalogDefinition]:
        return self._registry.list_definitions()

    def get_definition(self, robot_type: str) -> RobotCatalogDefinition:
        definition = self._registry.get_definition(robot_type)
        if definition is None:
            raise ResourceNotFoundError(
                resource_type=ResourceType.ROBOT,
                resource_id=robot_type,
                message="Robot type is not part of the catalog.",
            )
        return definition
