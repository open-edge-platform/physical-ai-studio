from typing import Annotated
from uuid import UUID

from pydantic import AliasChoices, AliasPath, BaseModel, ConfigDict, Field

from settings import get_settings

from .base import BaseIDModel


class EpisodeVideo(BaseModel):
    start: float
    end: float
    path: str


class EpisodeInfo(BaseModel):
    episode_index: int
    tasks: list[str]
    length: int
    fps: int
    videos: dict[str, EpisodeVideo]


class Episode(BaseModel):
    episode_index: int
    length: int
    fps: int
    tasks: list[str]
    actions: list[list[float]]
    action_keys: list[str]
    videos: dict[str, EpisodeVideo]


class LeRobotDatasetInfo(BaseModel):
    root: str
    repo_id: str
    total_episodes: int
    total_frames: int
    features: list[str]
    fps: int
    robot_type: str


class Dataset(BaseIDModel):
    name: str = "Default Name"
    default_task: str
    project_id: Annotated[UUID, Field(description="Unique identifier")]

    @property
    def path(self) -> str:
        """On-disk location, derived from the dataset id under the configured datasets directory."""
        return str(get_settings().datasets_dir / str(self.id))

    model_config = {
        "json_schema_extra": {
            "example": {
                "id": "fec4a691-76ee-4f66-8dea-aad3110e16d6",
                "name": "Collect blocks",
                "default_task": "Collect block",
                "project_id": "7b073838-99d3-42ff-9018-4e901eb047fc",
            }
        }
    }


class CameraMapping(BaseModel):
    dataset_camera_key: str
    environment_camera_id: UUID


class RecordingEnvironmentCreate(BaseModel):
    environment_id: UUID
    camera_mappings: list[CameraMapping] = Field(default_factory=list)


class RecordingEnvironment(RecordingEnvironmentCreate):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    dataset_id: UUID
    camera_mappings: list[CameraMapping] = Field(
        default_factory=list,
        validation_alias=AliasChoices("camera_mappings", AliasPath("mappings", "camera_mappings")),
    )


class Snapshot(BaseIDModel):
    path: str
    dataset_id: Annotated[UUID | None, Field(None, description="Dataset Unique Identifier")]
    model_config = {
        "json_schema_extra": {
            "example": {
                "id": "7b073838-99d3-42ff-9018-4e901eb047fc",
                "dataset_id": "fec4a691-76ee-4f66-8dea-aad3110e16d6",
                "path": "/some/path/to/snapshot",
            }
        }
    }
