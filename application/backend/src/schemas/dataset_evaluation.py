# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Schemas for offline model evaluation on selected dataset episodes."""

from __future__ import annotations

from typing import Literal
from uuid import UUID  # noqa: TC003 - pydantic resolves annotations at runtime

from pydantic import BaseModel, Field, NonNegativeInt

from schemas.base import UTCDatetime
from schemas.model_export import VariantId
from schemas.runtime_session import AttentionSnapshot, IntrospectionCapabilities, VisionMapOptions

EvaluationStatus = Literal["pending", "running", "completed", "failed", "cancelled"]


class CreateDatasetEvaluationRequest(BaseModel):
    """Request to evaluate a model export on selected episodes of a dataset."""

    dataset_id: UUID
    episode_indices: list[NonNegativeInt] = Field(..., min_length=1, max_length=50)
    frame_stride: int = Field(default=10, ge=1, le=300)
    backend: str
    device: str = "auto"
    variant: VariantId = "original"


class EpisodeEvaluationSummary(BaseModel):
    """Error and frame summary for one evaluated episode."""

    episode_index: int
    length: int
    fps: int
    tasks: list[str] = Field(default_factory=list)
    evaluated_frames: int
    mae: float
    rmse: float
    max_frame_mae: float
    worst_frame_index: int
    size_bytes: int = 0


class DatasetEvaluationRun(BaseModel):
    """Persisted metadata and progress of one dataset evaluation run."""

    id: UUID
    model_id: UUID
    project_id: UUID
    dataset_id: UUID
    dataset_name: str
    model_name: str
    policy: str
    backend: str
    device: str
    variant: VariantId = "original"
    frame_stride: int
    episode_indices: list[int]
    status: EvaluationStatus
    progress: float = 0.0
    frames_done: int = 0
    frames_total: int = 0
    error: str | None = None
    created_at: UTCDatetime
    completed_at: UTCDatetime | None = None
    size_bytes: int = 0
    dataset_fingerprint: str | None = None
    """Snapshot fingerprint of the dataset metadata when the run started; used to detect stale edits."""
    introspection: IntrospectionCapabilities = Field(default_factory=IntrospectionCapabilities)
    episodes: list[EpisodeEvaluationSummary] = Field(default_factory=list)


class EpisodeAttentionRequest(BaseModel):
    """Options used to render attention snapshots from cached offline captures."""

    options: VisionMapOptions = Field(default_factory=VisionMapOptions)
    gallery_frame_index: NonNegativeInt | None = None
    """When ``options.include_head_gallery`` is true, compute thumbnails only for this evaluated frame index."""
    gallery_only: bool = False
    """When true, return only the requested gallery frame's snapshot instead of re-rendering the full episode."""


class EvaluatedFramePrediction(BaseModel):
    """Predicted action chunk and open-loop error metrics for one sampled dataset frame."""

    frame_index: int
    predicted_chunk: list[list[float]]
    """``(chunk_size, action_dim)`` predicted action chunk starting at ``frame_index``."""
    step0_action: list[float]
    """First predicted action at ``frame_index``."""
    step0_mae: float
    """Mean absolute error between ``step0_action`` and the recorded action at ``frame_index``."""
    chunk_mae: float
    """Mean absolute error over the overlapping horizon between ``predicted_chunk`` and recorded actions."""
    per_joint_abs_error: list[float]
    """Absolute error per action joint at ``frame_index``."""


class EpisodeEvaluationDetail(BaseModel):
    """Full evaluation results for one episode: predictions, errors, and rendered attention snapshots."""

    run_id: UUID
    episode_index: int
    fps: int
    length: int
    action_keys: list[str]
    cameras: list[str]
    tasks: list[str]
    introspection: IntrospectionCapabilities
    frames: list[EvaluatedFramePrediction]
    attention: dict[int, AttentionSnapshot] = Field(default_factory=dict)
    """Map of ``frame_index -> AttentionSnapshot`` rendered with the requested options."""
    dataset_stale: bool = False
    """True when the dataset on disk has changed since this evaluation run was recorded."""
