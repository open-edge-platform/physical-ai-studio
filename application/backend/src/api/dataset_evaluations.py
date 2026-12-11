# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""API endpoints for offline model evaluation on selected dataset episodes."""

from __future__ import annotations

import asyncio
from typing import Annotated
from uuid import UUID  # noqa: TC003 - FastAPI resolves path parameters at runtime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import NonNegativeInt  # noqa: TC002 - FastAPI resolves path parameters at runtime
from starlette import status

from api.dependencies import DatasetEvaluationManagerDep, get_dataset_service, get_model_service
from schemas.dataset_evaluation import (
    CreateDatasetEvaluationRequest,
    DatasetEvaluationRun,
    EpisodeAttentionRequest,
    EpisodeEvaluationDetail,
)
from services import DatasetService, ModelService

router = APIRouter(prefix="/api/models/{model_id}/evaluations", tags=["Models"])


@router.get("")
async def list_model_evaluations(
    model_id: UUID,
    model_service: Annotated[ModelService, Depends(get_model_service)],
    manager: DatasetEvaluationManagerDep,
) -> list[DatasetEvaluationRun]:
    """List offline dataset evaluation runs for ``model_id``."""
    await model_service.get_model_by_id(model_id)
    return manager.list_runs(model_id)


@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def create_model_evaluation(
    model_id: UUID,
    payload: CreateDatasetEvaluationRequest,
    model_service: Annotated[ModelService, Depends(get_model_service)],
    dataset_service: Annotated[DatasetService, Depends(get_dataset_service)],
    manager: DatasetEvaluationManagerDep,
) -> DatasetEvaluationRun:
    """Start an offline evaluation run over selected episodes of a dataset."""
    model = await model_service.get_model_by_id(model_id)
    dataset = await dataset_service.get_dataset_by_id(payload.dataset_id)
    training_snapshot = await model_service.training_snapshot_path(model)
    try:
        return await asyncio.to_thread(
            manager.start_run, model=model, dataset=dataset, request=payload, training_snapshot=training_snapshot
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.get("/{run_id}")
async def get_model_evaluation(
    model_id: UUID,
    run_id: UUID,
    model_service: Annotated[ModelService, Depends(get_model_service)],
    manager: DatasetEvaluationManagerDep,
) -> DatasetEvaluationRun:
    """Get metadata and live progress for one evaluation run."""
    await model_service.get_model_by_id(model_id)
    return manager.get_run(model_id, run_id)


@router.post("/{run_id}/cancel")
async def cancel_model_evaluation(
    model_id: UUID,
    run_id: UUID,
    model_service: Annotated[ModelService, Depends(get_model_service)],
    manager: DatasetEvaluationManagerDep,
) -> DatasetEvaluationRun:
    """Request cancellation of a running evaluation."""
    await model_service.get_model_by_id(model_id)
    return manager.cancel_run(model_id, run_id)


@router.delete("/{run_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_model_evaluation(
    model_id: UUID,
    run_id: UUID,
    model_service: Annotated[ModelService, Depends(get_model_service)],
    manager: DatasetEvaluationManagerDep,
) -> None:
    """Delete an evaluation run and free its cached disk files."""
    await model_service.get_model_by_id(model_id)
    await asyncio.to_thread(manager.delete_run, model_id, run_id)


@router.post("/{run_id}/episodes/{episode_index}")
async def render_evaluation_episode(
    model_id: UUID,
    run_id: UUID,
    episode_index: NonNegativeInt,
    payload: EpisodeAttentionRequest,
    model_service: Annotated[ModelService, Depends(get_model_service)],
    manager: DatasetEvaluationManagerDep,
) -> EpisodeEvaluationDetail:
    """Return predicted chunks, action errors, and attention snapshots for one evaluated episode."""
    await model_service.get_model_by_id(model_id)
    return await asyncio.to_thread(
        manager.render_episode,
        model_id,
        run_id,
        episode_index,
        payload.options,
        gallery_frame_index=payload.gallery_frame_index,
        gallery_only=payload.gallery_only,
    )
