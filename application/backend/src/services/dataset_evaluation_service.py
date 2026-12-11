# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Offline evaluation of a model export over selected LeRobot dataset episodes.

Runs in a child process (so model loading/compilation and inference never block
the API event loop), stores compact quantized attention + action predictions on
disk under ``settings.cache_dir / "evaluations" / <model_id> / <run_id>``, and
renders per-episode :class:`AttentionSnapshot` maps on demand using the exact
same :mod:`physicalai.introspection` scoring logic as live inference.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import multiprocessing
import shutil
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

import numpy as np
from loguru import logger

from exceptions import ResourceNotFoundError, ResourceType
from runtime_session.store import ImageSpec
from schemas.dataset_evaluation import (
    CreateDatasetEvaluationRequest,
    DatasetEvaluationRun,
    EpisodeEvaluationDetail,
    EpisodeEvaluationSummary,
    EvaluatedFramePrediction,
)
from schemas.runtime_session import AttentionSnapshot, IntrospectionCapabilities, VisionMapOptions
from settings import get_settings

if TYPE_CHECKING:
    from collections.abc import Iterator
    from multiprocessing.process import BaseProcess
    from multiprocessing.synchronize import Event as MpEvent

    from physicalai.introspection import AttentionSlice, CapturedFrame, VisionMaps

    from schemas.dataset import Dataset
    from schemas.model import Model

MAX_EVALUATED_FRAMES_PER_RUN = 2000
"""Safety cap so a single accidental stride-1 selection across dozens of episodes cannot fill disk."""

_META_FILE = "meta.json"
_EPISODES_DIR = "episodes"
_VIDEO_BATCH_SIZE = 32
_ATTENTION_CHUNK_FRAMES = 64


def _resolve_under_root(root: Path, relative: str | Path) -> Path:
    """Resolve ``relative`` under ``root`` and reject paths escaping ``root``."""
    resolved_root = root.resolve()
    candidate = (resolved_root / relative).resolve()
    if not candidate.is_relative_to(resolved_root):
        raise ValueError(f"Dataset path {relative!s} escapes dataset root")
    return candidate


def _dataset_fingerprint(dataset_path: Path) -> str | None:
    """Return a fast fingerprint of the dataset's LeRobot metadata files on disk."""
    meta_dir = dataset_path / "meta"
    if not meta_dir.is_dir():
        return None
    digest = hashlib.sha256()
    tracked = [
        meta_dir / "info.json",
        meta_dir / "tasks.parquet",
        *sorted(meta_dir.glob("episodes/chunk-*/file-*.parquet")),
    ]
    found = False
    for path in tracked:
        if path.is_file():
            found = True
            stat = path.stat()
            rel = path.relative_to(dataset_path).as_posix()
            digest.update(f"{rel}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()[:16] if found else None


def evaluations_root(model_id: UUID | str | None = None) -> Path:
    """Return the cache root for offline dataset evaluations."""
    base = get_settings().cache_dir / "evaluations"
    return base / str(model_id) if model_id is not None else base


def delete_model_evaluations(model_id: UUID | str) -> None:
    """Remove all cached offline evaluation runs for ``model_id``."""
    shutil.rmtree(evaluations_root(model_id), ignore_errors=True)


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _quantize_attention(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize ``(..., K)`` float32 attention weights to ``uint8`` + per-``(...)`` float16 scale."""
    clipped = np.maximum(arr.astype(np.float32, copy=False), 0.0)
    scales = clipped.max(axis=-1).astype(np.float16)
    denom = np.where(scales > 0, scales.astype(np.float32), 1.0)[..., np.newaxis]
    quant = np.clip(np.rint(clipped / denom * 255.0), 0, 255).astype(np.uint8)
    return quant, scales


def _dequantize_attention(quant: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Restore ``(L, H, K)`` float32 attention weights from quantized ``uint8`` + ``float16`` scales."""
    return quant.astype(np.float32) * (scales.astype(np.float32)[..., np.newaxis] / 255.0)


def _serialize_slices(slices: list[AttentionSlice]) -> list[dict[str, Any]]:
    return [
        {
            "kind": sl.kind,
            "name": sl.name,
            "start": sl.start,
            "end": sl.end,
            "grid_shape": list(sl.grid_shape) if sl.grid_shape is not None else None,
            "pad_mode": sl.pad_mode,
        }
        for sl in slices
    ]


def _deserialize_slices(raw: list[dict[str, Any]]) -> list[AttentionSlice]:
    from physicalai.introspection import AttentionSlice

    return [
        AttentionSlice(
            kind=item["kind"],
            name=item["name"],
            start=int(item["start"]),
            end=int(item["end"]),
            grid_shape=(int(item["grid_shape"][0]), int(item["grid_shape"][1]))
            if item.get("grid_shape") is not None
            else None,
            pad_mode=item.get("pad_mode", "center"),
        )
        for item in raw
    ]


def _read_manifest_spec(export_dir: Path) -> tuple[int, int, dict[str, str], list[str]]:
    """Return ``(state_dim, action_dim, model_image_key -> camera_name, visual_cameras)`` from ``manifest.json``."""
    manifest = json.loads((export_dir / "manifest.json").read_text(encoding="utf-8"))
    features = [feature["init_args"] for feature in manifest["model"]["input_features"]]
    state_dim = 0
    images: dict[str, str] = {}
    for feature in features:
        name: str = feature["name"]
        if feature["ftype"] == "STATE":
            state_dim = int(feature["shape"][0])
        elif feature["ftype"] == "VISUAL":
            camera = name.removeprefix("images.") if name != "images" else ""
            images[name] = camera
    action_dim = 0
    for feature in [f["init_args"] for f in manifest["model"].get("output_features", [])]:
        if feature.get("ftype") == "ACTION" and feature.get("shape"):
            # Shape may be [action_dim] or [chunk_size, action_dim]; the last axis is always action_dim.
            action_dim = int(feature["shape"][-1])
            break
    return state_dim, action_dim, images, list(images.values())


def _sample_video_frames(
    video_path: Path,
    start_timestamp: float,
    fps: int,
    frame_indices: list[int],
    *,
    cancel_event: MpEvent | None = None,
) -> dict[int, np.ndarray]:
    """Decode sampled RGB frames from an episode video segment sequentially (fast on AV1/H.264)."""
    return dict(_iter_sampled_video_frames(video_path, start_timestamp, fps, frame_indices, cancel_event=cancel_event))


def _iter_sampled_video_frames(
    video_path: Path,
    start_timestamp: float,
    fps: int,
    frame_indices: list[int],
    *,
    cancel_event: MpEvent | None = None,
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(frame_index, rgb)`` pairs matching target timestamps within half a frame."""
    import av

    targets = sorted(set(frame_indices))
    if not targets:
        return
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        time_base = float(stream.time_base) if stream.time_base is not None else 1.0 / max(fps, 1)
        if start_timestamp > 0:
            seek_pts = int(start_timestamp / time_base)
            with contextlib.suppress(av.error.FFmpegError):
                container.seek(seek_pts, stream=stream, backward=True, any_frame=False)

        target_pos = 0
        target_times = [start_timestamp + idx / fps for idx in targets]
        half_frame = 0.5 / max(fps, 1)

        for frame in container.decode(video=0):
            if target_pos >= len(targets) or (cancel_event is not None and cancel_event.is_set()):
                break
            pts = frame.pts
            if pts is None:
                continue
            t = float(pts * time_base)
            # Skip any targets that this frame has already jumped past by more than half a frame.
            while target_pos < len(targets) and t - target_times[target_pos] > half_frame:
                target_pos += 1
            if target_pos >= len(targets):
                break
            if target_times[target_pos] - t > half_frame:
                continue
            rgb = frame.to_ndarray(format="rgb24")
            while target_pos < len(targets) and abs(t - target_times[target_pos]) <= half_frame:
                yield targets[target_pos], rgb
                target_pos += 1


def _resolve_episode_tasks(
    dataset_path: Path, ep_row: dict[str, Any], ep_df: Any, num_frames: int
) -> tuple[list[str], list[str]]:
    """Return ``(episode_tasks, per_frame_tasks)`` resolved from episode metadata and ``tasks.parquet``."""
    import pandas as pd

    tasks_raw = ep_row.get("tasks")
    if isinstance(tasks_raw, np.ndarray):
        tasks = [str(t) for t in tasks_raw.tolist()]
    elif isinstance(tasks_raw, list):
        tasks = [str(t) for t in tasks_raw]
    else:
        tasks = []

    task_map: dict[int, str] = {}
    tasks_parquet = dataset_path / "meta" / "tasks.parquet"
    if tasks_parquet.is_file():
        tasks_df = pd.read_parquet(tasks_parquet)
        if "task_index" in tasks_df.columns:
            task_col = "task" if "task" in tasks_df.columns else None
            for idx_label, row in tasks_df.iterrows():
                task_map[int(row["task_index"])] = str(row[task_col]) if task_col else str(idx_label)

    if not tasks and "task_index" in ep_df and task_map:
        seen_indices = [int(i) for i in dict.fromkeys(ep_df["task_index"].tolist())]
        tasks = [task_map[i] for i in seen_indices if i in task_map]

    fallback_task = tasks[0] if len(tasks) == 1 else ""
    if "task_index" in ep_df and task_map:
        frame_tasks = [task_map.get(int(ti), fallback_task) for ti in ep_df["task_index"].tolist()]
    else:
        frame_tasks = [fallback_task] * num_frames
    return tasks, frame_tasks


def _read_episode_rows(
    dataset_path: Path, episode_index: int
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[str],
    list[str],
    dict[str, tuple[Path, float, float]],
    set[str],
    int,
    list[str],
    list[str],
]:
    """Read episode states, actions, episode tasks, per-frame tasks, video paths, fps, and feature names."""
    import pandas as pd

    info = json.loads((dataset_path / "meta" / "info.json").read_text(encoding="utf-8"))
    fps = int(info["fps"])
    features = info.get("features", {})
    action_keys = list(features.get("action", {}).get("names", []))
    state_keys = list(features.get("observation.state", {}).get("names", []))
    data_template: str = info["data_path"]
    video_template: str = info["video_path"]
    video_keys = [key for key, ft in features.items() if ft.get("dtype") == "video"]
    image_only_cameras = {
        key.removeprefix("observation.images.") for key, ft in features.items() if ft.get("dtype") == "image"
    }

    # Locate the episode metadata row across episode shards.
    ep_row: dict[str, Any] | None = None
    for shard in sorted((dataset_path / "meta" / "episodes").glob("chunk-*/file-*.parquet")):
        df = pd.read_parquet(shard)
        matches = df[df["episode_index"] == episode_index]
        if not matches.empty:
            ep_row = matches.iloc[0].to_dict()
            break
    if ep_row is None:
        raise ValueError(f"Episode {episode_index} not found in dataset")

    chunk_idx = int(ep_row["data/chunk_index"])
    file_idx = int(ep_row["data/file_index"])
    data_file = _resolve_under_root(dataset_path, data_template.format(chunk_index=chunk_idx, file_index=file_idx))
    data_df = pd.read_parquet(data_file)
    ep_df = data_df[data_df["episode_index"] == episode_index].sort_values("frame_index")
    if ep_df.empty:
        raise ValueError(f"No data frames found for episode {episode_index}")

    states = np.stack([np.asarray(row, dtype=np.float32) for row in ep_df["observation.state"]])
    actions = np.stack([np.asarray(row, dtype=np.float32) for row in ep_df["action"]])
    tasks, frame_tasks = _resolve_episode_tasks(dataset_path, ep_row, ep_df, len(actions))

    videos: dict[str, tuple[Path, float, float]] = {}
    for vkey in video_keys:
        v_chunk = int(ep_row[f"videos/{vkey}/chunk_index"])
        v_file = int(ep_row[f"videos/{vkey}/file_index"])
        v_start = float(ep_row[f"videos/{vkey}/from_timestamp"])
        v_end = float(ep_row[f"videos/{vkey}/to_timestamp"])
        cam_name = vkey.removeprefix("observation.images.")
        v_path = _resolve_under_root(
            dataset_path, video_template.format(video_key=vkey, chunk_index=v_chunk, file_index=v_file)
        )
        videos[cam_name] = (v_path, v_start, v_end)

    return states, actions, tasks, frame_tasks, videos, image_only_cameras, fps, action_keys, state_keys


@dataclass
class _EpisodePlan:
    episode_index: int
    states: np.ndarray
    actions: np.ndarray
    tasks: list[str]
    frame_tasks: list[str]
    videos: dict[str, tuple[Path, float, float]]
    image_only_cameras: set[str]
    fps: int
    action_keys: list[str]
    state_keys: list[str]
    sampled: list[int]


@dataclass
class _QuantizedCapture:
    """Compact quantized capture stored per frame during evaluation so float32 tensors are freed immediately."""

    layers: list[int]
    attn_u8: np.ndarray | None
    attn_scales: np.ndarray | None
    slices: list[AttentionSlice]
    activations_u8: dict[str, np.ndarray]
    text_pieces: list[str]
    text_slice_offset: int
    strip_prefix: str


def _quantize_captured_frame(cap: CapturedFrame) -> _QuantizedCapture:
    attn_u8: np.ndarray | None = None
    attn_scales: np.ndarray | None = None
    if cap.attention is not None and cap.slices:
        attn_u8, attn_scales = _quantize_attention(cap.attention)
    activations_u8 = {
        cam: np.clip(np.rint(grid * 255.0), 0, 255).astype(np.uint8) for cam, grid in cap.activations.items()
    }
    return _QuantizedCapture(
        layers=cap.layers,
        attn_u8=attn_u8,
        attn_scales=attn_scales,
        slices=cap.slices,
        activations_u8=activations_u8,
        text_pieces=cap.text_pieces,
        text_slice_offset=cap.text_slice_offset,
        strip_prefix=cap.strip_prefix,
    )


def _read_expected_feature_names(model_dataset_path: Path | None) -> tuple[list[str], list[str]]:
    """Return ordered ``(state_names, action_names)`` from the model's training dataset info, if available."""
    if model_dataset_path is None:
        return [], []
    info_path = model_dataset_path / "meta" / "info.json"
    if not info_path.is_file():
        return [], []
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        features = info.get("features", {})
        return (
            list(features.get("observation.state", {}).get("names", [])),
            list(features.get("action", {}).get("names", [])),
        )
    except Exception:
        return [], []


def _align_vector_names(
    data: np.ndarray,
    actual_names: list[str],
    expected_names: list[str],
    *,
    kind: str,
) -> tuple[np.ndarray, list[str]]:
    """Validate and, if merely reordered, reindex ``data`` columns to match ``expected_names``."""
    if not expected_names:
        return data, actual_names
    if (
        len(actual_names) != data.shape[1]
        or len(set(actual_names)) != len(actual_names)
        or sorted(actual_names) != sorted(expected_names)
    ):
        raise ValueError(
            f"Dataset {kind} joints {actual_names} do not match the model's training schema {expected_names}"
        )
    if actual_names == expected_names:
        return data, actual_names
    index_by_name = {name: idx for idx, name in enumerate(actual_names)}
    order = [index_by_name[name] for name in expected_names]
    return data[:, order], list(expected_names)


def _estimate_sampled_frames(dataset_path: Path, episode_indices: list[int], frame_stride: int) -> int:
    """Quickly validate episode existence and total sampled frames from episode metadata shards."""
    import pandas as pd

    lengths: dict[int, int] = {}
    for shard in sorted((dataset_path / "meta" / "episodes").glob("chunk-*/file-*.parquet")):
        df = pd.read_parquet(shard, columns=["episode_index", "length"])
        lengths.update(zip(df["episode_index"].tolist(), df["length"].tolist(), strict=True))
    total = 0
    for ep_idx in episode_indices:
        if ep_idx not in lengths:
            raise ValueError(f"Episode {ep_idx} not found in dataset")
        length = lengths[ep_idx]
        if length <= 0:
            continue
        base = (length + frame_stride - 1) // frame_stride
        last_included = (base - 1) * frame_stride == length - 1
        total += base + 1 if length > 1 and not last_included else base
    return total


def _build_episode_plans(  # noqa: PLR0913
    dataset_path: Path,
    episode_indices: list[int],
    frame_stride: int,
    state_dim: int,
    action_dim: int = 0,
    *,
    image_map: dict[str, str] | None = None,
    expected_state_names: list[str] | None = None,
    expected_action_names: list[str] | None = None,
) -> tuple[list[_EpisodePlan], int]:
    plans: list[_EpisodePlan] = []
    total_frames = 0
    for ep_idx in episode_indices:
        (
            states,
            actions,
            tasks,
            frame_tasks,
            videos,
            image_only_cameras,
            fps,
            action_keys,
            state_keys,
        ) = _read_episode_rows(dataset_path, ep_idx)
        if state_dim and states.shape[1] != state_dim:
            raise ValueError(
                f"Model expects {state_dim} state dims, but dataset episode {ep_idx} has {states.shape[1]}"
            )
        if action_dim and actions.shape[1] != action_dim:
            raise ValueError(
                f"Model outputs {action_dim} action dims, but dataset episode {ep_idx} has {actions.shape[1]}"
            )
        if expected_state_names:
            states, state_keys = _align_vector_names(states, state_keys, expected_state_names, kind="state")
        if expected_action_names:
            actions, action_keys = _align_vector_names(actions, action_keys, expected_action_names, kind="action")
        if image_map:
            _resolve_camera_map(image_map, videos, image_only_cameras=image_only_cameras)
        sampled = list(range(0, len(actions), frame_stride))
        if sampled[-1] != len(actions) - 1 and len(actions) > 1:
            sampled.append(len(actions) - 1)
        plans.append(
            _EpisodePlan(
                ep_idx,
                states,
                actions,
                tasks,
                frame_tasks,
                videos,
                image_only_cameras,
                fps,
                action_keys,
                state_keys,
                sampled,
            )
        )
        total_frames += len(sampled)

    if total_frames > MAX_EVALUATED_FRAMES_PER_RUN:
        raise ValueError(
            f"Selection evaluates {total_frames} frames, exceeding the {MAX_EVALUATED_FRAMES_PER_RUN}-frame limit. "
            "Increase frame stride or select fewer episodes."
        )
    return plans, total_frames


def _resolve_camera_map(
    image_map: dict[str, str],
    videos: dict[str, tuple[Path, float, float]],
    *,
    image_only_cameras: set[str] | None = None,
) -> dict[str, str]:
    image_only = image_only_cameras or set()
    resolved: dict[str, str] = {}
    for model_key, cam_name in image_map.items():
        if cam_name:
            if cam_name in videos:
                resolved[model_key] = cam_name
            elif cam_name in image_only:
                raise ValueError(
                    f"Camera {cam_name!r} is stored as Parquet images rather than video shards, "
                    "which is not supported for offline dataset inspection."
                )
            else:
                raise ValueError(f"Model expects camera {cam_name!r}, dataset has {sorted(videos)}")
        else:
            if not videos:
                if image_only:
                    raise ValueError(
                        "Dataset stores cameras as Parquet images rather than video shards, "
                        "which is not supported for offline dataset inspection."
                    )
                raise ValueError("Model expects a camera image, but the dataset has no videos")
            resolved[model_key] = next(iter(videos))
    return resolved


def _write_attention_chunk(
    chunk_path: Path, batch: list[_QuantizedCapture], *, cam_specs: dict[str, ImageSpec]
) -> bool:
    """Write one bounded chunk of quantized attention & activation tensors to disk."""
    arrays: dict[str, np.ndarray] = {}
    attn_frames = [cap for cap in batch if cap.attn_u8 is not None and cap.attn_scales is not None and cap.slices]
    has_attention = len(attn_frames) == len(batch) and len(attn_frames) > 0
    if has_attention:
        max_k = max(cap.attn_u8.shape[-1] for cap in attn_frames if cap.attn_u8 is not None)
        first_u8 = attn_frames[0].attn_u8
        first_scales = attn_frames[0].attn_scales
        assert first_u8 is not None and first_scales is not None  # noqa: S101
        quant = np.zeros((len(attn_frames), first_u8.shape[0], first_u8.shape[1], max_k), dtype=np.uint8)
        scales = np.empty((len(attn_frames), *first_scales.shape), dtype=np.float16)
        for i, cap in enumerate(attn_frames):
            assert cap.attn_u8 is not None and cap.attn_scales is not None  # noqa: S101
            quant[i, :, :, : cap.attn_u8.shape[-1]] = cap.attn_u8
            scales[i] = cap.attn_scales
        arrays["attention_u8"] = quant
        arrays["attention_scales"] = scales
    for cam_name in cam_specs:
        grids = [cap.activations_u8[cam_name] for cap in batch if cam_name in cap.activations_u8]
        if len(grids) == len(batch) and grids:
            arrays[f"act_{cam_name}_u8"] = np.stack(grids, axis=0)
    np.savez_compressed(chunk_path, **arrays)  # type: ignore[arg-type]
    return has_attention


def _persist_episode_artifacts(  # noqa: PLR0913
    *,
    episodes_dir: Path,
    plan: _EpisodePlan,
    cam_specs: dict[str, ImageSpec],
    valid_indices: list[int],
    pred_chunks: list[np.ndarray],
    step0_maes: list[float],
    chunk_maes: list[float],
    per_joint_errs: list[list[float]],
    chunk_meta: list[dict[str, Any]],
    has_attention: bool,
    layers: list[int],
    slices_serialized: list[list[dict[str, Any]]],
    text_pieces: list[list[str]],
    text_offsets: list[int],
    strip_prefix: str,
    activation_cameras: list[str],
) -> EpisodeEvaluationSummary:
    ep_idx = plan.episode_index
    ep_npz = episodes_dir / f"episode_{ep_idx}.npz"
    ep_meta_path = episodes_dir / f"episode_{ep_idx}.json"
    arrays: dict[str, np.ndarray] = {
        "frame_indices": np.asarray(valid_indices, dtype=np.int32),
        "predicted_chunks": np.stack(pred_chunks).astype(np.float32),
        "step0_mae": np.asarray(step0_maes, dtype=np.float32),
        "chunk_mae": np.asarray(chunk_maes, dtype=np.float32),
        "per_joint_abs_error": np.asarray(per_joint_errs, dtype=np.float32),
    }
    np.savez_compressed(ep_npz, **arrays)  # type: ignore[arg-type]

    ep_meta = {
        "episode_index": ep_idx,
        "fps": plan.fps,
        "length": len(plan.actions),
        "action_keys": plan.action_keys,
        "cameras": list(cam_specs.keys()),
        "camera_specs": {k: {"height": v.height, "width": v.width} for k, v in cam_specs.items()},
        "tasks": plan.tasks,
        "has_attention": has_attention,
        "layers": layers if has_attention else [],
        "slices": slices_serialized if has_attention else [],
        "text_pieces": text_pieces if has_attention else [],
        "text_offsets": text_offsets if has_attention else [],
        "strip_prefix": strip_prefix if has_attention else "",
        "activation_cameras": activation_cameras,
        "attention_chunks": chunk_meta,
    }
    _write_json_atomic(ep_meta_path, ep_meta)

    chunk_bytes = sum((episodes_dir / entry["file"]).stat().st_size for entry in chunk_meta)
    ep_size = ep_npz.stat().st_size + ep_meta_path.stat().st_size + chunk_bytes
    worst_pos = int(np.argmax(step0_maes))
    all_step0_sq = [float(np.mean(np.square(err))) for err in per_joint_errs]
    return EpisodeEvaluationSummary(
        episode_index=ep_idx,
        length=len(plan.actions),
        fps=plan.fps,
        tasks=plan.tasks,
        evaluated_frames=len(valid_indices),
        mae=round(float(np.mean(step0_maes)), 5),
        rmse=round(float(np.sqrt(np.mean(all_step0_sq))), 5),
        max_frame_mae=round(float(step0_maes[worst_pos]), 5),
        worst_frame_index=int(valid_indices[worst_pos]),
        size_bytes=ep_size,
    )


def _predict_chunk_2d(model: Any, obs: dict[str, Any]) -> np.ndarray:
    raw_chunk = np.asarray(model.predict_action_chunk(obs), dtype=np.float32)
    if raw_chunk.ndim == 3:
        return raw_chunk[0]
    if raw_chunk.ndim == 1:
        return raw_chunk[np.newaxis, :]
    return raw_chunk


class _ChunkWriter:
    """Accumulates quantized captures up to ``_ATTENTION_CHUNK_FRAMES`` and flushes bounded ``.npz`` chunks."""

    def __init__(self, episodes_dir: Path, episode_index: int) -> None:
        self._episodes_dir = episodes_dir
        self._episode_index = episode_index
        self._pending: list[_QuantizedCapture] = []
        self.chunk_meta: list[dict[str, Any]] = []
        self.all_have_attention = True
        self.layers: list[int] = []
        self.strip_prefix = ""
        self.slices_serialized: list[list[dict[str, Any]]] = []
        self.text_pieces: list[list[str]] = []
        self.text_offsets: list[int] = []
        self._activation_sets: list[set[str]] = []

    def append(self, cap: _QuantizedCapture, cam_specs: dict[str, ImageSpec]) -> None:
        self._pending.append(cap)
        if len(self._pending) >= _ATTENTION_CHUNK_FRAMES:
            self.flush(cam_specs)

    def flush(self, cam_specs: dict[str, ImageSpec]) -> None:
        if not self._pending:
            return
        chunk_idx = len(self.chunk_meta)
        start_pos = sum(int(item["count"]) for item in self.chunk_meta)
        chunk_name = f"episode_{self._episode_index}_chunk_{chunk_idx:04d}.npz"
        chunk_has_attn = _write_attention_chunk(self._episodes_dir / chunk_name, self._pending, cam_specs=cam_specs)
        self.all_have_attention = self.all_have_attention and chunk_has_attn
        if chunk_has_attn:
            if not self.layers:
                self.layers = list(self._pending[0].layers)
                self.strip_prefix = self._pending[0].strip_prefix
            for cap in self._pending:
                self.slices_serialized.append(_serialize_slices(cap.slices))
                self.text_pieces.append(cap.text_pieces)
                self.text_offsets.append(cap.text_slice_offset)
        self._activation_sets.append(
            {cam for cam in cam_specs if all(cam in cap.activations_u8 for cap in self._pending)}
        )
        self.chunk_meta.append({"file": chunk_name, "start": start_pos, "count": len(self._pending)})
        self._pending.clear()

    def activation_cameras(self, cam_specs: dict[str, ImageSpec]) -> list[str]:
        if not self._activation_sets:
            return []
        return [cam for cam in cam_specs if all(cam in s for s in self._activation_sets)]


def _evaluate_episode(
    *,
    model: Any,
    vision: VisionMaps | None,
    plan: _EpisodePlan,
    image_map: dict[str, str],
    episodes_dir: Path,
    cancel_event: MpEvent,
    on_frame: Any,
) -> EpisodeEvaluationSummary | None:
    resolved_images = _resolve_camera_map(image_map, plan.videos, image_only_cameras=plan.image_only_cameras)
    cam_specs: dict[str, ImageSpec] = {}
    model.reset()

    valid_indices: list[int] = []
    pred_chunks: list[np.ndarray] = []
    step0_maes: list[float] = []
    chunk_maes: list[float] = []
    per_joint_errs: list[list[float]] = []
    chunk_writer = _ChunkWriter(episodes_dir, plan.episode_index)

    unique_cams = list(dict.fromkeys(resolved_images.values()))
    # Decode in bounded frame batches to keep RGB memory small and respond quickly to cancellation.
    for batch_start in range(0, len(plan.sampled), _VIDEO_BATCH_SIZE):
        if cancel_event.is_set():
            return None
        batch_indices = plan.sampled[batch_start : batch_start + _VIDEO_BATCH_SIZE]
        decoded_by_cam = {
            cam_name: _sample_video_frames(
                plan.videos[cam_name][0],
                plan.videos[cam_name][1],
                plan.fps,
                batch_indices,
                cancel_event=cancel_event,
            )
            for cam_name in unique_cams
        }
        if cancel_event.is_set():
            return None
        for cam_name, cam_frames in decoded_by_cam.items():
            if cam_name not in cam_specs and (first_img := next(iter(cam_frames.values()), None)) is not None:
                cam_specs[cam_name] = ImageSpec(height=int(first_img.shape[0]), width=int(first_img.shape[1]))

        for f_idx in batch_indices:
            if cancel_event.is_set():
                return None
            frames_for_idx = {model_key: decoded_by_cam[cam].get(f_idx) for model_key, cam in resolved_images.items()}
            if any(img is None for img in frames_for_idx.values()):
                on_frame()
                continue
            obs: dict[str, Any] = {"state": plan.states[f_idx : f_idx + 1]}
            for model_key, img in frames_for_idx.items():
                obs[model_key] = img[np.newaxis]  # type: ignore[index]
            if f_idx < len(plan.frame_tasks) and plan.frame_tasks[f_idx]:
                obs["task"] = [plan.frame_tasks[f_idx]]

            raw_chunk = _predict_chunk_2d(model, obs)
            horizon = min(raw_chunk.shape[0], len(plan.actions) - f_idx)
            abs_err_slice = np.abs(raw_chunk[:horizon] - plan.actions[f_idx : f_idx + horizon])
            step0_err = abs_err_slice[0]

            valid_indices.append(f_idx)
            pred_chunks.append(raw_chunk)
            step0_maes.append(float(step0_err.mean()))
            chunk_maes.append(float(abs_err_slice.mean()))
            per_joint_errs.append(np.round(step0_err, 5).tolist())
            if vision is not None:
                chunk_writer.append(_quantize_captured_frame(vision.capture(cam_specs)), cam_specs)
            on_frame()

    if not valid_indices:
        raise ValueError(f"No frames could be evaluated for episode {plan.episode_index}")

    chunk_writer.flush(cam_specs)
    has_attention = (
        bool(chunk_writer.chunk_meta)
        and chunk_writer.all_have_attention
        and len(chunk_writer.slices_serialized) == len(valid_indices)
    )

    return _persist_episode_artifacts(
        episodes_dir=episodes_dir,
        plan=plan,
        cam_specs=cam_specs,
        valid_indices=valid_indices,
        pred_chunks=pred_chunks,
        step0_maes=step0_maes,
        chunk_maes=chunk_maes,
        per_joint_errs=per_joint_errs,
        chunk_meta=chunk_writer.chunk_meta,
        has_attention=has_attention,
        layers=chunk_writer.layers,
        slices_serialized=chunk_writer.slices_serialized,
        text_pieces=chunk_writer.text_pieces,
        text_offsets=chunk_writer.text_offsets,
        strip_prefix=chunk_writer.strip_prefix,
        activation_cameras=chunk_writer.activation_cameras(cam_specs),
    )


def _run_evaluation_worker(  # noqa: PLR0915
    run_dir_str: str,
    export_dir_str: str,
    dataset_path_str: str,
    cancel_event: MpEvent,
    training_dataset_path_str: str | None = None,
) -> None:
    """Child-process entrypoint: loads the model once, runs selected episodes, writes cached artifacts."""
    from physicalai.inference import InferenceModel

    run_dir = Path(run_dir_str)
    meta_path = run_dir / _META_FILE
    run = DatasetEvaluationRun.model_validate_json(meta_path.read_text(encoding="utf-8"))
    episodes_dir = run_dir / _EPISODES_DIR
    episodes_dir.mkdir(parents=True, exist_ok=True)

    def save_meta() -> None:
        run.size_bytes = _dir_size_bytes(run_dir)
        _write_json_atomic(meta_path, run.model_dump(mode="json"))

    def finish(status: str, *, error: str | None = None) -> None:
        run.status = status  # type: ignore[assignment]
        run.error = error
        if status == "completed":
            run.progress = 1.0
        run.completed_at = datetime.now(UTC)
        save_meta()

    vision: VisionMaps | None = None
    try:
        run.status = "running"
        save_meta()

        export_dir = Path(export_dir_str)
        state_dim, action_dim, image_map, _ = _read_manifest_spec(export_dir)
        expected_state_names, expected_action_names = _read_expected_feature_names(
            Path(training_dataset_path_str) if training_dataset_path_str else None
        )
        # Validate episode dimensions, joint schema, and camera availability BEFORE constructing/compiling the model.
        plans, total_frames = _build_episode_plans(
            Path(dataset_path_str),
            run.episode_indices,
            run.frame_stride,
            state_dim,
            action_dim,
            image_map=image_map,
            expected_state_names=expected_state_names,
            expected_action_names=expected_action_names,
        )
        run.frames_total = total_frames
        save_meta()

        from physicalai.inference.adapters.pytorch import TorchAdapter
        from physicalai.introspection import attach, capabilities_of

        model = InferenceModel(export_dir, backend=run.backend, device=run.device)
        torch_policy = model.adapter.policy if isinstance(model.adapter, TorchAdapter) else None
        if torch_policy is not None:
            lib_caps = capabilities_of(torch_policy, policy_name=run.policy, has_images=bool(image_map))
            run.introspection = IntrospectionCapabilities.model_validate(lib_caps.model_dump())
        else:
            run.introspection = IntrospectionCapabilities()
        if run.introspection.sources and torch_policy is not None:
            vision = attach(torch_policy, attention="attention" in run.introspection.sources, policy_name=run.policy)
            if vision is None:
                run.introspection = run.introspection.model_copy(
                    update={"sources": [], "supports_modality": False, "supports_tokens": False}
                )
        save_meta()

        def on_frame() -> None:
            run.frames_done += 1
            run.progress = round(run.frames_done / max(total_frames, 1), 4)
            if run.frames_done % 5 == 0 or run.frames_done == total_frames:
                save_meta()

        for plan in plans:
            summary = _evaluate_episode(
                model=model,
                vision=vision,
                plan=plan,
                image_map=image_map,
                episodes_dir=episodes_dir,
                cancel_event=cancel_event,
                on_frame=on_frame,
            )
            if summary is None:
                finish("cancelled")
                return
            run.episodes.append(summary)
            save_meta()

        finish("completed")
    except Exception as exc:
        logger.exception("Dataset evaluation run {} failed", run.id)
        finish("failed", error=str(exc))
    finally:
        if vision is not None:
            vision.close()


class DatasetEvaluationManager:
    """Manages offline dataset evaluation runs and cached episode inspection."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: dict[UUID, tuple[UUID, BaseProcess, MpEvent]] = {}
        self._deleting_models: set[UUID] = set()

    def list_runs(self, model_id: UUID) -> list[DatasetEvaluationRun]:
        """Return all cached evaluation runs for ``model_id``, newest first."""
        root = evaluations_root(model_id)
        if not root.is_dir():
            return []
        runs: list[DatasetEvaluationRun] = []
        for meta_path in root.glob(f"*/{_META_FILE}"):
            try:
                run = self._load_run_file(meta_path)
            except Exception:
                logger.warning("Skipping corrupt evaluation metadata at {}", meta_path)
                continue
            runs.append(run)
        runs.sort(key=lambda r: r.created_at, reverse=True)
        return runs

    def get_run(self, model_id: UUID, run_id: UUID) -> DatasetEvaluationRun:
        meta_path = evaluations_root(model_id) / str(run_id) / _META_FILE
        if not meta_path.is_file():
            raise ResourceNotFoundError(ResourceType.MODEL, str(run_id))
        return self._load_run_file(meta_path)

    def _load_run_file(self, meta_path: Path) -> DatasetEvaluationRun:
        run = DatasetEvaluationRun.model_validate_json(meta_path.read_text(encoding="utf-8"))
        # Reap zombie/orphaned runs if the server restarted mid-run.
        if run.status in {"pending", "running"}:
            with self._lock:
                entry = self._active.get(run.id)
                is_alive = entry is not None and entry[1].is_alive()
                if not is_alive:
                    self._active.pop(run.id, None)
            if not is_alive:
                # Re-read metadata in case the worker finished writing its final status right before exiting.
                refreshed = DatasetEvaluationRun.model_validate_json(meta_path.read_text(encoding="utf-8"))
                if refreshed.status not in {"pending", "running"}:
                    return refreshed
                refreshed.status = "failed"
                refreshed.error = refreshed.error or "Evaluation process exited unexpectedly"
                refreshed.completed_at = datetime.now(UTC)
                _write_json_atomic(meta_path, refreshed.model_dump(mode="json"))
                return refreshed
        return run

    def start_run(
        self,
        *,
        model: Model,
        dataset: Dataset,
        request: CreateDatasetEvaluationRequest,
        training_snapshot: Path | None = None,
    ) -> DatasetEvaluationRun:
        """Create and start a background evaluation process for the selected episodes."""
        if request.backend not in model.available_backends:
            raise ValueError(
                f"Model {model.name!r} has no {request.backend!r} export; available: {model.available_backends}"
            )
        export_dir = model.export_packages().get((request.backend, request.variant))
        if export_dir is None or not (export_dir / "manifest.json").is_file():
            raise ValueError(
                f"Model {model.name!r} has no {request.backend!r} ({request.variant}) export manifest on disk"
            )
        dataset_path = Path(dataset.path)
        if not (dataset_path / "meta" / "info.json").is_file():
            raise ValueError(f"Dataset {dataset.name!r} has no LeRobot metadata on disk")

        # Validate unique episode indices and frame-count cap before taking the single-run lock.
        episodes = list(dict.fromkeys(request.episode_indices))
        total_frames = _estimate_sampled_frames(dataset_path, episodes, request.frame_stride)
        if total_frames > MAX_EVALUATED_FRAMES_PER_RUN:
            raise ValueError(
                f"Selection evaluates {total_frames} frames, exceeding the {MAX_EVALUATED_FRAMES_PER_RUN}-frame limit. "
                "Increase frame stride or select fewer episodes."
            )
        fingerprint = _dataset_fingerprint(dataset_path)
        training_dataset_path = str(training_snapshot) if training_snapshot is not None else None

        with self._lock:
            if model.id in self._deleting_models:
                raise RuntimeError("Model is being deleted.")
            # Reap finished processes before enforcing the single-active-evaluation limit.
            for active_id, (_mid, proc, _ev) in list(self._active.items()):
                if not proc.is_alive():
                    self._active.pop(active_id, None)
            if self._active:
                raise RuntimeError("Another dataset inspection is already running. Cancel or wait for it to finish.")

            run_id = uuid4()
            run_dir = evaluations_root(model.id) / str(run_id)
            run_dir.mkdir(parents=True, exist_ok=True)

            run = DatasetEvaluationRun(
                id=run_id,
                model_id=model.id,
                project_id=model.project_id,
                dataset_id=dataset.id,
                dataset_name=dataset.name,
                model_name=model.name,
                policy=model.policy,
                backend=request.backend,
                device=request.device,
                variant=request.variant,
                frame_stride=request.frame_stride,
                episode_indices=episodes,
                status="pending",
                frames_total=total_frames,
                created_at=datetime.now(UTC),
                dataset_fingerprint=fingerprint,
            )
            _write_json_atomic(run_dir / _META_FILE, run.model_dump(mode="json"))

            ctx = multiprocessing.get_context("spawn")
            cancel_event = ctx.Event()
            proc = ctx.Process(
                target=_run_evaluation_worker,
                args=(str(run_dir), str(export_dir), str(dataset_path), cancel_event, training_dataset_path),
                name=f"DatasetEval-{run_id.hex[:8]}",
                daemon=True,
            )
            proc.start()
            self._active[run_id] = (model.id, proc, cancel_event)
            return run

    def cancel_run(self, model_id: UUID, run_id: UUID) -> DatasetEvaluationRun:
        """Request cancellation of a running evaluation."""
        run = self.get_run(model_id, run_id)
        with self._lock:
            entry = self._active.get(run_id)
            if entry is not None and entry[0] == model_id:
                _mid, proc, cancel_event = entry
                cancel_event.set()
                if not proc.is_alive():
                    self._active.pop(run_id, None)
        return run

    def _stop_active_run(self, run_id: UUID, *, model_id: UUID | None = None) -> None:
        """Stop and join ``run_id`` while keeping it registered until the process exits."""
        with self._lock:
            entry = self._active.get(run_id)
            if entry is None or (model_id is not None and entry[0] != model_id):
                return
            _mid, proc, cancel_event = entry
            cancel_event.set()
        proc.join(timeout=3.0)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=2.0)
        with self._lock:
            current = self._active.get(run_id)
            if current is not None and current[1] is proc and not proc.is_alive():
                self._active.pop(run_id, None)

    def delete_run(self, model_id: UUID, run_id: UUID) -> None:
        """Stop (if running) and delete cached files for an evaluation run."""
        run_dir = evaluations_root(model_id) / str(run_id)
        if not run_dir.exists():
            raise ResourceNotFoundError(ResourceType.MODEL, str(run_id))
        self._stop_active_run(run_id, model_id=model_id)
        shutil.rmtree(run_dir, ignore_errors=True)

    def stop_model_runs(self, model_id: UUID) -> None:
        """Stop and join any active evaluation workers for ``model_id`` and remove its cached runs."""
        with self._lock:
            run_ids = [rid for rid, (mid, _proc, _ev) in self._active.items() if mid == model_id]
        for rid in run_ids:
            self._stop_active_run(rid, model_id=model_id)
        delete_model_evaluations(model_id)

    @contextlib.asynccontextmanager
    async def block_model_runs(self, model_id: UUID) -> Any:
        """Reject new runs for ``model_id`` and stop active ones until the deletion finishes."""
        with self._lock:
            self._deleting_models.add(model_id)
        try:
            await asyncio.to_thread(self.stop_model_runs, model_id)
            yield
        finally:
            with self._lock:
                self._deleting_models.discard(model_id)

    async def shutdown(self) -> None:
        """Cancel and join any active evaluation workers during app shutdown."""
        with self._lock:
            run_ids = list(self._active.keys())
        for rid in run_ids:
            await asyncio.to_thread(self._stop_active_run, rid)

    def render_episode(  # noqa: PLR0915
        self,
        model_id: UUID,
        run_id: UUID,
        episode_index: int,
        options: VisionMapOptions,
        *,
        gallery_frame_index: int | None = None,
        gallery_only: bool = False,
    ) -> EpisodeEvaluationDetail:
        """Load cached episode predictions and render attention snapshots for ``options``."""
        from physicalai.introspection import CapturedFrame, render_captured_frame
        from physicalai.introspection import VisionMapOptions as LibVisionMapOptions

        run = self.get_run(model_id, run_id)
        ep_dir = evaluations_root(model_id) / str(run_id) / _EPISODES_DIR
        ep_npz = ep_dir / f"episode_{episode_index}.npz"
        ep_meta_path = ep_dir / f"episode_{episode_index}.json"
        if not ep_npz.is_file() or not ep_meta_path.is_file():
            raise ResourceNotFoundError(ResourceType.DATASET, f"episode {episode_index}")

        ep_meta = json.loads(ep_meta_path.read_text(encoding="utf-8"))
        current_fp = _dataset_fingerprint(get_settings().datasets_dir / str(run.dataset_id))
        if run.dataset_fingerprint is not None and current_fp != run.dataset_fingerprint:
            return EpisodeEvaluationDetail(
                run_id=run.id,
                episode_index=episode_index,
                fps=int(ep_meta["fps"]),
                length=int(ep_meta["length"]),
                action_keys=list(ep_meta.get("action_keys", [])),
                cameras=list(ep_meta.get("cameras", [])),
                tasks=list(ep_meta.get("tasks", [])),
                introspection=run.introspection,
                frames=[],
                dataset_stale=True,
            )
        cam_specs = {
            name: ImageSpec(height=int(spec["height"]), width=int(spec["width"]))
            for name, spec in ep_meta["camera_specs"].items()
        }

        with np.load(ep_npz) as data:
            frame_indices = [int(i) for i in data["frame_indices"].tolist()]
            predicted_chunks = data["predicted_chunks"]
            step0_mae = data["step0_mae"]
            chunk_mae = data["chunk_mae"]
            per_joint_err = data["per_joint_abs_error"]

        chunk_entries: list[dict[str, Any]] = list(ep_meta.get("attention_chunks", []))
        has_attention = bool(ep_meta.get("has_attention")) and bool(chunk_entries)
        activation_cameras = list(ep_meta.get("activation_cameras", []))

        frames: list[EvaluatedFramePrediction] = []
        attention: dict[int, AttentionSnapshot] = {}
        ema_scores: dict[str, tuple[tuple[int, ...], np.ndarray]] = {}

        layers = [int(layer) for layer in ep_meta.get("layers", [])]
        raw_slices = ep_meta.get("slices", [])
        text_pieces_all = ep_meta.get("text_pieces", [])
        text_offsets = ep_meta.get("text_offsets", [])
        strip_prefix = str(ep_meta.get("strip_prefix", ""))

        def build_captured(pos: int, chunk_data: Any, local_pos: int) -> CapturedFrame:
            attn_tensor = (
                _dequantize_attention(chunk_data["attention_u8"][local_pos], chunk_data["attention_scales"][local_pos])
                if has_attention and "attention_u8" in chunk_data and "attention_scales" in chunk_data
                else None
            )
            activations = {
                cam: (chunk_data[f"act_{cam}_u8"][local_pos].astype(np.float32) / 255.0)
                for cam in activation_cameras
                if f"act_{cam}_u8" in chunk_data
            }
            return CapturedFrame(
                layers=layers,
                attention=attn_tensor,
                slices=_deserialize_slices(raw_slices[pos]) if has_attention and pos < len(raw_slices) else [],
                activations=activations,
                text_pieces=text_pieces_all[pos] if has_attention and pos < len(text_pieces_all) else [],
                text_slice_offset=int(text_offsets[pos]) if has_attention and pos < len(text_offsets) else 0,
                strip_prefix=strip_prefix,
            )

        # Default gallery frame to the first evaluated frame when gallery is requested without a specific target.
        effective_gallery_frame = (
            gallery_frame_index if gallery_frame_index is not None else (frame_indices[0] if frame_indices else None)
        )

        if gallery_only and effective_gallery_frame is not None and effective_gallery_frame in frame_indices:
            pos = frame_indices.index(effective_gallery_frame)
            entry = next(
                (item for item in chunk_entries if int(item["start"]) <= pos < int(item["start"]) + int(item["count"])),
                None,
            )
            if entry is not None:
                chunk_path = _resolve_under_root(ep_dir, str(entry["file"]))
                with np.load(chunk_path) as chunk_data:
                    captured = build_captured(pos, chunk_data, pos - int(entry["start"]))
                gallery_opts = LibVisionMapOptions.model_validate(
                    options.model_copy(update={"include_head_gallery": True}).model_dump()
                )
                snap = render_captured_frame(captured, cam_specs, gallery_opts)
                if snap.head_gallery:
                    attention[effective_gallery_frame] = AttentionSnapshot(
                        head_gallery=AttentionSnapshot.model_validate(snap.model_dump()).head_gallery
                    )
            return EpisodeEvaluationDetail(
                run_id=run.id,
                episode_index=episode_index,
                fps=int(ep_meta["fps"]),
                length=int(ep_meta["length"]),
                action_keys=list(ep_meta.get("action_keys", [])),
                cameras=list(ep_meta.get("cameras", [])),
                tasks=list(ep_meta.get("tasks", [])),
                introspection=run.introspection,
                frames=[],
                attention=attention,
            )

        for pos, f_idx in enumerate(frame_indices):
            chunk = predicted_chunks[pos]
            frames.append(
                EvaluatedFramePrediction(
                    frame_index=f_idx,
                    predicted_chunk=np.round(chunk, 4).tolist(),
                    step0_action=np.round(chunk[0], 4).tolist(),
                    step0_mae=round(float(step0_mae[pos]), 5),
                    chunk_mae=round(float(chunk_mae[pos]), 5),
                    per_joint_abs_error=np.round(per_joint_err[pos], 5).tolist(),
                )
            )

        for entry in chunk_entries:
            start = int(entry["start"])
            count = int(entry["count"])
            chunk_path = _resolve_under_root(ep_dir, str(entry["file"]))
            with np.load(chunk_path) as chunk_data:
                for local_pos in range(count):
                    pos = start + local_pos
                    if pos >= len(frame_indices):
                        break
                    f_idx = frame_indices[pos]
                    captured = build_captured(pos, chunk_data, local_pos)
                    frame_opts = LibVisionMapOptions.model_validate(
                        (
                            options.model_copy(
                                update={
                                    "include_head_gallery": (
                                        options.include_head_gallery and f_idx == effective_gallery_frame
                                    )
                                }
                            )
                            if options.include_head_gallery
                            else options
                        ).model_dump()
                    )
                    snap = render_captured_frame(captured, cam_specs, frame_opts, ema_scores=ema_scores)
                    if snap.vision_maps or snap.modality_shares or snap.token_attention or snap.head_gallery:
                        attention[f_idx] = AttentionSnapshot.model_validate(snap.model_dump())

        return EpisodeEvaluationDetail(
            run_id=run.id,
            episode_index=episode_index,
            fps=int(ep_meta["fps"]),
            length=int(ep_meta["length"]),
            action_keys=list(ep_meta.get("action_keys", [])),
            cameras=list(ep_meta.get("cameras", [])),
            tasks=list(ep_meta.get("tasks", [])),
            introspection=run.introspection,
            frames=frames,
            attention=attention,
        )
