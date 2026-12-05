# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Offline evaluation of a model export over selected LeRobot dataset episodes.

Runs in a child process (so model loading/compilation and inference never block
the API event loop), stores compact quantized attention + action predictions on
disk under ``settings.cache_dir / "evaluations" / <model_id> / <run_id>``, and
renders per-episode :class:`AttentionSnapshot` maps on demand using the exact
same :mod:`workers.vision_maps` scoring logic as live inference.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import multiprocessing
import shutil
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
from schemas.runtime_session import AttentionSnapshot, VisionMapOptions
from settings import get_settings
from workers.vision_maps import (
    AttentionSlice,
    CapturedFrame,
    VisionMaps,
    attach,
    capabilities_of,
    render_captured_frame,
)

if TYPE_CHECKING:
    from multiprocessing.process import BaseProcess
    from multiprocessing.synchronize import Event as MpEvent

    from schemas.dataset import Dataset
    from schemas.model import Model

MAX_EVALUATED_FRAMES_PER_RUN = 2000
"""Safety cap so a single accidental stride-1 selection across dozens of episodes cannot fill disk."""

_META_FILE = "meta.json"
_EPISODES_DIR = "episodes"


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
    """Quantize ``(M, L, H, K)`` float32 attention weights to ``uint8`` + per-``(M, L, H)`` float16 scale."""
    clipped = np.maximum(arr.astype(np.float32, copy=False), 0.0)
    scales = clipped.max(axis=-1).astype(np.float16)  # (M, L, H)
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
    video_path: Path, start_timestamp: float, fps: int, frame_indices: list[int]
) -> dict[int, np.ndarray]:
    """Decode sampled RGB frames from an episode video segment sequentially (fast on AV1/H.264)."""
    import av

    targets = sorted(set(frame_indices))
    if not targets:
        return {}
    decoded: dict[int, np.ndarray] = {}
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
            if target_pos >= len(targets):
                break
            pts = frame.pts
            if pts is None:
                continue
            t = float(pts * time_base)
            if t + half_frame < target_times[target_pos]:
                continue
            rgb = frame.to_ndarray(format="rgb24")
            while target_pos < len(targets) and t + half_frame >= target_times[target_pos]:
                decoded[targets[target_pos]] = rgb
                target_pos += 1
    return decoded


def _read_episode_rows(
    dataset_path: Path, episode_index: int
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, tuple[Path, float, float]], int, list[str]]:
    """Read episode states, actions, tasks, video paths/offsets, fps, and action keys directly from LeRobot v3 files."""
    import pandas as pd

    info = json.loads((dataset_path / "meta" / "info.json").read_text(encoding="utf-8"))
    fps = int(info["fps"])
    action_keys = list(info.get("features", {}).get("action", {}).get("names", []))
    data_template: str = info["data_path"]
    video_template: str = info["video_path"]
    video_keys = [key for key, ft in info.get("features", {}).items() if ft.get("dtype") in {"video", "image"}]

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
    data_file = dataset_path / data_template.format(chunk_index=chunk_idx, file_index=file_idx)
    data_df = pd.read_parquet(data_file)
    ep_df = data_df[data_df["episode_index"] == episode_index].sort_values("frame_index")
    if ep_df.empty:
        raise ValueError(f"No data frames found for episode {episode_index}")

    states = np.stack([np.asarray(row, dtype=np.float32) for row in ep_df["observation.state"]])
    actions = np.stack([np.asarray(row, dtype=np.float32) for row in ep_df["action"]])

    tasks_raw = ep_row.get("tasks")
    if isinstance(tasks_raw, np.ndarray):
        tasks = [str(t) for t in tasks_raw.tolist()]
    elif isinstance(tasks_raw, list):
        tasks = [str(t) for t in tasks_raw]
    else:
        tasks = []

    if not tasks and "task_index" in ep_df:
        tasks_df = pd.read_parquet(dataset_path / "meta" / "tasks.parquet")
        task_indices = {int(i) for i in ep_df["task_index"].unique()}
        if "task_index" in tasks_df.columns:
            tasks = [str(idx) for idx, row in tasks_df.iterrows() if int(row["task_index"]) in task_indices]

    videos: dict[str, tuple[Path, float, float]] = {}
    for vkey in video_keys:
        v_chunk = int(ep_row[f"videos/{vkey}/chunk_index"])
        v_file = int(ep_row[f"videos/{vkey}/file_index"])
        v_start = float(ep_row[f"videos/{vkey}/from_timestamp"])
        v_end = float(ep_row[f"videos/{vkey}/to_timestamp"])
        cam_name = vkey.removeprefix("observation.images.")
        v_path = dataset_path / video_template.format(video_key=vkey, chunk_index=v_chunk, file_index=v_file)
        videos[cam_name] = (v_path, v_start, v_end)

    return states, actions, tasks, videos, fps, action_keys


@dataclass
class _EpisodePlan:
    episode_index: int
    states: np.ndarray
    actions: np.ndarray
    tasks: list[str]
    videos: dict[str, tuple[Path, float, float]]
    fps: int
    action_keys: list[str]
    sampled: list[int]


def _estimate_sampled_frames(dataset_path: Path, episode_indices: list[int], frame_stride: int) -> int:
    """Quickly validate episode existence and total sampled frames from episode metadata shards."""
    import pandas as pd

    lengths: dict[int, int] = {}
    for shard in sorted((dataset_path / "meta" / "episodes").glob("chunk-*/file-*.parquet")):
        df = pd.read_parquet(shard, columns=["episode_index", "length"])
        for row in df.itertuples(index=False):
            lengths[int(row.episode_index)] = int(row.length)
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


def _build_episode_plans(
    dataset_path: Path, episode_indices: list[int], frame_stride: int, state_dim: int, action_dim: int = 0
) -> tuple[list[_EpisodePlan], int]:
    plans: list[_EpisodePlan] = []
    total_frames = 0
    for ep_idx in episode_indices:
        states, actions, tasks, videos, fps, action_keys = _read_episode_rows(dataset_path, ep_idx)
        if state_dim and states.shape[1] != state_dim:
            raise ValueError(
                f"Model expects {state_dim} state dims, but dataset episode {ep_idx} has {states.shape[1]}"
            )
        if action_dim and actions.shape[1] != action_dim:
            raise ValueError(
                f"Model outputs {action_dim} action dims, but dataset episode {ep_idx} has {actions.shape[1]}"
            )
        sampled = list(range(0, len(actions), frame_stride))
        if sampled[-1] != len(actions) - 1 and len(actions) > 1:
            sampled.append(len(actions) - 1)
        plans.append(_EpisodePlan(ep_idx, states, actions, tasks, videos, fps, action_keys, sampled))
        total_frames += len(sampled)

    if total_frames > MAX_EVALUATED_FRAMES_PER_RUN:
        raise ValueError(
            f"Selection evaluates {total_frames} frames, exceeding the {MAX_EVALUATED_FRAMES_PER_RUN}-frame limit. "
            "Increase frame stride or select fewer episodes."
        )
    return plans, total_frames


def _resolve_camera_map(image_map: dict[str, str], videos: dict[str, tuple[Path, float, float]]) -> dict[str, str]:
    resolved: dict[str, str] = {}
    for model_key, cam_name in image_map.items():
        if cam_name:
            if cam_name not in videos:
                raise ValueError(f"Model expects camera {cam_name!r}, dataset has {sorted(videos)}")
            resolved[model_key] = cam_name
        else:
            if not videos:
                raise ValueError("Model expects a camera image, but the dataset has no videos")
            resolved[model_key] = next(iter(videos))
    return resolved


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
    captured: list[CapturedFrame],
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

    attn_frames = [cap for cap in captured if cap.attention is not None and cap.slices]
    has_attention = len(attn_frames) == len(valid_indices) and len(attn_frames) > 0
    if has_attention:
        max_k = max(cap.attention.shape[-1] for cap in attn_frames if cap.attention is not None)
        padded_attn = [
            np.pad(cap.attention, ((0, 0), (0, 0), (0, max_k - cap.attention.shape[-1])), mode="constant")
            if cap.attention.shape[-1] < max_k
            else cap.attention
            for cap in attn_frames
            if cap.attention is not None
        ]
        quant, scales = _quantize_attention(np.stack(padded_attn, axis=0))
        arrays["attention_u8"] = quant
        arrays["attention_scales"] = scales

    activation_cameras: list[str] = []
    for cam_name in cam_specs:
        grids = [cap.activations[cam_name] for cap in captured if cam_name in cap.activations]
        if len(grids) == len(valid_indices) and grids:
            stacked_act = np.stack(grids, axis=0)
            arrays[f"act_{cam_name}_u8"] = np.clip(np.rint(stacked_act * 255.0), 0, 255).astype(np.uint8)
            activation_cameras.append(cam_name)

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
        "layers": attn_frames[0].layers if has_attention else [],
        "slices": [_serialize_slices(cap.slices) for cap in attn_frames] if has_attention else [],
        "text_pieces": [cap.text_pieces for cap in attn_frames] if has_attention else [],
        "text_offsets": [cap.text_slice_offset for cap in attn_frames] if has_attention else [],
        "strip_prefix": attn_frames[0].strip_prefix if has_attention else "",
        "activation_cameras": activation_cameras,
    }
    _write_json_atomic(ep_meta_path, ep_meta)

    ep_size = ep_npz.stat().st_size + ep_meta_path.stat().st_size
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
    resolved_images = _resolve_camera_map(image_map, plan.videos)
    decoded_by_cam = {
        cam_name: _sample_video_frames(plan.videos[cam_name][0], plan.videos[cam_name][1], plan.fps, plan.sampled)
        for cam_name in dict.fromkeys(resolved_images.values())
    }
    cam_specs: dict[str, ImageSpec] = {}
    for cam_name, cam_frames in decoded_by_cam.items():
        first_img = next(iter(cam_frames.values()), None)
        if first_img is None:
            raise ValueError(f"Could not decode frames for camera {cam_name!r} in episode {plan.episode_index}")
        cam_specs[cam_name] = ImageSpec(height=int(first_img.shape[0]), width=int(first_img.shape[1]))

    task_text = plan.tasks[0] if plan.tasks else ""
    model.reset()

    valid_indices: list[int] = []
    pred_chunks: list[np.ndarray] = []
    step0_maes: list[float] = []
    chunk_maes: list[float] = []
    per_joint_errs: list[list[float]] = []
    captured: list[CapturedFrame] = []

    for f_idx in plan.sampled:
        if cancel_event.is_set():
            return None
        obs: dict[str, Any] = {"state": plan.states[f_idx : f_idx + 1]}
        frames_for_idx = {model_key: decoded_by_cam[cam].get(f_idx) for model_key, cam in resolved_images.items()}
        if any(img is None for img in frames_for_idx.values()):
            on_frame()
            continue
        for model_key, img in frames_for_idx.items():
            obs[model_key] = img[np.newaxis]  # type: ignore[index]
        if task_text:
            obs["task"] = [task_text]

        raw_chunk = np.asarray(model.predict_action_chunk(obs), dtype=np.float32)
        if raw_chunk.ndim == 3:
            raw_chunk = raw_chunk[0]
        elif raw_chunk.ndim == 1:
            raw_chunk = raw_chunk[np.newaxis, :]

        horizon = min(raw_chunk.shape[0], len(plan.actions) - f_idx)
        abs_err_slice = np.abs(raw_chunk[:horizon] - plan.actions[f_idx : f_idx + horizon])
        step0_err = abs_err_slice[0]

        valid_indices.append(f_idx)
        pred_chunks.append(raw_chunk)
        step0_maes.append(float(step0_err.mean()))
        chunk_maes.append(float(abs_err_slice.mean()))
        per_joint_errs.append(np.round(step0_err, 5).tolist())
        if vision is not None:
            captured.append(vision.capture(cam_specs))
        on_frame()

    if not valid_indices:
        raise ValueError(f"No frames could be evaluated for episode {plan.episode_index}")

    return _persist_episode_artifacts(
        episodes_dir=episodes_dir,
        plan=plan,
        cam_specs=cam_specs,
        valid_indices=valid_indices,
        pred_chunks=pred_chunks,
        step0_maes=step0_maes,
        chunk_maes=chunk_maes,
        per_joint_errs=per_joint_errs,
        captured=captured,
    )


def _run_evaluation_worker(
    run_dir_str: str,
    export_dir_str: str,
    dataset_path_str: str,
    cancel_event: MpEvent,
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
        model = InferenceModel(export_dir, backend=run.backend, device=run.device)
        run.introspection = capabilities_of(
            model, policy_name=run.policy, backend=run.backend, has_images=bool(image_map)
        )
        if run.introspection.sources:
            vision = attach(model, attention="attention" in run.introspection.sources, policy_name=run.policy)
        plans, total_frames = _build_episode_plans(
            Path(dataset_path_str), run.episode_indices, run.frame_stride, state_dim, action_dim
        )
        run.frames_total = total_frames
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
            vision.cleanup.close()


class DatasetEvaluationManager:
    """Manages offline dataset evaluation runs and cached episode inspection."""

    def __init__(self) -> None:
        self._active: dict[UUID, tuple[BaseProcess, MpEvent]] = {}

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
            entry = self._active.get(run.id)
            if entry is None or not entry[0].is_alive():
                self._active.pop(run.id, None)
                run.status = "failed"
                run.error = run.error or "Evaluation process exited unexpectedly"
                run.completed_at = datetime.now(UTC)
                _write_json_atomic(meta_path, run.model_dump(mode="json"))
        return run

    def start_run(
        self,
        *,
        model: Model,
        dataset: Dataset,
        request: CreateDatasetEvaluationRequest,
    ) -> DatasetEvaluationRun:
        """Create and start a background evaluation process for the selected episodes."""
        # Reap finished processes before enforcing the single-active-evaluation limit.
        for active_id, (proc, _ev) in list(self._active.items()):
            if not proc.is_alive():
                self._active.pop(active_id, None)
        if self._active:
            raise RuntimeError("Another dataset inspection is already running. Cancel or wait for it to finish.")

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

        # Validate unique episode indices and frame-count cap before spawning a child process.
        episodes = list(dict.fromkeys(request.episode_indices))
        total_frames = _estimate_sampled_frames(dataset_path, episodes, request.frame_stride)
        if total_frames > MAX_EVALUATED_FRAMES_PER_RUN:
            raise ValueError(
                f"Selection evaluates {total_frames} frames, exceeding the {MAX_EVALUATED_FRAMES_PER_RUN}-frame limit. "
                "Increase frame stride or select fewer episodes."
            )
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
        )
        _write_json_atomic(run_dir / _META_FILE, run.model_dump(mode="json"))

        ctx = multiprocessing.get_context("spawn")
        cancel_event = ctx.Event()
        proc = ctx.Process(
            target=_run_evaluation_worker,
            args=(str(run_dir), str(export_dir), str(dataset_path), cancel_event),
            name=f"DatasetEval-{run_id.hex[:8]}",
            daemon=True,
        )
        proc.start()
        self._active[run_id] = (proc, cancel_event)
        return run

    def cancel_run(self, model_id: UUID, run_id: UUID) -> DatasetEvaluationRun:
        """Request cancellation of a running evaluation."""
        run = self.get_run(model_id, run_id)
        entry = self._active.get(run_id)
        if entry is not None:
            proc, cancel_event = entry
            cancel_event.set()
            if not proc.is_alive():
                self._active.pop(run_id, None)
        return run

    def delete_run(self, model_id: UUID, run_id: UUID) -> None:
        """Stop (if running) and delete cached files for an evaluation run."""
        entry = self._active.pop(run_id, None)
        if entry is not None:
            proc, cancel_event = entry
            cancel_event.set()
            proc.join(timeout=3.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
        run_dir = evaluations_root(model_id) / str(run_id)
        if not run_dir.exists():
            raise ResourceNotFoundError(ResourceType.MODEL, str(run_id))
        shutil.rmtree(run_dir, ignore_errors=True)

    async def shutdown(self) -> None:
        """Cancel and join any active evaluation workers during app shutdown."""
        active = list(self._active.items())
        self._active.clear()
        for _run_id, (proc, cancel_event) in active:
            cancel_event.set()
            await asyncio.to_thread(proc.join, 3.0)
            if proc.is_alive():
                proc.terminate()
                await asyncio.to_thread(proc.join, 2.0)

    def render_episode(
        self,
        model_id: UUID,
        run_id: UUID,
        episode_index: int,
        options: VisionMapOptions,
        *,
        gallery_frame_index: int | None = None,
    ) -> EpisodeEvaluationDetail:
        """Load cached episode predictions and render attention snapshots for ``options``."""
        run = self.get_run(model_id, run_id)
        ep_dir = evaluations_root(model_id) / str(run_id) / _EPISODES_DIR
        ep_npz = ep_dir / f"episode_{episode_index}.npz"
        ep_meta_path = ep_dir / f"episode_{episode_index}.json"
        if not ep_npz.is_file() or not ep_meta_path.is_file():
            raise ResourceNotFoundError(ResourceType.DATASET, f"episode {episode_index}")

        ep_meta = json.loads(ep_meta_path.read_text(encoding="utf-8"))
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
            has_attention = bool(ep_meta.get("has_attention")) and "attention_u8" in data
            attn_u8 = data["attention_u8"] if has_attention else None
            attn_scales = data["attention_scales"] if has_attention else None
            act_arrays = {
                cam: data[f"act_{cam}_u8"] for cam in ep_meta.get("activation_cameras", []) if f"act_{cam}_u8" in data
            }

        frames: list[EvaluatedFramePrediction] = []
        attention: dict[int, AttentionSnapshot] = {}
        ema_scores: dict[str, np.ndarray] = {}

        layers = [int(layer) for layer in ep_meta.get("layers", [])]
        raw_slices = ep_meta.get("slices", [])
        text_pieces_all = ep_meta.get("text_pieces", [])
        text_offsets = ep_meta.get("text_offsets", [])
        strip_prefix = str(ep_meta.get("strip_prefix", ""))

        # Default gallery frame to the first evaluated frame when gallery is requested without a specific target.
        effective_gallery_frame = (
            gallery_frame_index if gallery_frame_index is not None else (frame_indices[0] if frame_indices else None)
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

            attn_tensor = (
                _dequantize_attention(attn_u8[pos], attn_scales[pos])
                if has_attention and attn_u8 is not None and attn_scales is not None
                else None
            )
            activations = {cam: (arr[pos].astype(np.float32) / 255.0) for cam, arr in act_arrays.items()}
            captured = CapturedFrame(
                layers=layers,
                attention=attn_tensor,
                slices=_deserialize_slices(raw_slices[pos]) if has_attention and pos < len(raw_slices) else [],
                activations=activations,
                text_pieces=text_pieces_all[pos] if has_attention and pos < len(text_pieces_all) else [],
                text_slice_offset=int(text_offsets[pos]) if has_attention and pos < len(text_offsets) else 0,
                strip_prefix=strip_prefix,
            )
            frame_opts = (
                options.model_copy(
                    update={"include_head_gallery": options.include_head_gallery and f_idx == effective_gallery_frame}
                )
                if options.include_head_gallery
                else options
            )
            snap = render_captured_frame(captured, cam_specs, frame_opts, ema_scores=ema_scores)
            if snap.vision_maps or snap.modality_shares or snap.token_attention or snap.head_gallery:
                attention[f_idx] = snap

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
