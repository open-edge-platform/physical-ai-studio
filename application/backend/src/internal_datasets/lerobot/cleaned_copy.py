"""Write approved frame ranges through LeRobot's v3 writer, which rebuilds indices, video offsets and stats."""

from collections.abc import Generator
from contextlib import ExitStack, closing
from io import BytesIO
from pathlib import Path
from typing import Any

import av
import numpy as np
import pyarrow.parquet as pq
from lerobot.datasets.io_utils import load_episodes, load_info, load_tasks, write_info
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import DatasetInfo
from lerobot.utils.constants import DEFAULT_FEATURES
from PIL import Image

from internal_datasets.lerobot.video_encoding_settings import VideoEncodingSettings


def _source_shard(root: Path, template: str, episode: dict, prefix: str, **fields: str) -> Path:
    path = (
        root
        / template.format(
            chunk_index=episode[f"{prefix}/chunk_index"], file_index=episode[f"{prefix}/file_index"], **fields
        )
    ).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Invalid dataset shard path")
    return path


def _feature_value(feature: dict, value: Any) -> Any:
    if feature["dtype"] == "image":
        # LeRobot embeds images in parquet; never follow filenames supplied by an import.
        with Image.open(BytesIO(value["bytes"])) as image:
            return np.array(image)
    if feature["dtype"] in ("string", "language"):
        return value
    array = np.asarray(value, dtype=feature["dtype"])
    return np.atleast_1d(array) if feature["shape"] == (1,) else array


def _decode_video_frames(path: Path, timestamps: list[float], tolerance_s: float) -> Generator[np.ndarray]:
    """Open the shard once, seek to the first kept frame, and yield RGB arrays in timestamp order."""
    if not timestamps:
        return
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.time_base is None:
            raise ValueError(f"Video stream in {path} has no time base")
        container.seek(
            max(0, round(timestamps[0] / stream.time_base) - 1), backward=True, any_frame=False, stream=stream
        )
        decoded = (
            (float(frame.pts * stream.time_base), frame) for frame in container.decode(stream) if frame.pts is not None
        )
        previous: tuple[float, av.VideoFrame] | None = None
        current = next(decoded, None)
        for target in timestamps:
            while current is not None and current[0] < target:
                previous = current
                current = next(decoded, None)
            candidates = [item for item in (previous, current) if item is not None]
            if not candidates:
                raise ValueError(f"No video frames decoded from {path}")
            best_ts, best_frame = min(candidates, key=lambda item: abs(item[0] - target))
            if abs(best_ts - target) >= tolerance_s:
                raise ValueError(f"No video frame within {tolerance_s}s of {target}s in {path}")
            yield best_frame.to_ndarray(format="rgb24")


def _copy_episode(
    writer: LeRobotDataset, root: Path, info: DatasetInfo, episode: dict, kept: tuple[int, int], tasks: dict[int, str]
) -> None:
    index = episode["episode_index"]
    start, end = kept
    if not 0 <= start < end <= episode["length"]:
        raise ValueError(f"Invalid kept range for episode {index}")
    path = _source_shard(root, info.data_path, episode, "data")
    data = pq.read_table(
        path, filters=[("episode_index", "=", index), ("frame_index", ">=", start), ("frame_index", "<", end)]
    )
    if data["frame_index"].to_pylist() != list(range(start, end)):
        raise ValueError(f"Frame indices disagree with episode {index} metadata")
    video_paths = {
        key: _source_shard(root, info.video_path, episode, f"videos/{key}", video_key=key)
        for key in writer.meta.video_keys
        if info.video_path is not None
    }
    features = {k: v for k, v in info.features.items() if k not in DEFAULT_FEATURES and k not in video_paths}
    timestamps = data["timestamp"].to_pylist()
    tolerance_s = 0.49 / info.fps
    with ExitStack() as stack:
        video_streams = {
            key: stack.enter_context(
                closing(
                    _decode_video_frames(
                        video_path,
                        [episode[f"videos/{key}/from_timestamp"] + ts for ts in timestamps],
                        tolerance_s,
                    )
                )
            )
            for key, video_path in video_paths.items()
        }
        for batch in data.to_batches(max_chunksize=64):
            for row in batch.to_pylist():
                frame = {key: _feature_value(feature, row[key]) for key, feature in features.items()}
                frame.update({key: next(stream) for key, stream in video_streams.items()})
                writer.add_frame({**frame, "task": tasks[row["task_index"]]})
    writer.save_episode(parallel_encoding=False)


def write_cleaned_copy(source: Path, destination: Path, kept: dict[int, tuple[int, int]]) -> None:
    """Keep every episode, trimming only those with an approved half-open range."""
    root = source.resolve()
    info = load_info(root)
    if info.total_episodes == 0 or info.codebase_version != "v3.0":
        raise ValueError("A recorded LeRobot v3 dataset is required")
    episodes = load_episodes(root)
    indices = range(info.total_episodes)
    if list(episodes["episode_index"]) != list(indices) or any(i not in indices for i in kept):
        raise ValueError("Episode indices disagree with dataset metadata")
    if any(key in ("", ".", "..") or "/" in key or "\\" in key for key in info.features):
        raise ValueError("Invalid dataset feature name")
    task_table = load_tasks(root)
    tasks = dict(zip(task_table["task_index"], task_table.index, strict=True))
    writer = LeRobotDataset.create(
        repo_id=destination.name,
        root=destination,
        fps=info.fps,
        features=info.features,
        robot_type=info.robot_type,
        use_videos=info.video_path is not None,
        **VideoEncodingSettings(streaming_encoding=False).to_lerobot_write_kwargs(),
    )
    try:
        if writer.meta.depth_keys:
            raise ValueError("Studio does not support depth recording")
        writer.meta.info.tools = info.tools
        for episode in episodes:
            if not isinstance(episode, dict):
                raise ValueError("Invalid episode metadata")
            _copy_episode(
                writer, root, info, episode, kept.get(episode["episode_index"], (0, episode["length"])), tasks
            )
    finally:
        writer.finalize()
    # Episode indices are unchanged, so imported train/validation partitions still apply.
    if info.splits != writer.meta.info.splits:
        writer.meta.info.splits = info.splits
        write_info(writer.meta.info, destination)
