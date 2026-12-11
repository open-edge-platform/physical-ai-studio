"""Write approved frame ranges through LeRobot's v3 writer, which rebuilds indices, video offsets and stats."""

from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from lerobot.datasets.io_utils import load_episodes, load_info, load_tasks, write_info
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import DatasetInfo
from lerobot.datasets.video_utils import decode_video_frames_pyav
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
    for batch in data.to_batches(max_chunksize=8):
        rows = batch.to_pylist()
        videos = {
            key: decode_video_frames_pyav(
                path,
                [episode[f"videos/{key}/from_timestamp"] + row["timestamp"] for row in rows],
                tolerance_s=0.49 / info.fps,
                return_uint8=True,
            )
            .permute(0, 2, 3, 1)
            .numpy()
            for key, path in video_paths.items()
        }
        for i, row in enumerate(rows):
            frame = {key: _feature_value(feature, row[key]) for key, feature in features.items()}
            frame.update({key: images[i] for key, images in videos.items()})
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
