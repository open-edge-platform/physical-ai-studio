# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Read LeRobot v3.0 datasets with upstream GR00T's episode loader.

GR00T N1.7 reads LeRobot v2.1: one parquet file and one MP4 file per episode,
listed in ``meta/episodes.jsonl`` and ``meta/tasks.jsonl``. LeRobot v3.0, which
Studio records, keeps many episodes in each parquet and MP4 file and records
each episode's files and video start time in ``meta/episodes/``.

`install` teaches ``LeRobotEpisodeLoader`` the v3.0 layout. For a v3.0 dataset,
the loader reads the episode and task tables from parquet, takes the episode's
rows from its data file, and decodes its frames from the video file by position,
as upstream does for v2.1: the episode's first frame follows the frames of the
episodes before it, which its start time times the frame rate counts. A v2.1
dataset takes the upstream path unchanged. Both still need GR00T's
``meta/modality.json``.

The functions before `install` need only pandas and pyarrow, so the host's
tests run them without GR00T.
"""

from __future__ import annotations

import contextlib
import json
import operator
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback (Windows).
    fcntl = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from collections.abc import Generator

STATISTICS = ("mean", "std", "min", "max", "q01", "q99")
"""Statistics GR00T normalizes with; LeRobot's ``meta/stats.json`` has them since LeRobot added quantiles."""

_FRAME_TOLERANCE = 0.01  # In frames; LeRobot itself reads frames within 0.1 ms of their time.
_INSTALLED = "_physicalai_lerobot_v3"
_EPISODES = "_physicalai_lerobot_v3_episodes"


def read_info(dataset_path: str | Path) -> dict[str, Any]:
    """Return the dataset's ``meta/info.json``.

    Returns:
        The parsed file.
    """
    return json.loads((Path(dataset_path) / "meta" / "info.json").read_text(encoding="utf-8"))


def is_v3(dataset_path: str | Path) -> bool:
    """Return whether the dataset uses the LeRobot v3 layout.

    Returns:
        True for codebase version ``v3.x``.
    """
    return str(read_info(dataset_path).get("codebase_version", "")).startswith("v3.")


def read_episodes(dataset_path: str | Path) -> list[dict[str, Any]]:
    """Return each episode's metadata row, in episode order.

    Rows keep LeRobot's column names, such as ``length``, ``tasks``,
    ``data/file_index``, and ``videos/<key>/from_timestamp``. The per-episode
    statistics columns are not read.

    Returns:
        One mapping per episode.

    Raises:
        FileNotFoundError: If the dataset has no ``meta/episodes/`` tables.
    """
    root = Path(dataset_path)
    files = sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    if not files:
        msg = f"{root} has no LeRobot v3.0 episode tables in meta/episodes/."
        raise FileNotFoundError(msg)
    episodes: list[dict[str, Any]] = []
    for path in files:
        columns = [name for name in pq.read_schema(path).names if not name.startswith("stats/")]
        episodes.extend(pq.read_table(path, columns=columns).to_pylist())
    return sorted(episodes, key=operator.itemgetter("episode_index"))


def read_tasks(dataset_path: str | Path) -> dict[int, str]:
    """Return the task text for each task index, from ``meta/tasks.parquet``.

    Returns:
        Task index to task text.
    """
    tasks = pd.read_parquet(Path(dataset_path) / "meta" / "tasks.parquet")
    texts = tasks["task"] if "task" in tasks.columns else tasks.index  # LeRobot indexes the table by its text.
    return {int(index): str(text) for index, text in zip(tasks["task_index"], texts, strict=True)}


def read_episode_rows(dataset_path: str | Path, data_path: str, episode: dict[str, Any]) -> pd.DataFrame:
    """Return the episode's rows from the data file it shares with other episodes, in frame order.

    Returns:
        The rows, indexed from zero.
    """
    path = Path(dataset_path) / data_path.format(
        chunk_index=episode["data/chunk_index"],
        file_index=episode["data/file_index"],
    )
    rows = pd.read_parquet(path, filters=[("episode_index", "==", episode["episode_index"])])
    return rows.sort_values("frame_index").reset_index(drop=True)


def frame_indices(
    dataset_path: str | Path,
    video_path: str,
    episode: dict[str, Any],
    video_key: str,
    indices: np.ndarray,
    fps: float,
) -> tuple[Path, np.ndarray]:
    """Locate the episode's frames *indices* of *video_key* in the video file it shares with other episodes.

    The episode starts after the frames of the episodes before it in the file;
    its start time times the frame rate counts them. Decoding by position, as
    upstream does for v2.1, avoids looking frames up by time: torchcodec returns
    the previous frame for a time that rounding puts just before a frame starts.

    Returns:
        The video file and the frames' positions in it.

    Raises:
        ValueError: If the episode's start time falls between two frames.
    """
    prefix = f"videos/{video_key}/"
    path = Path(dataset_path) / video_path.format(
        video_key=video_key,
        chunk_index=episode[prefix + "chunk_index"],
        file_index=episode[prefix + "file_index"],
    )
    start = float(episode[prefix + "from_timestamp"]) * fps
    first = round(start)
    if abs(start - first) > _FRAME_TOLERANCE:
        msg = f"Episode {episode['episode_index']} starts {start / fps} s into {path}, between two frames at {fps} fps."
        raise ValueError(msg)
    return path, first + np.asarray(indices, dtype=np.int64)


def missing_statistics(dataset_path: str | Path) -> list[str]:
    """Return the float features whose ``meta/stats.json`` entry lacks a statistic GR00T needs.

    Returns:
        Feature names, in ``meta/info.json`` order.
    """
    root = Path(dataset_path)
    features = [name for name, spec in read_info(root).get("features", {}).items() if "float" in spec.get("dtype", "")]
    path = root / "meta" / "stats.json"
    stats = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return [
        name
        for name in features
        if not isinstance(stats.get(name), dict) or any(statistic not in stats[name] for statistic in STATISTICS)
    ]


@contextlib.contextmanager
def _stats_lock(path: Path) -> Generator[None, None, None]:
    if fcntl is None:
        yield
        return
    lock_path = path.with_name(f".{path.name}.lock")
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def add_statistics(dataset_path: str | Path, computed: dict[str, dict[str, Any]]) -> list[str]:
    """Add the statistics in *computed* that LeRobot's ``meta/stats.json`` lacks, keeping every entry it has.

    Upstream GR00T replaces ``meta/stats.json`` with its own statistics when any
    is missing. In a v3.0 dataset that file is LeRobot's, with entries GR00T does
    not compute (image statistics, counts, other quantiles), so they are merged
    instead.

    Returns:
        The added statistics, as ``feature.statistic``.
    """
    path = Path(dataset_path) / "meta" / "stats.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with _stats_lock(path):
        stats = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        added: list[str] = []
        for feature, values in computed.items():
            entry = stats.setdefault(feature, {})
            for statistic, value in values.items():
                if statistic not in entry:
                    entry[statistic] = value
                    added.append(f"{feature}.{statistic}")
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".partial",
                delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(json.dumps(stats, indent=4))
            tmp_path.replace(path)
        except BaseException:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise
    return added


def install() -> None:
    """Teach upstream GR00T's episode loader and statistics step the LeRobot v3.0 layout.

    For a v3.0 dataset, the statistics step adds what GR00T needs to LeRobot's
    ``meta/stats.json`` (see `add_statistics`) instead of replacing the file.

    Call it before upstream builds datasets. Training and OpenVINO export call it;
    a second call does nothing. DataLoader workers inherit the change because
    GR00T forks them by default (``multiprocessing_context="fork"``).
    """
    # Only the GR00T environments have GR00T.
    from gr00t.data import stats
    from gr00t.data.dataset import factory
    from gr00t.data.dataset import lerobot_episode_loader as upstream
    from gr00t.utils.video_utils import get_frames_by_indices

    loader = upstream.LeRobotEpisodeLoader
    if getattr(loader, _INSTALLED, False):
        return
    # The upstream methods being extended.
    native_metadata = loader._load_metadata  # ruff: ignore[private-member-access]
    native_rows = loader._load_parquet_data  # ruff: ignore[private-member-access]
    native_video = loader._load_video_data  # ruff: ignore[private-member-access]
    native_stats = stats.generate_stats

    def load_metadata(self: Any) -> None:  # ruff: ignore[any-type]
        if is_v3(self.dataset_path):
            _load_v3_metadata(self)
        else:
            native_metadata(self)

    def load_rows(self: Any, episode_index: int) -> pd.DataFrame:  # ruff: ignore[any-type]
        episodes = getattr(self, _EPISODES, None)
        if episodes is None:
            return native_rows(self, episode_index)
        rows = read_episode_rows(self.dataset_path, self.data_path_pattern, episodes[episode_index])
        return _modality_columns(self, rows, upstream.LANG_KEYS)

    def load_video(self: Any, episode_index: int, indices: np.ndarray) -> dict[str, np.ndarray]:  # ruff: ignore[any-type]
        episodes = getattr(self, _EPISODES, None)
        if episodes is None:
            return native_video(self, episode_index, indices)
        if not self.video_path_pattern or "video" not in self.modality_configs:
            return {}
        frames: dict[str, np.ndarray] = {}
        for image_key in self.modality_configs["video"].modality_keys:
            meta_key = self._video_key_mapping.get(image_key, image_key)
            video_key = self.modality_meta["video"][meta_key].get("original_key", f"observation.images.{meta_key}")
            if video_key not in self.feature_config:
                msg = f"Original key {video_key} not found in feature config"
                raise KeyError(msg)
            path, positions = frame_indices(
                self.dataset_path,
                self.video_path_pattern,
                episodes[episode_index],
                video_key,
                indices,
                self.fps,
            )
            frames[image_key] = get_frames_by_indices(
                str(path),
                positions,
                video_backend=self.video_backend,
                video_backend_kwargs=self.video_backend_kwargs or {},
            )
        return frames

    def generate_stats(dataset_path: str | Path) -> None:
        if not is_v3(dataset_path):
            native_stats(dataset_path)
            return
        # LeRobot records every statistic GR00T needs since it added quantiles; older datasets lack q01 and q99.
        if missing := missing_statistics(dataset_path):
            files = sorted(Path(dataset_path).glob(stats.LE_ROBOT_DATA_FILENAME))
            added = add_statistics(dataset_path, stats.calculate_dataset_statistics(files, missing))
            print(f"Added GR00T's {', '.join(added)} to {Path(dataset_path) / 'meta' / 'stats.json'}.")

    loader._load_metadata = load_metadata  # ruff: ignore[private-member-access]
    loader._load_parquet_data = load_rows  # ruff: ignore[private-member-access]
    loader._load_video_data = load_video  # ruff: ignore[private-member-access]
    stats.generate_stats = generate_stats
    factory.generate_stats = generate_stats  # The factory imported the function by name.
    setattr(loader, _INSTALLED, True)


def _load_v3_metadata(loader: Any) -> None:  # ruff: ignore[any-type]
    """Set the attributes upstream's ``_load_metadata`` sets, from the v3.0 tables.

    Raises:
        FileNotFoundError: If ``meta/stats.json`` is missing, as upstream requires it.
    """
    root = loader.dataset_path
    meta = root / "meta"
    episodes = read_episodes(root)
    setattr(loader, _EPISODES, {episode["episode_index"]: episode for episode in episodes})
    loader.info_meta = read_info(root)
    # The fields GR00T reads from a v2.1 episodes.jsonl line.
    loader.episodes_metadata = [
        {"episode_index": episode["episode_index"], "tasks": list(episode["tasks"]), "length": episode["length"]}
        for episode in episodes
    ]
    loader.tasks_map = read_tasks(root)
    loader.modality_meta = json.loads((meta / "modality.json").read_text(encoding="utf-8"))
    stats_path = meta / "stats.json"
    if not stats_path.is_file():
        msg = f"{stats_path} does not exist for {root}, please use gr00t/data/stats.py to generate it"
        raise FileNotFoundError(msg)
    loader.stats = json.loads(stats_path.read_text(encoding="utf-8"))
    relative_stats = meta / "relative_stats.json"
    if relative_stats.is_file():
        loader.stats["relative_action"] = json.loads(relative_stats.read_text(encoding="utf-8"))
    loader.feature_config = loader.info_meta.get("features", {})
    loader.data_path_pattern = loader.info_meta["data_path"]
    loader.video_path_pattern = loader.info_meta.get("video_path")
    loader.mask_path_pattern = None  # GR00T's masks are a v2.1 extension.
    loader.chunk_size = loader.info_meta["chunks_size"]
    loader.fps = loader.info_meta.get("fps", 30)


def _modality_columns(loader: Any, rows: pd.DataFrame, lang_keys: list[str]) -> pd.DataFrame:  # ruff: ignore[any-type]
    """Select the language, state, and action columns as upstream's ``_load_parquet_data`` does.

    Returns:
        The episode's modality columns.

    Raises:
        KeyError: If an annotation key is not in ``meta/modality.json``.
    """
    loaded = pd.DataFrame()
    if "language" in loader.modality_configs:
        for key in loader.modality_configs["language"].modality_keys:
            if key in lang_keys:  # Upstream fills these from the episode metadata.
                continue
            subkey = key.removeprefix("annotation.")
            if not key.startswith("annotation.") or subkey not in loader.modality_meta["annotation"]:
                msg = f"Key {subkey} not found in language modality"
                raise KeyError(msg)
            column = loader.modality_meta["annotation"][subkey].get("original_key", key)
            loaded[f"language.{key}"] = rows[column].apply(lambda index: loader.tasks_map[index])
    for modality in ("state", "action"):
        if modality not in loader.modality_configs:
            continue
        groups = loader._extract_joint_groups(rows, loader.modality_configs[modality].modality_keys, modality)  # ruff: ignore[private-member-access]
        for group in groups.columns:
            loaded[f"{modality}.{group}"] = groups[group]
    return loaded
