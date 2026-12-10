# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for reading LeRobot v3.0 datasets in the GR00T workers.

The datasets are recorded with LeRobot's own writer, as Studio records them. Each
frame's colors encode where it belongs (red = 8 x frame, green = 60 x episode),
and its state is 100 x episode + frame, so a frame read from the wrong place shows.
"""

from __future__ import annotations

import concurrent.futures
import importlib
import json
import os
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import]  # Fixed interpreter and probe script.
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from types import ModuleType

_WORKER_DIR = Path(__file__).resolve().parents[1] / "src" / "physicalai_gr00t_policy_plugin" / "worker"
_TASKS = ("pick the cube", "place the cube in the bowl")
_LENGTHS = (4, 7, 5)
_CAMERAS = ("observation.images.front", "observation.images.wrist")
_MODALITY = {
    "state": {"arm": {"start": 0, "end": 5}, "gripper": {"start": 5, "end": 6}},
    "action": {"arm": {"start": 0, "end": 5}, "gripper": {"start": 5, "end": 6}},
    "video": {"front": {"original_key": _CAMERAS[0]}, "wrist": {"original_key": _CAMERAS[1]}},
    "annotation": {"human.task_description": {"original_key": "task_index"}},
}


@pytest.fixture
def lerobot_v3(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Import the worker module the way the worker interpreter does.

    Returns:
        The ``gr00t_lerobot_v3`` worker module.
    """
    monkeypatch.syspath_prepend(str(_WORKER_DIR))
    return importlib.import_module("gr00t_lerobot_v3")


@pytest.fixture(scope="module", params=["shared-files", "file-per-episode"])
def recorded(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Record a three-episode dataset whose episodes share files, or get one file each.

    Returns:
        The dataset root, with GR00T's ``meta/modality.json``.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # ruff: ignore[import-outside-top-level]

    root = tmp_path_factory.mktemp(request.param) / "dataset"
    camera = {"dtype": "video", "shape": (64, 64, 3), "names": ["height", "width", "channels"]}
    vector = {"dtype": "float32", "shape": (6,), "names": [f"joint_{index}" for index in range(6)]}
    features = {"observation.state": vector, "action": vector, **dict.fromkeys(_CAMERAS, camera)}
    dataset = LeRobotDataset.create("local/gr00t-v3", fps=30, root=root, features=features)
    if request.param == "file-per-episode":
        # File size limits below one episode's size make LeRobot's writer start new files every episode.
        dataset.meta.update_chunk_settings(data_files_size_in_mb=1e-6, video_files_size_in_mb=1e-6)
    for episode, length in enumerate(_LENGTHS):
        for frame in range(length):
            pixels = np.zeros((64, 64, 3), dtype=np.uint8)
            pixels[..., 0], pixels[..., 1] = 8 * frame, 60 * episode
            value = np.full(6, 100 * episode + frame, dtype=np.float32)
            images = dict.fromkeys(_CAMERAS, pixels)
            dataset.add_frame({
                "observation.state": value,
                "action": value + 0.5,
                **images,
                "task": _TASKS[episode % 2],
            })
        dataset.save_episode()
    dataset.finalize()
    (root / "meta" / "modality.json").write_text(json.dumps(_MODALITY), encoding="utf-8")
    return root


def test_v3_datasets_are_detected_and_v21_ones_are_not(lerobot_v3: ModuleType, recorded: Path, tmp_path: Path) -> None:
    assert lerobot_v3.is_v3(recorded)
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text('{"codebase_version": "v2.1"}', encoding="utf-8")
    assert not lerobot_v3.is_v3(tmp_path)


def test_episode_and_task_tables_are_read_from_parquet(lerobot_v3: ModuleType, recorded: Path) -> None:
    episodes = lerobot_v3.read_episodes(recorded)

    assert [episode["episode_index"] for episode in episodes] == [0, 1, 2]
    assert [episode["length"] for episode in episodes] == list(_LENGTHS)
    assert [episode["tasks"] for episode in episodes] == [[_TASKS[0]], [_TASKS[1]], [_TASKS[0]]]
    assert not any(key.startswith("stats/") for key in episodes[0])
    assert lerobot_v3.read_tasks(recorded) == dict(enumerate(_TASKS))


def test_the_layouts_under_test_differ(lerobot_v3: ModuleType, recorded: Path) -> None:
    episodes = lerobot_v3.read_episodes(recorded)
    files = {episode[f"videos/{_CAMERAS[0]}/file_index"] for episode in episodes}
    starts = [episode[f"videos/{_CAMERAS[0]}/from_timestamp"] for episode in episodes]
    if recorded.parent.name.startswith("shared-files"):
        assert len(files) == 1
        assert starts[1:] != [0.0, 0.0]
    else:
        assert len(files) == len(episodes)
        assert {episode["data/file_index"] for episode in episodes} == files
        assert starts == [0.0, 0.0, 0.0]


def test_each_episode_reads_only_its_rows_in_frame_order(lerobot_v3: ModuleType, recorded: Path) -> None:
    data_path = lerobot_v3.read_info(recorded)["data_path"]
    for episode in lerobot_v3.read_episodes(recorded):
        rows = lerobot_v3.read_episode_rows(recorded, data_path, episode)
        frames = np.arange(episode["length"])
        np.testing.assert_array_equal(rows["frame_index"], frames)
        np.testing.assert_array_equal(
            np.stack(rows["observation.state"])[:, 0],
            100 * episode["episode_index"] + frames,
        )


def _decode(path: Path) -> np.ndarray:
    import av  # ruff: ignore[import-outside-top-level]

    with av.open(str(path)) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    return np.stack(frames)


def _origin(pixels: np.ndarray) -> list[tuple[int, int]]:
    """Read (episode, frame) back from the colors of HWC frames.

    Returns:
        One pair per frame.
    """
    red, green = np.rint(pixels[..., 0].mean((1, 2)) / 8), np.rint(pixels[..., 1].mean((1, 2)) / 60)
    return [(int(episode), int(frame)) for episode, frame in zip(green, red, strict=True)]


def test_frame_indices_select_the_episode_frames_in_its_video_file(lerobot_v3: ModuleType, recorded: Path) -> None:
    from lerobot.datasets.video_utils import decode_video_frames  # ruff: ignore[import-outside-top-level]

    info = lerobot_v3.read_info(recorded)
    for episode in lerobot_v3.read_episodes(recorded):
        rows = lerobot_v3.read_episode_rows(recorded, info["data_path"], episode)
        frames = np.arange(episode["length"])
        expected = [(episode["episode_index"], int(frame)) for frame in frames]
        for camera in _CAMERAS:
            path, positions = lerobot_v3.frame_indices(
                recorded,
                info["video_path"],
                episode,
                camera,
                frames,
                info["fps"],
            )
            assert _origin(_decode(path)[positions]) == expected
            # LeRobot's own reader looks up the same frames by time.
            times = (episode[f"videos/{camera}/from_timestamp"] + rows["timestamp"]).tolist()
            by_time = decode_video_frames(path, times, 1e-4, backend="pyav", return_uint8=True).numpy()
            assert _origin(by_time.transpose(0, 2, 3, 1)) == expected


def test_episodes_starting_between_frames_are_refused(lerobot_v3: ModuleType, recorded: Path) -> None:
    info = lerobot_v3.read_info(recorded)
    episode = dict(lerobot_v3.read_episodes(recorded)[1])
    episode[f"videos/{_CAMERAS[0]}/from_timestamp"] += 0.5 / info["fps"]

    with pytest.raises(ValueError, match="between two frames"):
        lerobot_v3.frame_indices(recorded, info["video_path"], episode, _CAMERAS[0], np.arange(3), info["fps"])


def test_statistics_lacking_what_gr00t_normalizes_with_are_reported(
    lerobot_v3: ModuleType,
    recorded: Path,
    tmp_path: Path,
) -> None:
    assert lerobot_v3.missing_statistics(recorded) == []  # LeRobot records the quantiles GR00T needs.

    meta = shutil.copytree(recorded / "meta", tmp_path / "meta")
    stats = json.loads((meta / "stats.json").read_text(encoding="utf-8"))
    del stats["action"]["q01"]
    (meta / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    assert lerobot_v3.missing_statistics(tmp_path) == ["action"]
    (meta / "stats.json").unlink()
    assert lerobot_v3.missing_statistics(tmp_path) == ["observation.state", "action", "timestamp"]


def test_gr00t_statistics_are_added_without_changing_lerobot_entries(
    lerobot_v3: ModuleType,
    recorded: Path,
    tmp_path: Path,
) -> None:
    meta = shutil.copytree(recorded / "meta", tmp_path / "meta")
    lerobot = json.loads((meta / "stats.json").read_text(encoding="utf-8"))
    older = json.loads(json.dumps(lerobot))
    del older["action"]["q01"], older["action"]["q99"]  # As recorded before LeRobot added quantiles.
    (meta / "stats.json").write_text(json.dumps(older), encoding="utf-8")

    computed = {"action": {"mean": [9.0] * 6, "q01": [1.0] * 6, "q99": [2.0] * 6}}
    assert lerobot_v3.add_statistics(tmp_path, computed) == ["action.q01", "action.q99"]

    merged = json.loads((meta / "stats.json").read_text(encoding="utf-8"))
    assert merged["action"] == {**older["action"], "q01": [1.0] * 6, "q99": [2.0] * 6}
    assert {key: value for key, value in merged.items() if key != "action"} == {
        key: value for key, value in lerobot.items() if key != "action"
    }
    assert not list(meta.glob("*.partial"))
    assert not list(meta.glob(".*.partial"))


def test_add_statistics_serializes_concurrent_writers_with_unique_temp_files(
    lerobot_v3: ModuleType,
    tmp_path: Path,
) -> None:
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "stats.json").write_text(json.dumps({"existing": {"mean": [0.0]}}), encoding="utf-8")

    def worker(index: int) -> list[str]:
        return lerobot_v3.add_statistics(tmp_path, {f"feature_{index}": {"q01": [float(index)]}})

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(16)))

    assert all(len(added) == 1 for added in results)
    merged = json.loads((meta / "stats.json").read_text(encoding="utf-8"))
    assert merged["existing"] == {"mean": [0.0]}
    for index in range(16):
        assert merged[f"feature_{index}"] == {"q01": [float(index)]}
    assert not list(meta.glob("*.partial"))
    assert not list(meta.glob(".*.partial"))


_PROBE = """
import json, sys
from pathlib import Path
import numpy as np

worker_dir, dataset = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, worker_dir)
import gr00t_lerobot_v3
gr00t_lerobot_v3.install()
gr00t_lerobot_v3.install()
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS, register_modality_config
from gr00t.data.dataset import factory
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.stats import generate_rel_stats
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

action = [ActionConfig(rep=rep, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)
          for rep in (ActionRepresentation.RELATIVE, ActionRepresentation.ABSOLUTE)]
register_modality_config({
    "video": ModalityConfig(delta_indices=[0], modality_keys=["front", "wrist"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=["arm", "gripper"]),
    "action": ModalityConfig(delta_indices=list(range(4)), modality_keys=["arm", "gripper"], action_configs=action),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
stats_file = dataset / "meta" / "stats.json"
lerobot_stats = stats_file.read_bytes()
factory.generate_stats(dataset)
generate_rel_stats(dataset, EmbodimentTag.NEW_EMBODIMENT)
stats_unchanged = stats_file.read_bytes() == lerobot_stats
loader = LeRobotEpisodeLoader(dataset, MODALITY_CONFIGS["new_embodiment"], video_backend="ffmpeg")
episodes = []
for index in range(len(loader)):
    frame = loader[index]
    episodes.append({
        "length": len(frame),
        "state": np.stack(frame["state.arm"].to_numpy())[:, 0].tolist(),
        "task": sorted(set(frame["language.annotation.human.task_description"])),
        **{
            camera: np.rint(np.stack(frame[f"video.{camera}"].to_numpy())[..., :2].mean((1, 2)) / [8, 60]).tolist()
            for camera in ("front", "wrist")
        },
    })
older = json.loads(lerobot_stats)
del older["action"]["q99"]  # As recorded before LeRobot added quantiles.
stats_file.write_text(json.dumps(older))
factory.generate_stats(dataset)
merged = json.loads(stats_file.read_text())
q99 = merged["action"].pop("q99", None)
print("PROBE " + json.dumps({
    "episodes": episodes,
    "stats_unchanged": stats_unchanged,
    "relative_stats_loaded": "relative_action" in loader.stats,
    "q99_added": q99,
    "other_entries_kept": merged == older,
}))
"""


@pytest.mark.skipif(
    not os.environ.get("PHYSICALAI_RUN_GR00T_ENV_TESTS"),
    reason="Set PHYSICALAI_RUN_GR00T_ENV_TESTS=1: prepares the GR00T OpenVINO environment (about 2 GB, CPU).",
)
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="GR00T's ffmpeg video backend needs the ffmpeg command.")
def test_upstream_gr00t_loader_reads_v3_datasets_in_place(recorded: Path, tmp_path: Path) -> None:
    from physicalai_gr00t_policy_plugin import envs  # ruff: ignore[import-outside-top-level]

    dataset = shutil.copytree(recorded, tmp_path / "dataset")
    prepared = envs.OPENVINO.prepare()
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]  # Prepared interpreter, fixed probe.
        [str(prepared.python), "-I", "-c", _PROBE, str(_WORKER_DIR), str(dataset)],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
        env={"PATH": os.environ["PATH"], "HOME": os.environ.get("HOME", str(tmp_path))},
    )
    lines = [line for line in result.stdout.splitlines() if line.startswith("PROBE ")]
    assert lines, result.stderr[-4000:]
    report = json.loads(lines[-1].removeprefix("PROBE "))

    for episode, (length, read) in enumerate(zip(_LENGTHS, report["episodes"], strict=True)):
        frames = list(range(length))
        assert read["length"] == length
        assert read["state"] == [100 * episode + frame for frame in frames]
        assert read["task"] == [_TASKS[episode % 2]]
        for camera in ("front", "wrist"):
            assert read[camera] == [[frame, episode] for frame in frames]
    # GR00T keeps complete LeRobot statistics, adding only relative_stats.json, and fills in a missing quantile.
    assert report["stats_unchanged"]
    assert report["relative_stats_loaded"]
    assert (dataset / "meta" / "relative_stats.json").is_file()
    actions = [100 * episode + frame + 0.5 for episode, length in enumerate(_LENGTHS) for frame in range(length)]
    assert report["q99_added"] == pytest.approx([float(np.quantile(np.asarray(actions, dtype=np.float32), 0.99))] * 6)
    assert report["other_entries_kept"]
