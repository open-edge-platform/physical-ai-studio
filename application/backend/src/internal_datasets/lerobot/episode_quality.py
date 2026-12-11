"""Advisory episode quality signals from LeRobot v3 metadata and numeric parquet columns only."""

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from schemas.dataset_review import KeptFrameRange, ReviewReason


@dataclass
class EpisodeQuality:
    index: int
    tasks: tuple[str, ...]
    length: int
    signal_digest: str = ""
    reasons: list[ReviewReason] = field(default_factory=list)
    suggested: KeptFrameRange | None = None
    peaks: np.ndarray | None = None
    peak_frames: np.ndarray | None = None
    noise: np.ndarray | None = None

    def flag(self, message: str, frame: int) -> None:
        self.reasons.append(ReviewReason(message=message, frame=frame))


def _movement(episode: EpisodeQuality, values: np.ndarray, fps: int) -> None:
    episode.signal_digest = hashlib.sha256(values).hexdigest()
    if len(values) < 3 or not np.isfinite(values).all():
        return
    steps = np.diff(values, axis=0)
    # First differences include steady motion; second differences estimate each channel's jitter instead.
    noise = np.median(np.abs(np.diff(steps, axis=0)), axis=0)
    episode.noise = noise
    episode.peaks = np.max(np.abs(steps), axis=0)
    episode.peak_frames = np.argmax(np.abs(steps), axis=0) + 1

    # Median of three rejects one-frame spikes. Displacement over a short window captures slow motion
    # and gripper steps which settle at a new position, without mistaking encoder jitter for motion.
    smooth = np.median(np.lib.stride_tricks.sliding_window_view(values, 3, axis=0), axis=-1)
    window = min(max(2, round(fps * 0.15)), len(smooth) - 1)
    if window < 1:
        return
    active = np.any(np.abs(smooth[window:] - smooth[:-window]) > np.maximum(5 * noise, 1e-5), axis=1)
    boundaries = np.flatnonzero(np.diff(active, prepend=False, append=False)).reshape(-1, 2)
    # A lasting step stays above threshold for a window; reject isolated above-noise samples.
    starts, stops = boundaries[np.diff(boundaries, axis=1).ravel() >= min(window, max(2, round(0.1 * fps)))].T
    if not starts.size:
        if episode.length >= fps:
            episode.flag("No sustained motion detected", 0)
        return
    first, last = int(starts[0]) + 1, int(stops[-1]) + window
    margin = max(1, round(0.3 * fps))
    start, end = 0, episode.length
    if first >= fps:
        episode.flag(f"Leading idle: {first / fps:.1f} s", 0)
        start = first - margin
    if episode.length - last - 1 >= fps:
        episode.flag(f"Trailing idle: {(episode.length - last - 1) / fps:.1f} s", last + 1)
        end = last + margin + 1
    if start or end != episode.length:
        episode.suggested = KeptFrameRange(start=start, end=end)
    gaps = starts[1:] - stops[:-1] - window
    if gaps.size and gaps.max() >= fps:
        i = int(gaps.argmax())
        episode.flag(f"Idle during episode: {gaps[i] / fps:.1f} s", int(stops[i]) + window + 1)


def _peer_flags(peers: list[EpisodeQuality], fps: int, joint_labels: list[str]) -> None:
    if len(peers) < 4:
        return
    lengths = np.array([ep.length for ep in peers])
    median = np.median(lengths)
    tolerance = max(4.5 * np.median(np.abs(lengths - median)), 0.4 * median, fps / 2)
    for ep in peers:
        if abs(ep.length - median) > tolerance:
            kind = "long" if ep.length > median else "short"
            ep.flag(f"Unusually {kind}: {ep.length / fps:.1f} s (same-task median {median / fps:.1f} s)", 0)

    peaks = [ep.peaks for ep in peers if ep.peaks is not None]
    if len(peaks) < 4:
        return
    center = np.median(peaks, axis=0)
    mad = np.median(np.abs(peaks - center), axis=0)
    for ep in peers:
        if ep.peaks is None or ep.peak_frames is None or ep.noise is None:
            continue
        ceiling = np.maximum(center + np.maximum(4.5 * mad, center), np.maximum(6 * ep.noise, 1e-5))
        ratio = ep.peaks / ceiling
        joint = int(ratio.argmax())
        if ratio[joint] > 1:
            ep.flag(
                f"{joint_labels[joint]} jump: {ep.peaks[joint]:.3g} (task median {center[joint]:.3g})",
                int(ep.peak_frames[joint]),
            )


def analyze_episodes(root: Path) -> dict[int, EpisodeQuality]:
    """Compare only episodes in this recording setup (dataset schema and fps) with the same tasks."""
    info = json.loads((root / "meta/info.json").read_text())
    fps = info["fps"]
    episodes = {}
    groups: dict[tuple[str, ...], list[EpisodeQuality]] = defaultdict(list)
    for path in sorted((root / "meta/episodes").glob("*/*.parquet")):
        for row in pq.read_table(path, columns=["episode_index", "tasks", "length"]).to_pylist():
            ep = EpisodeQuality(row["episode_index"], tuple(sorted(row["tasks"])), row["length"])
            episodes[ep.index] = ep
            groups[ep.tasks].append(ep)

    channels = [
        key
        for key, feature in info["features"].items()
        if (key in {"action", "observation.state"} or "gripper" in key.lower())
        and len(feature["shape"]) <= 1
        and feature["dtype"].startswith(("float", "int", "uint", "bool"))
    ]
    joint_labels = []
    for key in channels:
        feature = info["features"][key]
        names = feature.get("names")
        for i in range(next(iter(feature["shape"]), 1)):
            if isinstance(names, list) and i < len(names) and names[i]:
                joint_labels.append(f"{names[i]} ({key.removeprefix('observation.')})")
            else:
                joint_labels.append(f"{key}[{i}]")
    if channels:
        for path in sorted((root / "data").glob("*/*.parquet")):
            # LeRobot packs whole consecutive episodes in each data shard. Don't deserialize image columns.
            table = pq.read_table(path, columns=["episode_index", "frame_index", *channels])
            ids = table["episode_index"].to_numpy()
            for run in np.split(np.arange(len(ids)), np.flatnonzero(np.diff(ids)) + 1):
                if run.size == 0:
                    continue
                ep = episodes[int(ids[run[0]])]
                rows = table.slice(int(run[0]), len(run))
                if len(run) != ep.length or not np.array_equal(rows["frame_index"].to_numpy(), np.arange(ep.length)):
                    raise ValueError(f"Frames disagree with metadata for episode {ep.index}")
                values = np.column_stack([np.stack(rows[key].to_numpy()) for key in channels]).astype(float, copy=False)
                _movement(ep, values, fps)
    for peers in groups.values():
        _peer_flags(peers, fps, joint_labels)
    return episodes
