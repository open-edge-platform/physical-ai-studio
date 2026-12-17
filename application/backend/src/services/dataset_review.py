"""Persist human review decisions outside the source dataset; never write a suggestion as an approval."""

import os
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel

from internal_datasets.dataset_client import EpisodeNotFoundError
from internal_datasets.lerobot.episode_quality import EpisodeQuality, analyze_episodes
from schemas.dataset import Dataset
from schemas.dataset_review import EpisodeReview, KeptFrameRange
from settings import get_settings

type Revision = tuple[int, int, int]


class _Decision(BaseModel):
    length: int
    signal_digest: str
    kept_range: KeptFrameRange | None


class _Decisions(BaseModel):
    revision: Revision | None
    episodes: dict[int, _Decision]


def _revision(root: Path) -> Revision | None:
    # Recording copies back, deletes rebuild/reindex, and task edits atomically replace meta/info.json last.
    try:
        stat = (root / "meta/info.json").stat()
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=8)
def _analysis(root: Path, revision: Revision | None) -> dict[int, EpisodeQuality]:
    return analyze_episodes(root) if revision else {}


def _path(dataset: Dataset) -> Path:
    return get_settings().data_dir / "dataset_reviews" / f"{dataset.id}.json"


def discard_reviews(dataset: Dataset) -> None:
    """Remove a deleted dataset's decisions even when its files are retained."""
    _path(dataset).unlink(missing_ok=True)


def _load(dataset: Dataset, revision: Revision | None) -> _Decisions:
    path = _path(dataset)
    if path.is_file() and revision:
        saved = _Decisions.model_validate_json(path.read_bytes())
        if saved.revision != revision:
            # Append and task edits change the peer baseline, not the reviewed frames.
            episodes = _analysis(Path(dataset.path), revision)
            saved.episodes = {
                i: d
                for i, d in saved.episodes.items()
                if (ep := episodes.get(i)) is not None and (d.length, d.signal_digest) == (ep.length, ep.signal_digest)
            }
            saved.revision = revision
        return saved
    return _Decisions(revision=revision, episodes={})


def get_kept_frame_ranges(dataset: Dataset) -> dict[int, tuple[int, int]]:
    """Return approved half-open trims only. Keep absent episodes in full, regardless of suggestions."""
    decisions = _load(dataset, _revision(Path(dataset.path)))
    return {i: (r.start, r.end) for i, d in decisions.episodes.items() if (r := d.kept_range) is not None}


def _review(ep: EpisodeQuality, decisions: _Decisions) -> EpisodeReview:
    return EpisodeReview(
        episode_index=ep.index,
        reasons=ep.reasons,
        suggested_range=ep.suggested,
        reviewed=ep.index in decisions.episodes,
        kept_range=d.kept_range if (d := decisions.episodes.get(ep.index)) else None,
    )


def get_episode_reviews(dataset: Dataset) -> list[EpisodeReview]:
    """Return suggestions separately from persisted decisions."""
    root = Path(dataset.path)
    revision = _revision(root)
    episodes = _analysis(root, revision)
    decisions = _load(dataset, revision)
    return [_review(episodes[i], decisions) for i in sorted(episodes)]


class InvalidFrameRangeError(ValueError):
    """The review decision is empty or outside its episode."""


def save_episode_review(dataset: Dataset, episode_index: int, kept_range: KeptFrameRange | None) -> EpisodeReview:
    """Mark an episode reviewed; null keeps its entire recording. Caller holds the dataset edit guard."""
    root = Path(dataset.path)
    revision = _revision(root)
    ep = _analysis(root, revision).get(episode_index)
    if ep is None:
        raise EpisodeNotFoundError(f"Episode {episode_index} not found")
    if kept_range is not None:
        if not 0 <= kept_range.start < kept_range.end <= ep.length:
            raise InvalidFrameRangeError(f"Kept range must satisfy 0 <= start < end <= {ep.length}")
        if kept_range.start == 0 and kept_range.end == ep.length:
            kept_range = None
    decisions = _load(dataset, revision)
    decisions.episodes[episode_index] = _Decision(
        length=ep.length, signal_digest=ep.signal_digest, kept_range=kept_range
    )
    path = _path(dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as temp:
            temp.write(decisions.model_dump_json())
            temp.flush()
            os.fsync(temp.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return _review(ep, decisions)
