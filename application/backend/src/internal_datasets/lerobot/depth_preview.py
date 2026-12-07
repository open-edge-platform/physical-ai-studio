"""Browser-playable previews of recorded depth videos.

Depth is recorded as lossless 12-bit grayscale HEVC (LeRobot's depth format),
which no browser decodes. A preview transcodes one episode of one depth stream
into a short colorized video (near is red, far is blue, no reading is black)
that the episode viewer plays like any camera. Previews are cached next to the
cache directory, keyed by the source file's size and modification time, so a
recording that appends to the file invalidates them.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

_DEPTH_CODE_MAX = 4095
"""Largest 12-bit depth code; codes grow with distance (LeRobot's log quantization)."""

# Browser-playable encoders, best first. An LGPL FFmpeg build has libvpx and libopenh264.
_PREVIEW_ENCODERS: tuple[tuple[str, str, str], ...] = (
    ("libvpx", ".webm", "yuv420p"),
    ("libopenh264", ".mp4", "yuv420p"),
    ("libx264", ".mp4", "yuv420p"),
)


@dataclass(frozen=True, slots=True)
class DepthPreviewRequest:
    video_path: Path
    """The depth video file, which may hold many episodes."""
    start: float
    """The episode's first timestamp in that file, in seconds."""
    end: float
    """The episode's end timestamp in that file, in seconds."""
    fps: int


@cache
def _preview_encoder() -> tuple[str, str, str] | None:
    import av

    for codec, suffix, pix_fmt in _PREVIEW_ENCODERS:
        try:
            av.codec.Codec(codec, "w")
        except Exception as exc:
            logger.debug("Depth preview encoder {} is unavailable: {}", codec, exc)
            continue
        return codec, suffix, pix_fmt
    return None


def colorize_depth_codes(codes: np.ndarray, near: float, far: float) -> np.ndarray:
    """Colorize 12-bit depth codes between ``near`` and ``far`` (codes) as RGB; code 0 (no reading) is black.

    Returns:
        HxWx3 uint8 RGB image.
    """
    valid = codes > 0
    scaled = (codes.astype(np.float32) - near) / max(far - near, 1.0)
    turbo = (255 * (1.0 - np.clip(scaled, 0.0, 1.0))).astype(np.uint8)
    bgr = cv2.applyColorMap(turbo, cv2.COLORMAP_TURBO)
    bgr[~valid] = 0
    return np.ascontiguousarray(bgr[:, :, ::-1])


def _decode_episode_codes(request: DepthPreviewRequest) -> list[np.ndarray]:
    """The episode's 12-bit depth codes, one HxW ``uint16`` array per frame."""
    import av

    frames: list[np.ndarray] = []
    # Half a frame of tolerance on each side, like LeRobot's own timestamp matching.
    tolerance = 0.5 / request.fps
    with av.open(str(request.video_path), "r") as container:
        stream = container.streams.video[0]
        if stream.time_base and request.start > 0:
            container.seek(int(request.start / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.time is None or frame.time < request.start - tolerance:
                continue
            if frame.time >= request.end - tolerance:
                break
            frames.append(frame.to_ndarray(format="gray12le"))
    return frames


def first_depth_codes(video_path: Path, start: float, tolerance_s: float) -> np.ndarray:
    """The 12-bit depth codes of the first frame at or after ``start`` (seconds) in a depth video.

    Raises:
        ValueError: The video has no frame at or after ``start``.
    """
    import av

    with av.open(str(video_path), "r") as container:
        stream = container.streams.video[0]
        if stream.time_base and start > 0:
            container.seek(int(start / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.time is not None and frame.time >= start - tolerance_s:
                return frame.to_ndarray(format="gray12le")
    raise ValueError(f"No depth frame at or after {start:.3f}s in {video_path}")


def render_depth_preview(request: DepthPreviewRequest, output: Path) -> None:
    """Transcode one episode of a depth video into a colorized, browser-playable video at ``output``.

    Raises:
        RuntimeError: No browser-playable encoder is available, or the episode has no frames.
    """
    import av

    encoder = _preview_encoder()
    if encoder is None:
        raise RuntimeError("No browser-playable video encoder (libvpx, libopenh264 or libx264) is available")
    codec, _suffix, pix_fmt = encoder
    codes = _decode_episode_codes(request)
    if not codes:
        raise RuntimeError(f"No depth frames between {request.start:.3f}s and {request.end:.3f}s")
    # One color scale for the whole episode, so colors mean the same distance in every frame.
    sample = np.concatenate([frame[frame > 0][::97] for frame in codes])
    near, far = np.percentile(sample, (2, 98)) if sample.size else (0.0, float(_DEPTH_CODE_MAX))
    height, width = codes[0].shape
    with av.open(str(output), "w") as container:
        options = {"deadline": "realtime", "cpu-used": "8"} if codec == "libvpx" else {}
        stream = container.add_stream(codec, request.fps, options=options)
        if not isinstance(stream, av.VideoStream):
            raise RuntimeError(f"Codec {codec!r} did not create a video stream")
        stream.width, stream.height = width - width % 2, height - height % 2
        stream.pix_fmt = pix_fmt
        stream.bit_rate = 4_000_000
        stream.time_base = Fraction(1, request.fps)
        for index, frame_codes in enumerate(codes):
            rgb = colorize_depth_codes(
                np.asarray(frame_codes)[: stream.height, : stream.width], float(near), float(far)
            )
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts = index
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


class DepthPreviewService:
    """Render and cache colorized previews of recorded depth videos.

    The cache keeps the :attr:`max_cached` most recently rendered or viewed previews.
    """

    max_cached: int = 64
    """How many previews the cache keeps; the least recently used ones are deleted beyond that."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir / "depth-previews"

    def preview_path(self, request: DepthPreviewRequest) -> Path:
        """The cached preview for ``request``, rendering it first if needed.

        Raises:
            RuntimeError: The preview could not be rendered.
        """
        encoder = _preview_encoder()
        if encoder is None:
            raise RuntimeError("No browser-playable video encoder (libvpx, libopenh264 or libx264) is available")
        stat = request.video_path.stat()
        key = f"{request.video_path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{request.start:.6f}|{request.end:.6f}"
        digest = hashlib.sha256(key.encode()).hexdigest()[:32]
        output = self.cache_dir / f"{digest}{encoder[1]}"
        if output.is_file():
            # Touched, so pruning keeps the previews people still look at.
            output.touch()
            return output
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # Render beside the target and rename, so a concurrent request never serves half a file.
        # Dot-prefixed, so pruning never takes a render in progress for a preview; the suffix tells PyAV the format.
        handle, partial = tempfile.mkstemp(prefix=".tmp-", suffix=encoder[1], dir=self.cache_dir)
        os.close(handle)
        try:
            render_depth_preview(request, Path(partial))
            Path(partial).replace(output)
        except Exception:
            Path(partial).unlink(missing_ok=True)
            raise
        logger.debug("Rendered depth preview {} for {}", output.name, request.video_path)
        self._prune(keep=output)
        return output

    def _prune(self, keep: Path) -> None:
        """Delete the least recently used previews beyond :attr:`max_cached`, never ``keep`` or a render in progress.

        Another request may prune or render at the same time, so a preview can vanish while this looks at it.
        """
        used: list[tuple[int, Path]] = []
        for path in self.cache_dir.glob(f"*{keep.suffix}"):
            if path == keep or path.name.startswith("."):
                continue
            try:
                used.append((path.stat().st_mtime_ns, path))
            except FileNotFoundError:
                continue
        excess = len(used) + 1 - self.max_cached
        if excess <= 0:
            return
        used.sort()
        for _mtime, path in used[:excess]:
            path.unlink(missing_ok=True)
