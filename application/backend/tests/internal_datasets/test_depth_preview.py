"""Colorized previews of recorded depth videos (12-bit grayscale, LeRobot's depth format)."""

import os
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import pytest

from internal_datasets.lerobot.depth_preview import (
    DepthPreviewRequest,
    DepthPreviewService,
    _decode_episode_codes,
    _preview_encoder,
    colorize_depth_codes,
    first_depth_codes,
    render_depth_preview,
)

FPS = 10


def _write_depth_video(path: Path, codes_per_frame: list[int], size: tuple[int, int] = (16, 12)) -> None:
    """A lossless 12-bit grayscale video whose frame ``i`` holds ``codes_per_frame[i]`` everywhere.

    FFV1 instead of LeRobot's HEVC: the preview decodes any codec to ``gray12le``, and FFV1 is in every FFmpeg build.
    """
    width, height = size
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", FPS)
        assert isinstance(stream, av.VideoStream)
        stream.width, stream.height, stream.pix_fmt = width, height, "gray12le"
        stream.time_base = Fraction(1, FPS)
        for index, code in enumerate(codes_per_frame):
            frame = av.VideoFrame.from_ndarray(np.full((height, width), code, dtype=np.uint16), format="gray12le")
            frame.pts = index
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@pytest.fixture
def two_episodes(tmp_path: Path) -> Path:
    """One file holding two 5-frame episodes, as LeRobot appends them: codes 100-104, then 200-204."""
    path = tmp_path / "file-000.mkv"
    _write_depth_video(path, [100, 101, 102, 103, 104, 200, 201, 202, 203, 204])
    return path


class TestColorizeDepthCodes:
    def test_near_is_red_far_is_blue_and_no_reading_is_black(self) -> None:
        codes = np.array([[0, 100, 4000]], dtype=np.uint16)

        rgb = colorize_depth_codes(codes, near=100.0, far=4000.0)

        assert rgb.shape == (1, 3, 3)
        assert rgb.dtype == np.uint8
        assert rgb[0, 0].tolist() == [0, 0, 0]
        near, far = rgb[0, 1], rgb[0, 2]
        assert near[0] > near[2]  # red over blue
        assert far[2] > far[0]  # blue over red

    def test_equal_near_and_far_does_not_divide_by_zero(self) -> None:
        rgb = colorize_depth_codes(np.full((2, 2), 500, dtype=np.uint16), near=500.0, far=500.0)

        assert np.isfinite(rgb).all()
        assert rgb.any()


class TestDecodeEpisodeCodes:
    def test_an_episode_ends_before_the_next_one_starts(self, two_episodes: Path) -> None:
        # LeRobot's to_timestamp is the episode's start plus its duration (frames / fps): the next episode's start.
        first = _decode_episode_codes(DepthPreviewRequest(two_episodes, start=0.0, end=0.5, fps=FPS))
        second = _decode_episode_codes(DepthPreviewRequest(two_episodes, start=0.5, end=1.0, fps=FPS))

        assert [int(frame[0, 0]) for frame in first] == [100, 101, 102, 103, 104]
        assert [int(frame[0, 0]) for frame in second] == [200, 201, 202, 203, 204]
        assert first[0].dtype == np.uint16
        assert first[0].shape == (12, 16)

    def test_first_depth_codes_is_the_frame_at_the_start(self, two_episodes: Path) -> None:
        assert int(first_depth_codes(two_episodes, 0.5, tolerance_s=1e-4)[0, 0]) == 200
        assert int(first_depth_codes(two_episodes, 0.0, tolerance_s=1e-4)[0, 0]) == 100

    def test_first_depth_codes_past_the_end_raises(self, two_episodes: Path) -> None:
        with pytest.raises(ValueError, match="No depth frame"):
            first_depth_codes(two_episodes, 5.0, tolerance_s=1e-4)


@pytest.mark.skipif(_preview_encoder() is None, reason="no browser-playable encoder in this FFmpeg build")
class TestRenderDepthPreview:
    def test_renders_one_colorized_frame_per_episode_frame(self, two_episodes: Path, tmp_path: Path) -> None:
        output = tmp_path / f"preview{_preview_encoder()[1]}"  # type: ignore[index]

        render_depth_preview(DepthPreviewRequest(two_episodes, start=0.5, end=1.0, fps=FPS), output)

        with av.open(str(output), "r") as container:
            frames = list(container.decode(video=0))
        assert len(frames) == 5
        assert (frames[0].width, frames[0].height) == (16, 12)

    def test_an_episode_without_frames_raises(self, two_episodes: Path, tmp_path: Path) -> None:
        with pytest.raises(RuntimeError, match="No depth frames"):
            render_depth_preview(DepthPreviewRequest(two_episodes, start=5.0, end=6.0, fps=FPS), tmp_path / "x.webm")


class TestDepthPreviewService:
    @staticmethod
    def _fake_render(request: DepthPreviewRequest, output: Path) -> None:
        output.write_bytes(f"{request.start}-{request.end}".encode())

    def test_a_preview_is_rendered_once_and_then_served_from_the_cache(
        self, two_episodes: Path, tmp_path: Path
    ) -> None:
        service = DepthPreviewService(tmp_path / "cache")
        request = DepthPreviewRequest(two_episodes, start=0.0, end=0.5, fps=FPS)
        with patch(
            "internal_datasets.lerobot.depth_preview.render_depth_preview", side_effect=self._fake_render
        ) as render:
            first = service.preview_path(request)
            second = service.preview_path(request)

        assert render.call_count == 1
        assert first == second
        assert first.parent == tmp_path / "cache" / "depth-previews"
        assert first.read_bytes() == b"0.0-0.5"
        # No half-written files are left next to the preview.
        assert list(first.parent.iterdir()) == [first]

    def test_a_grown_video_gets_a_new_preview(self, two_episodes: Path, tmp_path: Path) -> None:
        service = DepthPreviewService(tmp_path / "cache")
        request = DepthPreviewRequest(two_episodes, start=0.0, end=0.5, fps=FPS)
        with patch("internal_datasets.lerobot.depth_preview.render_depth_preview", side_effect=self._fake_render):
            before = service.preview_path(request)
            with two_episodes.open("ab") as video:
                video.write(b"\x00")
            after = service.preview_path(request)

        assert after != before

    def test_a_failed_render_leaves_nothing_behind(self, two_episodes: Path, tmp_path: Path) -> None:
        service = DepthPreviewService(tmp_path / "cache")
        request = DepthPreviewRequest(two_episodes, start=0.0, end=0.5, fps=FPS)
        with (
            patch(
                "internal_datasets.lerobot.depth_preview.render_depth_preview", side_effect=RuntimeError("no frames")
            ),
            pytest.raises(RuntimeError, match="no frames"),
        ):
            service.preview_path(request)

        assert list(service.cache_dir.iterdir()) == []

    def test_the_cache_keeps_only_the_most_recently_used_previews(self, two_episodes: Path, tmp_path: Path) -> None:
        service = DepthPreviewService(tmp_path / "cache")
        service.max_cached = 2
        requests = [DepthPreviewRequest(two_episodes, start=float(i), end=float(i) + 0.5, fps=FPS) for i in range(3)]
        with patch("internal_datasets.lerobot.depth_preview.render_depth_preview", side_effect=self._fake_render):
            oldest, middle = (service.preview_path(request) for request in requests[:2])
            # Viewed again, so it is the most recently used of the two.
            os.utime(oldest, ns=(1, 1))
            os.utime(middle, ns=(2, 2))
            service.preview_path(requests[0])
            newest = service.preview_path(requests[2])

        assert sorted(service.cache_dir.iterdir()) == sorted([oldest, newest])

    def test_pruning_leaves_renders_in_progress_alone(self, two_episodes: Path, tmp_path: Path) -> None:
        service = DepthPreviewService(tmp_path / "cache")
        service.max_cached = 1
        request = DepthPreviewRequest(two_episodes, start=0.0, end=0.5, fps=FPS)
        with patch("internal_datasets.lerobot.depth_preview.render_depth_preview", side_effect=self._fake_render):
            kept = service.preview_path(request)
            suffix = kept.suffix
            in_progress = service.cache_dir / f".tmp-concurrent{suffix}"
            in_progress.write_bytes(b"half a preview")
            os.utime(in_progress, ns=(0, 0))  # older than every preview
            newest = service.preview_path(DepthPreviewRequest(two_episodes, start=0.5, end=1.0, fps=FPS))

        assert in_progress.exists()
        assert not kept.exists()
        assert newest.exists()

    def test_renders_go_to_dot_prefixed_temporary_files(self, two_episodes: Path, tmp_path: Path) -> None:
        service = DepthPreviewService(tmp_path / "cache")
        seen: list[Path] = []

        def render(request: DepthPreviewRequest, output: Path) -> None:
            seen.append(output)
            self._fake_render(request, output)

        with patch("internal_datasets.lerobot.depth_preview.render_depth_preview", side_effect=render):
            preview = service.preview_path(DepthPreviewRequest(two_episodes, start=0.0, end=0.5, fps=FPS))

        assert seen[0].name.startswith(".tmp-")
        assert seen[0].suffix == preview.suffix

    def test_a_preview_deleted_by_a_concurrent_prune_is_skipped(self, two_episodes: Path, tmp_path: Path) -> None:
        service = DepthPreviewService(tmp_path / "cache")
        service.max_cached = 1
        with patch("internal_datasets.lerobot.depth_preview.render_depth_preview", side_effect=self._fake_render):
            gone = service.preview_path(DepthPreviewRequest(two_episodes, start=0.0, end=0.5, fps=FPS))
            real_stat = Path.stat

            def stat(path: Path, *args, **kwargs):
                if path == gone:
                    raise FileNotFoundError(path)
                return real_stat(path, *args, **kwargs)

            with patch.object(Path, "stat", stat):
                service._prune(keep=service.cache_dir / f"new{gone.suffix}")

    def test_no_browser_encoder_raises(self, two_episodes: Path, tmp_path: Path) -> None:
        service = DepthPreviewService(tmp_path / "cache")
        with (
            patch("internal_datasets.lerobot.depth_preview._preview_encoder", return_value=None),
            pytest.raises(RuntimeError, match="No browser-playable video encoder"),
        ):
            service.preview_path(DepthPreviewRequest(two_episodes, start=0.0, end=0.5, fps=FPS))
