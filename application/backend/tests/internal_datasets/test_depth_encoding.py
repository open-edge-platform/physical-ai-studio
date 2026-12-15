"""The depth encoder: lossless 12-bit HEVC, used only for datasets with depth features."""

from unittest.mock import patch

import pytest

from internal_datasets.lerobot import video_encoding_settings
from internal_datasets.lerobot.video_encoding_settings import (
    DEPTH_VCODEC,
    DepthEncoderUnavailableError,
    StudioDepthEncoderConfig,
    VideoEncodingSettings,
    _encode_probe_depth,
    _encode_probe_depth_once,
    _UnsupportedDepthEncoderConfig,
    features_have_depth,
)


@pytest.fixture(autouse=True)
def forget_probes():
    video_encoding_settings._DEPTH_PROBE_OK.clear()
    yield
    video_encoding_settings._DEPTH_PROBE_OK.clear()


@pytest.fixture
def depth_encoder_available():
    """Constructing the config probes FFmpeg; pretend it has libx265, so the test runs on LGPL builds too."""
    with patch.object(video_encoding_settings, "_encode_probe_depth_once", return_value=True):
        yield


@pytest.mark.usefixtures("depth_encoder_available")
def test_depth_is_lossless_12_bit_hevc_capped_at_two_threads() -> None:
    config = StudioDepthEncoderConfig()

    assert config.vcodec == DEPTH_VCODEC == "hevc"
    assert config.pix_fmt == "gray12le"
    assert config.g == 10
    assert config.crf is None
    assert config.preset == "ultrafast"
    x265 = config.extra_options["x265-params"]
    assert "lossless=1" in x265
    assert "pools=2" in x265
    assert "frame-threads=1" in x265
    assert "ctu=16" in x265
    assert "min-cu-size=16" in x265
    assert "rd=1" in x265
    assert "bframes=0" in x265
    assert "rc-lookahead=0" in x265
    assert "scenecut=0" in x265


def test_depth_encoder_roundtrips_12_bit_codes_losslessly(tmp_path) -> None:
    if not _encode_probe_depth_once(DEPTH_VCODEC, "gray12le"):
        pytest.skip("12-bit HEVC encoder (libx265) is unavailable in this FFmpeg build")

    from fractions import Fraction

    import av
    import numpy as np
    from lerobot.datasets.depth_utils import quantize_depth

    config = StudioDepthEncoderConfig()
    rng = np.random.default_rng(0)
    raw_frames = [
        np.zeros((360, 640), dtype=np.uint16),
        np.full((360, 640), 10000, dtype=np.uint16),
        *(rng.integers(0, 10001, size=(360, 640), dtype=np.uint16) for _ in range(12)),
    ]
    expected = [quantize_depth(frame, video_backend=None) for frame in raw_frames]
    video_path = tmp_path / "depth.mp4"

    with av.open(str(video_path), "w") as container:
        stream = container.add_stream(config.vcodec, 30, options=config.get_codec_options(as_strings=True))
        stream.pix_fmt = config.pix_fmt
        stream.width, stream.height, stream.time_base = 640, 360, Fraction(1, 30)
        for index, frame in enumerate(raw_frames):
            video_frame = quantize_depth(frame, video_backend="pyav")
            video_frame.pts, video_frame.time_base = index, Fraction(1, 30)
            for packet in stream.encode(video_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    with av.open(str(video_path), "r") as container:
        decoded = [frame.to_ndarray(format=config.pix_fmt) for frame in container.decode(video=0)]

    assert len(decoded) == len(expected)
    for actual, want in zip(decoded, expected, strict=True):
        assert np.array_equal(actual, want)


def test_an_ffmpeg_without_a_depth_encoder_raises_with_the_build_flag() -> None:
    with (
        patch.object(video_encoding_settings, "_encode_probe_depth_once", return_value=False),
        pytest.raises(DepthEncoderUnavailableError, match="ENABLE_X265_DEPTH=true"),
    ):
        StudioDepthEncoderConfig().resolve_vcodec()


def test_only_a_successful_probe_is_remembered() -> None:
    with patch.object(video_encoding_settings, "_encode_probe_depth_once", side_effect=[False, True]) as probe:
        assert not _encode_probe_depth("hevc", "gray12le")
        assert _encode_probe_depth("hevc", "gray12le")
        assert _encode_probe_depth("hevc", "gray12le")

    assert probe.call_count == 2


def test_an_unknown_codec_fails_the_probe() -> None:
    assert not _encode_probe_depth_once("not-a-codec", "gray12le")


@pytest.mark.parametrize(
    ("features", "expected"),
    [
        ({"observation.images.top": {"dtype": "video", "info": {"is_depth_map": False}}}, False),
        ({"observation.images.top_depth": {"dtype": "video", "info": {"is_depth_map": True}}}, True),
        ({"observation.images.top_depth": {"dtype": "image", "info": {"is_depth_map": True}}}, True),
        ({"observation.images.top": {"dtype": "video", "info": None}}, False),
        ({"observation.state": {"dtype": "float32"}}, False),
    ],
)
def test_features_have_depth(features: dict, expected: bool) -> None:
    assert features_have_depth(features) is expected


@pytest.mark.usefixtures("depth_encoder_available")
def test_writers_get_the_depth_encoder_only_when_recording_depth() -> None:
    settings = VideoEncodingSettings()

    assert isinstance(settings.to_lerobot_write_kwargs()["depth_encoder"], _UnsupportedDepthEncoderConfig)
    assert isinstance(settings.to_lerobot_write_kwargs(record_depth=True)["depth_encoder"], StudioDepthEncoderConfig)


def test_the_placeholder_refuses_to_encode_depth() -> None:
    with pytest.raises(NotImplementedError, match="without depth features"):
        _UnsupportedDepthEncoderConfig().get_codec_options()
