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
def test_depth_is_lossless_12_bit_hevc_capped_at_four_threads() -> None:
    config = StudioDepthEncoderConfig()

    assert config.vcodec == DEPTH_VCODEC == "hevc"
    assert config.pix_fmt == "gray12le"
    assert config.crf is None
    assert config.preset == "ultrafast"
    x265 = config.extra_options["x265-params"]
    assert "lossless=1" in x265
    assert "pools=4" in x265
    assert "frame-threads=1" in x265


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
