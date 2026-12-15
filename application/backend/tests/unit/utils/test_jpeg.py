"""Live preview JPEGs: color frames as they are, depth maps colorized."""

import cv2
import numpy as np

from utils.jpeg import colorize_depth, encode_jpeg_preview, encode_jpeg_rgb


def test_near_is_red_far_is_blue_and_no_reading_is_black() -> None:
    depth = np.zeros((4, 8), dtype=np.uint16)
    depth[:, :4] = 300
    depth[:, 4:7] = 3000

    rgb = colorize_depth(depth)

    assert rgb.shape == (4, 8, 3)
    assert rgb.dtype == np.uint8
    near, far, missing = rgb[0, 0], rgb[0, 5], rgb[0, 7]
    assert near[0] > near[2]
    assert far[2] > far[0]
    assert missing.tolist() == [0, 0, 0]


def test_a_depth_map_with_a_channel_axis_is_accepted() -> None:
    assert colorize_depth(np.full((4, 8, 1), 1000, dtype=np.uint16)).shape == (4, 8, 3)


def test_a_depth_map_without_readings_is_black() -> None:
    rgb = colorize_depth(np.zeros((6, 4), dtype=np.uint16))

    assert rgb.shape == (6, 4, 3)
    assert not rgb.any()


def test_a_large_depth_map_is_subsampled_to_320_px() -> None:
    rgb = colorize_depth(np.full((1080, 1920), 1000, dtype=np.uint16))

    assert max(rgb.shape[:2]) <= 320


def test_sparse_and_narrow_range_depth_maps_colorize_cleanly() -> None:
    depth = np.zeros((360, 640), dtype=np.uint16)
    # Odd coordinates after the 2x preview stride miss the coarse percentile subsample and exercise the fallback.
    depth[2, 2] = 100
    depth[2, 4] = 101

    rgb = colorize_depth(depth)

    assert rgb.shape == (180, 320, 3)
    assert rgb[0, 0].tolist() == [0, 0, 0]
    assert rgb[1, 1].any()
    assert rgb[1, 2].any()


def test_previews_colorize_depth_and_keep_color_as_is() -> None:
    color = np.zeros((4, 8, 3), dtype=np.uint8)
    color[..., 1] = 200
    depth = np.zeros((4, 8, 1), dtype=np.uint16)
    depth[:, :4, 0] = 300
    depth[:, 4:7, 0] = 3000

    assert encode_jpeg_preview(color) == encode_jpeg_rgb(color)
    assert encode_jpeg_preview(depth) == encode_jpeg_rgb(colorize_depth(depth))
    decoded = cv2.imdecode(np.frombuffer(encode_jpeg_preview(depth), np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (4, 8, 3)
