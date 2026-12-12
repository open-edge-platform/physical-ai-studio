"""JPEG encoding utilities using OpenCV."""

from __future__ import annotations

import math

import cv2
import numpy as np

_PREVIEW_MAX_SIDE = 320
"""Longest side of a colorized live depth preview; previews are shown in small tiles."""

# Precomputed Turbo colormap tables: index 0 is black (no depth reading), 1 is far (blue), 255 is near (red).
_TURBO_BGR: np.ndarray = np.zeros((256, 3), dtype=np.uint8)
_TURBO_BGR[1:] = cv2.applyColorMap(
    np.rint(np.linspace(0, 255, 255)).astype(np.uint8).reshape(255, 1),
    cv2.COLORMAP_TURBO,
).reshape(255, 3)
_TURBO_RGB: np.ndarray = np.ascontiguousarray(_TURBO_BGR[:, ::-1])


def _encode_jpeg_bgr(bgr: np.ndarray, quality: int = 80) -> bytes:
    success, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        msg = "JPEG encoding failed"
        raise RuntimeError(msg)
    return buf.tobytes()


def encode_jpeg_rgb(image: np.ndarray, quality: int = 80) -> bytes:
    """Encode an RGB image to JPEG bytes.

    Args:
        image: HxWx3 numpy array in RGB channel order.
        quality: JPEG quality 1-100 (default 80).

    Returns:
        JPEG-encoded bytes.
    """
    # Convert RGB → BGR (OpenCV convention) and ensure contiguous memory layout.
    bgr = np.ascontiguousarray(image[:, :, ::-1])
    return _encode_jpeg_bgr(bgr, quality)


def _depth_colormap_indices(depth: np.ndarray) -> np.ndarray:
    """Map a ``uint16`` depth map to Turbo LUT indices: 0 is missing, 1 is far, 255 is near."""
    depth_2d = depth.reshape(depth.shape[:2])
    step = max(1, -(-max(depth_2d.shape) // _PREVIEW_MAX_SIDE))
    small = depth_2d[::step, ::step]
    # Estimate percentiles on a coarse spatial subsample instead of copying every valid pixel.
    pstep = max(1, math.isqrt(small.size // 4096)) if small.size >= 4096 else 1
    sample = small[::pstep, ::pstep]
    readings = sample[sample > 0]
    if readings.size == 0:
        readings = small[small > 0]
        if readings.size == 0:
            return np.zeros(small.shape, dtype=np.uint8)
    near, far = np.percentile(readings, (2, 98))
    near_f, far_f = float(near), float(far)
    span = max(far_f - near_f, 1.0)
    near_i = max(1, min(65535, round(near_f)))
    far_i = max(near_i, min(65535, round(far_f)))
    lut = np.empty(65536, dtype=np.uint8)
    lut[0] = 0
    lut[1:near_i] = 255
    if far_i > near_i:
        vals = np.arange(near_i, far_i + 1, dtype=np.float32)
        norm = np.clip((vals - near_f) / span, 0.0, 1.0)
        lut[near_i : far_i + 1] = np.rint(1.0 + 254.0 * (1.0 - norm)).astype(np.uint8)
    else:
        lut[near_i] = 255
    if far_i + 1 < 65536:
        lut[far_i + 1 :] = 1
    return lut[small]


def colorize_depth(depth: np.ndarray) -> np.ndarray:
    """Render a ``uint16`` millimetre depth map as a small RGB image for previews.

    Near is red and far is blue (turbo colormap), stretched between the 2nd and
    98th percentile of the valid depths in the frame; pixels without a depth
    reading (0) are black. The map is subsampled to at most 320 px on its
    longest side first so live preview colorization stays cheap across cameras.

    Args:
        depth: HxW or HxWx1 depth map.

    Returns:
        RGB uint8 image, at most 320 px on its longest side.
    """
    return _TURBO_RGB[_depth_colormap_indices(depth)]


def encode_jpeg_preview(image: np.ndarray, quality: int = 80) -> bytes:
    """Encode a store frame to JPEG for a preview: RGB as is, a ``uint16`` depth map colorized.

    Returns:
        JPEG-encoded bytes.
    """
    if image.dtype == np.uint16:
        return _encode_jpeg_bgr(_TURBO_BGR[_depth_colormap_indices(image)], quality)
    return encode_jpeg_rgb(image, quality)
