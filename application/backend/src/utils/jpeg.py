"""JPEG encoding utilities using OpenCV."""

from __future__ import annotations

import cv2
import numpy as np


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
    success, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not success:
        msg = "JPEG encoding failed"
        raise RuntimeError(msg)
    return buf.tobytes()


_PREVIEW_MAX_SIDE = 640
"""Longest side of a colorized depth preview; previews are shown in small tiles."""


def colorize_depth(depth: np.ndarray) -> np.ndarray:
    """Render a ``uint16`` millimetre depth map as a small RGB image for previews.

    Near is red and far is blue (turbo colormap), stretched between the 2nd and
    98th percentile of the valid depths in the frame; pixels without a depth
    reading (0) are black. The map is subsampled to at most 640 px on its
    longest side first, so a 1080p depth map costs about a millisecond.

    Args:
        depth: HxW or HxWx1 depth map.

    Returns:
        RGB uint8 image, at most 640 px on its longest side.
    """
    depth = depth.reshape(depth.shape[:2])
    step = max(1, -(-max(depth.shape) // _PREVIEW_MAX_SIDE))
    small = depth[::step, ::step]
    valid = small > 0
    readings = small[valid]
    if readings.size == 0:
        return np.zeros((*small.shape, 3), dtype=np.uint8)
    near, far = np.percentile(readings[:: max(1, readings.size // 20000)], (2, 98))
    scaled = (small.astype(np.float32) - near) / max(float(far - near), 1.0)
    # Near is hot: invert so the colormap's red end is the closest surface.
    codes = (255 * (1.0 - np.clip(scaled, 0.0, 1.0))).astype(np.uint8)
    bgr = cv2.applyColorMap(codes, cv2.COLORMAP_TURBO)
    bgr[~valid] = 0
    return np.ascontiguousarray(bgr[:, :, ::-1])


def encode_jpeg_preview(image: np.ndarray, quality: int = 80) -> bytes:
    """Encode a store frame to JPEG for a preview: RGB as is, a ``uint16`` depth map colorized.

    Returns:
        JPEG-encoded bytes.
    """
    if image.dtype == np.uint16:
        image = colorize_depth(image)
    return encode_jpeg_rgb(image, quality)
