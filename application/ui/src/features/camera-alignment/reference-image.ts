// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Reference images for camera alignment: a frame of a dataset episode, or an image file, kept as a JPEG data URL
// (small enough for local storage), and the reference's edges for the edges overlay.

/** Longest side of a stored reference; training cameras are 640 x 480, so this keeps every pixel of those. */
const MAX_SIDE = 1280;
const JPEG_QUALITY = 0.9;

const toDataUrl = (source: CanvasImageSource, width: number, height: number): string => {
    const scale = Math.min(1, MAX_SIDE / Math.max(width, height));
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    const context = canvas.getContext('2d');
    if (context === null) {
        throw new Error('No 2D canvas in this browser');
    }
    context.drawImage(source, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL('image/jpeg', JPEG_QUALITY);
};

/**
 * The frame at `seconds` of a video, as a JPEG data URL. The video must be same-origin (Studio's dataset video
 * endpoint is), or the browser would not let the frame be read back.
 */
export const captureVideoFrame = (url: string, seconds: number): Promise<string> =>
    new Promise((resolve, reject) => {
        const video = document.createElement('video');
        video.muted = true;
        video.preload = 'auto';
        video.playsInline = true;
        const fail = (message: string) => {
            video.removeAttribute('src');
            video.load();
            reject(new Error(message));
        };
        const timer = window.setTimeout(() => fail('The video did not load in 20 s'), 20_000);
        video.onerror = () => {
            window.clearTimeout(timer);
            fail('The video could not be loaded');
        };
        video.onloadedmetadata = () => {
            video.currentTime = Math.min(Math.max(0, seconds), Math.max(0, video.duration - 0.001));
        };
        video.onseeked = () => {
            window.clearTimeout(timer);
            try {
                resolve(toDataUrl(video, video.videoWidth, video.videoHeight));
            } catch (error) {
                reject(error as Error);
            } finally {
                video.removeAttribute('src');
                video.load();
            }
        };
        video.src = url;
    });

/** An image file (PNG, JPEG, …) as a JPEG data URL, scaled down if large. */
export const readImageFile = async (file: File): Promise<string> => {
    const bitmap = await createImageBitmap(file);
    try {
        return toDataUrl(bitmap, bitmap.width, bitmap.height);
    } finally {
        bitmap.close();
    }
};

/**
 * Edge strength (0..1) of a greyscale image by the Sobel operator, normalised to the image's strong edges so a dim
 * reference shows as clearly as a bright one. `gray` is row by row, values 0..255.
 */
export const sobelEdges = (gray: Uint8ClampedArray | number[], width: number, height: number): Float32Array => {
    const out = new Float32Array(width * height);
    let max = 0;
    for (let y = 1; y < height - 1; y += 1) {
        for (let x = 1; x < width - 1; x += 1) {
            const i = y * width + x;
            const a = gray[i - width - 1];
            const b = gray[i - width];
            const c = gray[i - width + 1];
            const d = gray[i - 1];
            const f = gray[i + 1];
            const g = gray[i + width - 1];
            const h = gray[i + width];
            const k = gray[i + width + 1];
            const gx = c + 2 * f + k - (a + 2 * d + g);
            const gy = g + 2 * h + k - (a + 2 * b + c);
            const magnitude = Math.sqrt(gx * gx + gy * gy);
            out[i] = magnitude;
            max = Math.max(max, magnitude);
        }
    }
    // The 98th percentile, not the maximum: one glint must not dim every other edge.
    const sorted = Array.from(out.filter((value) => value > 0)).sort((p, q) => p - q);
    const scale = sorted.length > 0 ? sorted[Math.floor(sorted.length * 0.98)] || max : 1;
    for (let i = 0; i < out.length; i += 1) {
        out[i] = Math.min(1, out[i] / scale);
    }
    return out;
};

/** The reference's edges drawn in `rgb` on transparency, as a PNG data URL: lines to line the live image up with. */
export const edgeImage = async (dataUrl: string, rgb: [number, number, number]): Promise<string> => {
    const image = new Image();
    image.src = dataUrl;
    await image.decode();
    const canvas = document.createElement('canvas');
    canvas.width = image.naturalWidth;
    canvas.height = image.naturalHeight;
    const context = canvas.getContext('2d');
    if (context === null) {
        throw new Error('No 2D canvas in this browser');
    }
    context.drawImage(image, 0, 0);
    const pixels = context.getImageData(0, 0, canvas.width, canvas.height);
    const gray = new Uint8ClampedArray(canvas.width * canvas.height);
    for (let i = 0; i < gray.length; i += 1) {
        const p = i * 4;
        gray[i] = 0.299 * pixels.data[p] + 0.587 * pixels.data[p + 1] + 0.114 * pixels.data[p + 2];
    }
    const edges = sobelEdges(gray, canvas.width, canvas.height);
    for (let i = 0; i < edges.length; i += 1) {
        const p = i * 4;
        // Weak texture fades out; real edges (table, boxes, the arm's base) stay solid.
        const strength = Math.max(0, Math.min(1, (edges[i] - 0.25) / 0.35));
        pixels.data[p] = rgb[0];
        pixels.data[p + 1] = rgb[1];
        pixels.data[p + 2] = rgb[2];
        pixels.data[p + 3] = Math.round(255 * strength);
    }
    context.putImageData(pixels, 0, 0);
    return canvas.toDataURL('image/png');
};
