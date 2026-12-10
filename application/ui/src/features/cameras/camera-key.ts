// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

/**
 * The backend's key for a camera name (`sanitize_camera_name` in `robots/features.py`): lowercase, every run of other
 * characters than `a-z`, `0-9`, space, `_` and `-` replaced by one `_`. Datasets and runtime sessions use this key.
 */
export const cameraKey = (name: string): string => name.toLowerCase().replace(/[^a-z0-9 _-]+/g, '_');
