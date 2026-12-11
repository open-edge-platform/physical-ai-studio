// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { cameraKey } from './camera-key';

describe('cameraKey', () => {
    // Expected values from the backend's sanitize_camera_name.
    it.each([
        ['Overview', 'overview'],
        ['Wrist Cam!', 'wrist cam_'],
        ['Front/Left (2)', 'front_left _2_'],
        ['Café', 'caf_'],
        ['top-1_A', 'top-1_a'],
    ])('maps %s to %s like the backend', (name, key) => {
        expect(cameraKey(name)).toBe(key);
    });

    it('leaves a key as it is', () => {
        expect(cameraKey('front_left _2_')).toBe('front_left _2_');
    });
});
