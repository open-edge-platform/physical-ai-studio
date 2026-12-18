// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { rs } from '@rstest/core';

import { featureFlags, setFeatureFlag } from './feature-flags';

describe('feature flag storage overrides', () => {
    afterEach(() => {
        rs.restoreAllMocks();
        rs.unstubAllEnvs();
        window.localStorage.clear();
    });

    it('reads JSON boolean overrides and falls back to the environment when cleared', () => {
        rs.stubEnv('PUBLIC_ENABLE_IP_CAM', 'false');
        window.localStorage.setItem('physicalai:featureFlags:ipcam', 'true');
        expect(featureFlags.ipCamera).toBe(true);
        setFeatureFlag('ipcam', false);
        expect(featureFlags.ipCamera).toBe(false);
        expect(window.localStorage.getItem('physicalai:featureFlags:ipcam')).toBe('false');
        setFeatureFlag('ipcam');
        expect(window.localStorage.getItem('physicalai:featureFlags:ipcam')).toBeNull();
        expect(featureFlags.ipCamera).toBe(false);
    });

    it('uses the environment when an override is invalid', () => {
        rs.stubEnv('PUBLIC_ENABLE_IP_CAM', 'true');
        window.localStorage.setItem('physicalai:featureFlags:ipcam', 'not a boolean');
        expect(featureFlags.ipCamera).toBe(true);
    });

    it('does not throw when overrides cannot be read, written or cleared', () => {
        rs.stubEnv('PUBLIC_ENABLE_IP_CAM', 'true');
        const blocked = () => {
            throw new DOMException('blocked', 'SecurityError');
        };
        rs.spyOn(Storage.prototype, 'getItem').mockImplementation(blocked);
        rs.spyOn(Storage.prototype, 'setItem').mockImplementation(blocked);
        rs.spyOn(Storage.prototype, 'removeItem').mockImplementation(blocked);
        expect(featureFlags.ipCamera).toBe(true);
        expect(() => setFeatureFlag('ipcam', false)).not.toThrow();
        expect(() => setFeatureFlag('ipcam')).not.toThrow();
    });
});
