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
        rs.stubEnv('PUBLIC_ENABLE_PLUGINS', 'false');
        window.localStorage.setItem('physicalai:featureFlags:plugins', 'true');
        expect(featureFlags.plugins).toBe(true);
        setFeatureFlag('plugins', false);
        expect(featureFlags.plugins).toBe(false);
        expect(window.localStorage.getItem('physicalai:featureFlags:plugins')).toBe('false');
        setFeatureFlag('plugins');
        expect(window.localStorage.getItem('physicalai:featureFlags:plugins')).toBeNull();
        expect(featureFlags.plugins).toBe(false);
    });

    it('uses the environment when an override is invalid', () => {
        rs.stubEnv('PUBLIC_ENABLE_PLUGINS', 'true');
        window.localStorage.setItem('physicalai:featureFlags:plugins', 'not a boolean');
        expect(featureFlags.plugins).toBe(true);
    });

    it('does not throw when overrides cannot be read, written or cleared', () => {
        rs.stubEnv('PUBLIC_ENABLE_PLUGINS', 'true');
        const blocked = () => {
            throw new DOMException('blocked', 'SecurityError');
        };
        rs.spyOn(Storage.prototype, 'getItem').mockImplementation(blocked);
        rs.spyOn(Storage.prototype, 'setItem').mockImplementation(blocked);
        rs.spyOn(Storage.prototype, 'removeItem').mockImplementation(blocked);
        expect(featureFlags.plugins).toBe(true);
        expect(() => setFeatureFlag('plugins', false)).not.toThrow();
        expect(() => setFeatureFlag('plugins')).not.toThrow();
    });
});
