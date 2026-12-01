// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { rs } from '@rstest/core';

import { localStorageStore, parseBoolean, parseString, sessionStorageStore } from './browser-storage';

const parseNumber = (value: unknown) => (typeof value === 'number' && Number.isFinite(value) ? value : undefined);
const blocked = () => {
    throw new DOMException('blocked', 'SecurityError');
};

describe.each([
    ['localStorage', localStorageStore],
    ['sessionStorage', sessionStorageStore],
] as const)('%s adapter', (type, store) => {
    afterEach(() => {
        rs.restoreAllMocks();
        window.localStorage.clear();
        window.sessionStorage.clear();
    });

    it('uses the physicalai prefix, JSON values, and the correct storage', () => {
        expect(store.setItem('test:project-1', 'camera')).toBe(true);
        expect(window[type].getItem('physicalai:test:project-1')).toBe('"camera"');
        expect(window[type === 'localStorage' ? 'sessionStorage' : 'localStorage'].length).toBe(0);
        expect(store.getItem('test:project-1', parseString)).toEqual({ value: 'camera', failed: false });
        expect(store.getItem('test:project-2', parseString)).toEqual({ value: undefined, failed: false });
        expect(store.removeItem('test:project-1')).toBe(true);
        expect(window[type].length).toBe(0);
    });

    it('keeps false distinct from a missing preference', () => {
        store.setItem('test', false);
        expect(store.getItem('test', parseBoolean)).toEqual({ value: false, failed: false });
    });

    it.each(['not JSON', 'null', 'true', '"42"', '{}', '[]'])(
        'ignores invalid data without mutating storage: %s',
        (raw) => {
            window[type].setItem('physicalai:test', raw);
            expect(store.getItem('test', parseNumber)).toEqual({ value: undefined, failed: false });
            expect(window[type].getItem('physicalai:test')).toBe(raw);
        }
    );

    it('treats an empty string preference as unset', () => {
        store.setItem('test', '');
        expect(store.getItem('test', parseString).value).toBeUndefined();
    });

    it('reports blocked reads, writes and removals without throwing', () => {
        rs.spyOn(Storage.prototype, 'getItem').mockImplementation(blocked);
        rs.spyOn(Storage.prototype, 'setItem').mockImplementation(blocked);
        rs.spyOn(Storage.prototype, 'removeItem').mockImplementation(blocked);
        expect(store.getItem('test', parseNumber)).toEqual({ value: undefined, failed: true });
        expect(store.setItem('test', 42)).toBe(false);
        expect(store.removeItem('test')).toBe(false);
    });

    it('catches access to a blocked storage property too', () => {
        rs.spyOn(window, type, 'get').mockImplementation(blocked);
        expect(store.getItem('test', parseNumber)).toEqual({ value: undefined, failed: true });
        expect(store.setItem('test', 42)).toBe(false);
        expect(store.removeItem('test')).toBe(false);
    });

    it('removes a stale value when its replacement cannot be stored', () => {
        store.setItem('test', 1);
        rs.spyOn(Storage.prototype, 'setItem').mockImplementation(blocked);
        expect(store.setItem('test', 2)).toBe(false);
        expect(store.getItem('test', parseNumber).value).toBeUndefined();
    });

    it.each([undefined, 1n])('handles unserializable values like failed writes: %s', (value) => {
        store.setItem('test', 1);
        expect(store.setItem('test', value)).toBe(false);
        expect(store.getItem('test', parseNumber).value).toBeUndefined();
    });
});
