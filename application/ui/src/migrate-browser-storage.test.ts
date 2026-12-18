// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { rs } from '@rstest/core';

import { migrateBrowserStorage } from './migrate-browser-storage';

afterEach(() => {
    rs.restoreAllMocks();
    window.localStorage.clear();
    window.sessionStorage.clear();
});

it('migrates the legacy formats, groups inference drafts, and leaves unrelated data alone', () => {
    window.localStorage.setItem('physicalai:lastDataset:p1', 'dataset-1');
    window.localStorage.setItem('physicalai:thumbnailCamera:d1', 'observation.images.top');
    window.localStorage.setItem('simulation-scene:r1', 'yahtzee');
    window.localStorage.setItem('physicalai:featureFlags:ipcam', 'false');
    window.localStorage.setItem('unrelated', 'leave me');
    window.sessionStorage.setItem('simulation-cameras-dismissed:e1:r1', '1');
    window.sessionStorage.setItem('physicalai.pending-recorded-episodes:d1', '{"expectedEpisodeCount":3}');
    window.sessionStorage.setItem('physicalai:inferenceSettings:p1:task', '"Pick the cube"');
    window.sessionStorage.setItem('physicalai:inferenceSettings:p1:taskEdited', 'true');
    window.sessionStorage.setItem('physicalai:inferenceSettings:p1:hz', '15');
    window.sessionStorage.setItem('physicalai:inferenceSettings:p1:threshold', 'not JSON');
    window.sessionStorage.setItem('physicalai:inferenceSettings:p1:mode', '"rtc"');
    window.sessionStorage.setItem('physicalai:inferenceSettings:p1:horizon', '10');
    window.sessionStorage.setItem('physicalai:inferenceSettings:p1:guidance', '2.5');
    window.sessionStorage.setItem('physicalai:inferenceSettings:p2:task', '"Stack the plates"');

    migrateBrowserStorage();

    expect({ ...window.localStorage }).toEqual({
        'physicalai:lastDataset:p1': '"dataset-1"',
        'physicalai:thumbnailCamera:d1': '"observation.images.top"',
        'physicalai:simulation-scene:r1': '"yahtzee"',
        'physicalai:featureFlags:ipcam': 'false',
        unrelated: 'leave me',
    });
    expect({ ...window.sessionStorage }).toEqual({
        'physicalai:simulation-cameras-dismissed:e1:r1': 'true',
        'physicalai:pending-recorded-episodes:d1': '{"expectedEpisodeCount":3}',
        'physicalai:inferenceSettings:p1':
            '{"task":"Pick the cube","taskEdited":true,"hz":15,"mode":"rtc","horizon":10,"guidance":2.5}',
        'physicalai:inferenceSettings:p2': '{"task":"Stack the plates"}',
    });
    const before = { ...window.localStorage, ...window.sessionStorage };
    migrateBrowserStorage();
    expect({ ...window.localStorage, ...window.sessionStorage }).toEqual(before);
});

it('never overwrites current preferences with an older draft', () => {
    window.sessionStorage.setItem('physicalai:inferenceSettings:p1:task', '"Old task"');
    window.sessionStorage.setItem('physicalai:inferenceSettings:p1', '{"task":"New task"}');
    migrateBrowserStorage();
    expect(window.sessionStorage.getItem('physicalai:inferenceSettings:p1')).toBe('{"task":"New task"}');
    expect(window.sessionStorage.getItem('physicalai:inferenceSettings:p1:task')).toBeNull();
});

it('retains the source when copying fails, allowing the next startup to retry', () => {
    window.localStorage.setItem('physicalai:lastDataset:p1', 'dataset-1');
    const blocked = rs.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
        throw new Error('full');
    });
    expect(migrateBrowserStorage).not.toThrow();
    expect(window.localStorage.getItem('physicalai:lastDataset:p1')).toBe('dataset-1');
    blocked.mockRestore();
    migrateBrowserStorage();
    expect(window.localStorage.getItem('physicalai:lastDataset:p1')).toBe('"dataset-1"');
});

it('continues with session storage when local storage is blocked', () => {
    rs.spyOn(window, 'localStorage', 'get').mockImplementation(() => {
        throw new Error('blocked');
    });
    window.sessionStorage.setItem('simulation-cameras-dismissed:e1:r1', '1');
    expect(migrateBrowserStorage).not.toThrow();
    expect(window.sessionStorage.getItem('physicalai:simulation-cameras-dismissed:e1:r1')).toBe('true');
});
