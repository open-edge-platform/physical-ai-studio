// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { rs } from '@rstest/core';

import {
    clearPendingRecordedEpisodes,
    getPendingRecordedEpisodes,
    setPendingRecordedEpisodes,
} from './pending-recorded-episodes';

const DATASET_ID = 'dataset-1';

describe('pending recorded episodes', () => {
    afterEach(() => {
        rs.restoreAllMocks();
        window.sessionStorage.clear();
    });

    it('returns the expected episode count stored for a dataset', () => {
        setPendingRecordedEpisodes(DATASET_ID, 3);

        expect(getPendingRecordedEpisodes(DATASET_ID)).toMatchObject({ expectedEpisodeCount: 3 });
    });

    it('clears the expected episode count once it is reached', () => {
        setPendingRecordedEpisodes(DATASET_ID, 3);
        clearPendingRecordedEpisodes(DATASET_ID);

        expect(getPendingRecordedEpisodes(DATASET_ID)).toBeUndefined();
    });

    it.each(['not JSON', 'null', '[]', '{}', '{"expectedEpisodeCount":"3"}'])('ignores invalid data: %s', (raw) => {
        const key = `physicalai:pending-recorded-episodes:${DATASET_ID}`;
        window.sessionStorage.setItem(key, raw);
        expect(getPendingRecordedEpisodes(DATASET_ID)).toBeUndefined();
        expect(window.sessionStorage.getItem(key)).toBe(raw);
    });

    it('does not interrupt recording flows when browser storage is blocked', () => {
        const blocked = () => {
            throw new DOMException('blocked', 'SecurityError');
        };
        rs.spyOn(Storage.prototype, 'getItem').mockImplementation(blocked);
        rs.spyOn(Storage.prototype, 'setItem').mockImplementation(blocked);
        rs.spyOn(Storage.prototype, 'removeItem').mockImplementation(blocked);
        expect(() => setPendingRecordedEpisodes(DATASET_ID, 3)).not.toThrow();
        expect(getPendingRecordedEpisodes(DATASET_ID)).toBeUndefined();
        expect(() => clearPendingRecordedEpisodes(DATASET_ID)).not.toThrow();
    });
});
