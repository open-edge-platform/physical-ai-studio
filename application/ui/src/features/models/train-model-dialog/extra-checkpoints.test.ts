// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { formatExtraCheckpointsSummary, parsePositiveIntList } from './extra-checkpoints';

describe('parsePositiveIntList', () => {
    it('returns empty list for blank input', () => {
        expect(parsePositiveIntList('')).toEqual({ values: [], error: null });
        expect(parsePositiveIntList('   ')).toEqual({ values: [], error: null });
    });

    it('parses, deduplicates, and sorts comma-separated positive integers', () => {
        expect(parsePositiveIntList('10, 2, 10, 5,')).toEqual({ values: [2, 5, 10], error: null });
    });

    it.each(['0', '-2', '1.5', 'abc', '2, nope'])('rejects invalid input %s', (input) => {
        const result = parsePositiveIntList(input);
        expect(result.values).toEqual([]);
        expect(result.error).not.toBeNull();
    });
});

describe('formatExtraCheckpointsSummary', () => {
    it('returns null when empty', () => {
        expect(formatExtraCheckpointsSummary({})).toBeNull();
        expect(formatExtraCheckpointsSummary({ percentages: [], epochs: [], steps: [] })).toBeNull();
    });

    it('formats percentages, epochs, and steps concisely', () => {
        expect(formatExtraCheckpointsSummary({ percentages: [50, 75], epochs: [2, 4], steps: [500] })).toBe(
            '50%, 75% · epochs 2, 4 · steps 500'
        );
    });
});
