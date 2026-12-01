// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { getMinimumMetricPoint } from './minimum-metric-point';
import type { MetricsEntry } from './types';

const entry = (step: number, val_loss: MetricsEntry['val_loss']): MetricsEntry => ({
    step,
    epoch: null,
    train_loss: null,
    val_loss,
});
const getY = (row: MetricsEntry) => row.val_loss;

describe('getMinimumMetricPoint', () => {
    it('finds the lowest finite loss, including zero, among sparse metrics', () => {
        const minimum = entry(4, 0);
        const data = [entry(0, null), entry(1, undefined), entry(2, NaN), entry(3, Infinity), minimum, entry(5, 0.2)];

        expect(getMinimumMetricPoint(data, getY)).toEqual({ entry: minimum, value: 0 });
    });

    it('keeps the first minimum when later losses tie', () => {
        const minimum = entry(1, 0.2);

        expect(getMinimumMetricPoint([minimum, entry(2, 0.2)], getY)?.entry).toBe(minimum);
    });

    it('moves the minimum only when a lower loss arrives', () => {
        const initial = entry(1, 0.5);
        const lower = entry(3, 0.3);
        const data = [initial, entry(2, 0.7)];

        expect(getMinimumMetricPoint(data, getY)?.entry).toBe(initial);
        expect(getMinimumMetricPoint([...data, lower], getY)?.entry).toBe(lower);
    });

    it.each([{ data: [] }, { data: [entry(0, null), entry(1, NaN), entry(2, -Infinity)] }])(
        'omits the marker when there are no finite losses',
        ({ data }) => {
            expect(getMinimumMetricPoint(data, getY)).toBeUndefined();
        }
    );
});
