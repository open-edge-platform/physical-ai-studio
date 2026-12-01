// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { MetricLine, MetricsEntry } from './types';

export const getMinimumMetricPoint = (data: MetricsEntry[], getY: MetricLine['getY']) =>
    data.reduce<{ entry: MetricsEntry; value: number } | undefined>((minimum, entry) => {
        const value = getY(entry);
        // Missing and non-finite losses cannot identify a saved checkpoint.
        if (value == null || !Number.isFinite(value)) return minimum;
        return !minimum || value < minimum.value ? { entry, value } : minimum;
    }, undefined);
