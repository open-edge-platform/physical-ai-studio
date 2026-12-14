// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

export const CHECKPOINT_PERCENTAGE_PRESETS = [25, 50, 75] as const;
export const DEFAULT_CHECKPOINT_PERCENTAGES = [50, 75] as const;

export interface ParsedIntList {
    values: number[];
    error: string | null;
}

export const parsePositiveIntList = (input: string): ParsedIntList => {
    const trimmed = input.trim();
    if (!trimmed) {
        return { values: [], error: null };
    }

    const parts = trimmed.split(',');
    const values = new Set<number>();

    for (const raw of parts) {
        const token = raw.trim();
        if (!token) {
            continue;
        }
        if (!/^\d+$/.test(token)) {
            return { values: [], error: 'Enter positive whole numbers separated by commas.' };
        }
        const parsed = Number(token);
        if (!Number.isSafeInteger(parsed) || parsed < 1) {
            return { values: [], error: 'Enter positive whole numbers separated by commas.' };
        }
        values.add(parsed);
    }

    return { values: [...values].sort((a, b) => a - b), error: null };
};

export const formatExtraCheckpointsSummary = (extra: {
    percentages?: number[];
    epochs?: number[];
    steps?: number[];
}): string | null => {
    const segments: string[] = [];
    if (extra.percentages && extra.percentages.length > 0) {
        segments.push(extra.percentages.map((pct) => `${pct}%`).join(', '));
    }
    if (extra.epochs && extra.epochs.length > 0) {
        segments.push(`epochs ${extra.epochs.join(', ')}`);
    }
    if (extra.steps && extra.steps.length > 0) {
        segments.push(`steps ${extra.steps.join(', ')}`);
    }
    return segments.length > 0 ? segments.join(' · ') : null;
};
