// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

export const CHECKPOINT_PERCENTAGE_PRESETS = [25, 50, 75] as const;
const MAX_MILESTONES = 50;

export const DEFAULT_EXTRA_CHECKPOINTS = { enabled: false, percentages: [50, 75], epochs: '', steps: '' };
export type ExtraCheckpointForm = typeof DEFAULT_EXTRA_CHECKPOINTS;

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
        const parsed = Number(token);
        if (!/^\d+$/.test(token) || !Number.isSafeInteger(parsed) || parsed < 1) {
            return { values: [], error: 'Enter positive whole numbers separated by commas.' };
        }
        values.add(parsed);
        if (values.size > MAX_MILESTONES) {
            return { values: [], error: `Enter at most ${MAX_MILESTONES} distinct values.` };
        }
    }

    return { values: [...values].sort((a, b) => a - b), error: null };
};

export const parseExtraCheckpoints = (form: ExtraCheckpointForm) => {
    const epochs = parsePositiveIntList(form.enabled ? form.epochs : '');
    const steps = parsePositiveIntList(form.enabled ? form.steps : '');
    return {
        errors: { epochs: epochs.error, steps: steps.error },
        payload: { percentages: form.enabled ? form.percentages : [], epochs: epochs.values, steps: steps.values },
    };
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
