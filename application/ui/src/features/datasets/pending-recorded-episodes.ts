// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { sessionStorageStore } from '../../components/storage/browser-storage';

export type PendingRecordedEpisodes = {
    expectedEpisodeCount: number;
};

const getStorageKey = (dataset_id: string) => `pending-recorded-episodes:${dataset_id}`;

const parsePending = (value: unknown): PendingRecordedEpisodes | undefined =>
    typeof value === 'object' &&
    value !== null &&
    'expectedEpisodeCount' in value &&
    typeof value.expectedEpisodeCount === 'number' &&
    Number.isFinite(value.expectedEpisodeCount)
        ? { expectedEpisodeCount: value.expectedEpisodeCount }
        : undefined;

export const setPendingRecordedEpisodes = (dataset_id: string, expectedEpisodeCount: number) => {
    sessionStorageStore.setItem(getStorageKey(dataset_id), { expectedEpisodeCount });
};

export const getPendingRecordedEpisodes = (dataset_id: string): PendingRecordedEpisodes | undefined => {
    return sessionStorageStore.getItem(getStorageKey(dataset_id), parsePending).value;
};

export const clearPendingRecordedEpisodes = (dataset_id: string) => {
    sessionStorageStore.removeItem(getStorageKey(dataset_id));
};
