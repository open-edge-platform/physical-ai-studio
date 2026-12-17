// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { localStorageStore, parseString } from '../../components/storage/browser-storage';

const getStorageKey = (projectId: string): string => `lastDataset:${projectId}`;

export const getLastUsedDatasetId = (projectId: string): string | undefined => {
    return localStorageStore.getItem(getStorageKey(projectId), parseString).value;
};

export const setLastUsedDatasetId = (projectId: string, datasetId: string): void => {
    localStorageStore.setItem(getStorageKey(projectId), datasetId);
};

export const clearLastUsedDatasetId = (projectId: string): void => {
    localStorageStore.removeItem(getStorageKey(projectId));
};
