// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useEffect } from 'react';

import { parseString } from '../../../components/storage/browser-storage';
import { useLocalStorage } from '../../../components/storage/use-storage';
import { useDatasetCameras, type DatasetCamera } from '../use-dataset-cameras';

interface UseThumbnailCameraResult {
    cameras: DatasetCamera[];
    thumbnailCamera: string | undefined;
    isLoading: boolean;
    changeThumbnailCamera: (cameraKey: string) => void;
}

export const useThumbnailCamera = (datasetId: string): UseThumbnailCameraResult => {
    const { cameras, isLoading, isEmpty } = useDatasetCameras(datasetId);

    const [cameraKey, setCameraKey] = useLocalStorage<string | null>(`thumbnailCamera:${datasetId}`, null, parseString);

    const camerasLoaded = !isLoading && !isEmpty && cameras.length > 0;
    const isStale = camerasLoaded && cameraKey !== null && !cameras.some(({ key }) => key === cameraKey);

    useEffect(() => {
        if (!isStale) {
            return;
        }

        setCameraKey(null);
    }, [isStale, setCameraKey]);

    const storedCamera = isStale ? null : cameraKey;
    const thumbnailCamera = storedCamera ?? cameras.at(0)?.key;

    return {
        cameras,
        isLoading,
        thumbnailCamera,
        changeThumbnailCamera: setCameraKey,
    };
};
