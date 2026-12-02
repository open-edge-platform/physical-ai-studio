// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { ComponentProps } from 'react';

import { cameraKey } from '../cameras/camera-key';
import { CameraView } from '../cameras/camera-view';
import { AlignmentControls } from './alignment-controls';
import { AlignmentOverlay } from './alignment-overlay';
import { useCameraAlignment } from './alignment-settings';

/**
 * The Align button of a camera, for the header above its view (not on the view, so the image keeps its full size).
 * `camera` may be the display name or the backend's key: settings and dataset matching use the key, so every view
 * and button of one camera share them.
 */
export const CameraAlignmentButton = ({ projectId, camera }: { projectId: string; camera: string }) => {
    const key = cameraKey(camera);
    const alignment = useCameraAlignment(projectId, key);
    return <AlignmentControls projectId={projectId} camera={camera} cameraKey={key} alignment={alignment} />;
};

/** A camera view with the alignment reference over the image when shown. Its button is `CameraAlignmentButton`. */
export const CameraAlignmentView = ({
    projectId,
    camera,
    overlay,
    ...view
}: { projectId: string; camera: string } & ComponentProps<typeof CameraView>) => {
    const alignment = useCameraAlignment(projectId, cameraKey(camera));
    const alignmentOverlay =
        alignment.visible && alignment.settings.reference !== null ? (
            <AlignmentOverlay settings={alignment.settings} />
        ) : null;
    const combinedOverlay =
        alignmentOverlay && overlay ? (
            <>
                {alignmentOverlay}
                {overlay}
            </>
        ) : (
            (alignmentOverlay ?? overlay ?? null)
        );
    return <CameraView {...view} overlay={combinedOverlay} />;
};
