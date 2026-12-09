// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { ComponentProps } from 'react';

import { cameraKey } from '../cameras/camera-key';
import { CameraView } from '../cameras/camera-view';
import { AlignmentControls } from './alignment-controls';
import { AlignmentOverlay } from './alignment-overlay';
import { useCameraAlignment } from './alignment-settings';

/**
 * A camera view with the alignment tool: its button in the corner, and the reference over the image when shown.
 * `camera` may be the display name or the backend's key: settings and dataset matching use the key, so both views of
 * one camera share them.
 */
export const CameraAlignmentView = ({
    projectId,
    camera,
    ...view
}: { projectId: string; camera: string } & Omit<ComponentProps<typeof CameraView>, 'overlay' | 'toolbar'>) => {
    const key = cameraKey(camera);
    const alignment = useCameraAlignment(projectId, key);
    const shown = alignment.visible && alignment.settings.reference !== null;
    return (
        <CameraView
            {...view}
            overlay={shown ? <AlignmentOverlay settings={alignment.settings} /> : null}
            toolbar={<AlignmentControls projectId={projectId} camera={camera} cameraKey={key} alignment={alignment} />}
        />
    );
};
