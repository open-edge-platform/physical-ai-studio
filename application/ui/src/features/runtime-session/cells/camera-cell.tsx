import { Flex, ProgressCircle } from '@geti-ui/ui';
import { IDockviewHeaderActionsProps } from 'dockview-react';

import { CameraAlignmentButton, CameraAlignmentView } from '../../camera-alignment/camera-alignment-view';
import { CameraView } from '../../cameras/camera-view';
import { useOptionalProjectId } from '../../projects/use-project';
import { useRuntimeSession } from '../runtime-session-provider';

export const CameraCell = ({ camera_id }: { camera_id: string }) => {
    const { state, statuses, frame } = useRuntimeSession();
    const { project_id } = useOptionalProjectId();
    const camera = state?.environment?.cameras.find((candidate) => candidate.camera_id === camera_id);
    const status = camera && statuses[`environment/${camera.key}`];
    // A camera reports ``starting`` with a reason only after it stopped sending frames and is reconnecting.
    const isReconnecting = status?.state === 'starting' && Boolean(status.error);

    if (camera === undefined) {
        return (
            <Flex width='100%' height='100%' justifyContent='center' alignItems='center'>
                <ProgressCircle isIndeterminate aria-label='Connecting camera' />
            </Flex>
        );
    }
    const view = {
        source: frame(camera.key),
        label: `Camera: ${camera.key}`,
        width: camera.width,
        height: camera.height,
        warning: isReconnecting ? 'Camera frozen: no new frames. Reconnecting…' : null,
    };
    // The reference over the image, when shown (off after every reload). Its Align button is in the pane's header.
    return project_id === undefined ? (
        <CameraView {...view} />
    ) : (
        <CameraAlignmentView projectId={project_id} camera={camera.key} {...view} />
    );
};

/** The Align button of a camera cell, inside a project: lines the camera up with a reference image. */
const CameraCellAlignButton = ({ camera_id }: { camera_id: string }) => {
    const { state } = useRuntimeSession();
    const { project_id } = useOptionalProjectId();
    const camera = state?.environment?.cameras.find((candidate) => candidate.camera_id === camera_id);
    if (project_id === undefined || camera === undefined) {
        return null;
    }
    return <CameraAlignmentButton projectId={project_id} camera={camera.key} />;
};

/**
 * A dock's header actions (`rightHeaderActionsComponent`): the Align button of the camera shown in the pane, in the
 * header next to its tab, so the camera image keeps the pane's full width.
 */
export const CameraPaneActions = ({ activePanel }: Pick<IDockviewHeaderActionsProps, 'activePanel'>) => {
    const camera_id = (activePanel?.params as { camera_id?: unknown } | undefined)?.camera_id;
    if (typeof camera_id !== 'string') {
        return null;
    }
    return (
        <Flex height='100%' alignItems='center' marginEnd='size-50'>
            <CameraCellAlignButton camera_id={camera_id} />
        </Flex>
    );
};
