import { useState } from 'react';

import { ActionButton, Flex, ProgressCircle } from '@geti-ui/ui';
import { IDockviewHeaderActionsProps } from 'dockview-react';

import { CameraAlignmentButton, CameraAlignmentView } from '../../camera-alignment/camera-alignment-view';
import { CameraView } from '../../cameras/camera-view';
import { useOptionalProjectId } from '../../projects/use-project';
import { useRuntimeSession } from '../runtime-session-provider';

import classes from './camera-cell.module.css';

export const CameraCell = ({ camera_id }: { camera_id: string }) => {
    const { state, statuses, frame } = useRuntimeSession();
    const { project_id } = useOptionalProjectId();
    const [showDepth, setShowDepth] = useState(false);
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

    const depthKey = camera.depth_key ?? null;
    const hasColor = camera.has_color ?? true;
    // A depth-only camera always shows its depth; one recording both can switch between them.
    const isDepth = depthKey !== null && (!hasColor || showDepth);
    const key = isDepth && depthKey !== null ? depthKey : camera.key;
    const view = {
        key,
        source: frame(key),
        label: `Camera: ${key}`,
        width: camera.width,
        height: camera.height,
        warning: isReconnecting ? 'Camera frozen: no new frames. Reconnecting…' : null,
    };

    return (
        <div className={classes.cell}>
            {/* The reference over the image, when shown (off after every reload). Its Align button is in the pane's
                header. Depth is aligned to the color image, so the same reference lines up with both. */}
            {project_id === undefined ? (
                <CameraView {...view} />
            ) : (
                <CameraAlignmentView projectId={project_id} camera={camera.key} {...view} />
            )}
            {depthKey !== null && hasColor && (
                <ActionButton
                    UNSAFE_className={classes.streamToggle}
                    aria-label={isDepth ? `Show color of ${camera.key}` : `Show depth of ${camera.key}`}
                    onPress={() => setShowDepth((current) => !current)}
                >
                    {isDepth ? 'Color' : 'Depth'}
                </ActionButton>
            )}
            {isDepth && <span className={classes.streamBadge}>Depth · near red, far blue</span>}
        </div>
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
