import { useState } from 'react';

import { ActionButton, Flex, ProgressCircle } from '@geti-ui/ui';

import { CameraView } from '../../cameras/camera-view';
import { useRuntimeSession } from '../runtime-session-provider';

import classes from './camera-cell.module.css';

export const CameraCell = ({ camera_id }: { camera_id: string }) => {
    const { state, statuses, frame } = useRuntimeSession();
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

    return (
        <div className={classes.cell}>
            <CameraView
                key={key}
                source={frame(key)}
                label={`Camera: ${key}`}
                width={camera.width}
                height={camera.height}
                warning={isReconnecting ? 'Camera frozen: no new frames. Reconnecting…' : null}
            />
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
