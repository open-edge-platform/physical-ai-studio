import { Flex, ProgressCircle } from '@geti-ui/ui';

import { CameraAlignmentView } from '../../camera-alignment/camera-alignment-view';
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
    // Align button to line the camera up with a reference image (off after every reload).
    return project_id === undefined ? (
        <CameraView {...view} />
    ) : (
        <CameraAlignmentView projectId={project_id} camera={camera.key} {...view} />
    );
};
