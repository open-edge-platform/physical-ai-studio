import { useEffect, useRef, useSyncExternalStore } from 'react';

import { ActionButton, Flex, ProgressCircle } from '@geti-ui/ui';
import { Invisible, Visible } from '@geti-ui/ui/icons';
import { IDockviewHeaderActionsProps } from 'dockview-react';

import { CameraAlignmentButton, CameraAlignmentView } from '../../camera-alignment/camera-alignment-view';
import { CameraView } from '../../cameras/camera-view';
import { useOptionalProjectId } from '../../projects/use-project';
import { paintHeatmap } from '../attention-colormap';
import { useRuntimeSession } from '../runtime-session-provider';

const CameraHeatmap = ({ cameraKey }: { cameraKey: string }) => {
    const { attention, overlayPrefs, updateOverlayPrefs } = useRuntimeSession();
    const snapshot = useSyncExternalStore(
        (onChange) => attention.subscribe(onChange),
        () => attention.value
    );
    const grid = snapshot?.vision_maps?.[cameraKey];
    const share = snapshot?.modality_shares?.[`camera:${cameraKey}`];
    const isHidden = Boolean(overlayPrefs.hiddenCameras[cameraKey]);
    const canvas = useRef<HTMLCanvasElement>(null);

    useEffect(() => {
        if (!canvas.current || !grid?.[0]?.length || isHidden) return;
        paintHeatmap(canvas.current, grid, overlayPrefs.colormap, overlayPrefs.opacity);
    }, [grid, isHidden, overlayPrefs.colormap, overlayPrefs.opacity]);

    const toggleHidden = () => {
        updateOverlayPrefs({
            hiddenCameras: { ...overlayPrefs.hiddenCameras, [cameraKey]: !isHidden },
        });
    };

    return (
        <>
            {!isHidden && grid?.[0]?.length ? (
                <canvas
                    ref={canvas}
                    width={grid[0].length}
                    height={grid.length}
                    style={{ width: '100%', height: '100%', display: 'block' }}
                    role='img'
                    aria-label={`Vision overlay: ${cameraKey}`}
                />
            ) : null}
            <div
                style={{
                    position: 'absolute',
                    top: 6,
                    right: 6,
                    display: 'flex',
                    alignItems: 'center',
                    gap: 4,
                    pointerEvents: 'auto',
                }}
            >
                {share !== undefined && (
                    <span
                        data-testid={`camera-attention-share-${cameraKey}`}
                        style={{
                            background: 'rgba(15, 17, 23, 0.78)',
                            color: '#eef1f7',
                            fontSize: 12,
                            fontWeight: 600,
                            padding: '2px 7px',
                            borderRadius: 999,
                            border: '1px solid rgba(255,255,255,0.16)',
                        }}
                    >
                        {Math.round(share * 100)}%
                    </span>
                )}
                <ActionButton
                    isQuiet
                    aria-label={isHidden ? `Show overlay for ${cameraKey}` : `Hide overlay for ${cameraKey}`}
                    onPress={toggleHidden}
                    UNSAFE_style={{
                        background: 'rgba(15, 17, 23, 0.72)',
                        color: '#eef1f7',
                        minWidth: 26,
                        height: 26,
                        borderRadius: 6,
                    }}
                >
                    {isHidden ? <Invisible /> : <Visible />}
                </ActionButton>
            </div>
        </>
    );
};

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
    const showOverlay = state?.model?.vision_maps != null;
    const view = {
        source: frame(camera.key),
        label: `Camera: ${camera.key}`,
        width: camera.width,
        height: camera.height,
        overlay: showOverlay ? <CameraHeatmap cameraKey={camera.key} /> : null,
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
