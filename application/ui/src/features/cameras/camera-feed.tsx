import { ReactNode } from 'react';

import { Flex, Grid, Heading, minmax, Text, View } from '@geti-ui/ui';

import { SchemaProjectCamera } from '../../api/types';
import { CameraAlignmentButton } from '../camera-alignment/camera-alignment-view';
import { formatCameraMode, isSimulationCamera } from './camera-format';
import { formatFingerprint } from './fingerprint';
import { SimulationCameraStream } from './simulation-camera-stream';
import { WebsocketCamera } from './websocket-camera';

const CameraWell = ({
    children,
    width,
    height,
}: {
    children: ReactNode;
    width?: number | null;
    height?: number | null;
}) => {
    const aspectRatio = width && height ? width / height : undefined;

    return (
        <View
            UNSAFE_style={{ aspectRatio, position: 'relative', overflow: 'hidden' }}
            width='100%'
            height='100%'
            minHeight={0}
        >
            <View maxHeight='100%' height='100%' position='relative'>
                {children}
            </View>
        </View>
    );
};

/** The camera's name and details, with `actions` (e.g. Align) on the right of the same row, above the feed. */
const CameraHeading = ({ camera, actions }: { camera: SchemaProjectCamera; actions?: ReactNode }) => {
    const details = (
        <Flex gap='size-100' direction='column'>
            <Heading level={3}>{camera.name}</Heading>
            <Flex gap='size-100'>
                <span style={{ fontSize: '10px', fontWeight: 'bold' }}>
                    <Flex gap='size-150'>
                        {camera.hardware_name && (
                            <span
                                style={{
                                    backgroundColor: 'var(--spectrum-global-color-gray-300)',
                                    padding: '4px',
                                    borderRadius: '2px',
                                }}
                            >
                                {camera.hardware_name}
                            </span>
                        )}
                        <span
                            style={{
                                backgroundColor: 'var(--spectrum-global-color-gray-300)',
                                padding: '4px',
                                borderRadius: '2px',
                            }}
                        >
                            {formatFingerprint(camera.fingerprint)}
                        </span>
                        {formatCameraMode(camera) !== null && (
                            <span
                                style={{
                                    backgroundColor: 'var(--spectrum-global-color-gray-300)',
                                    padding: '4px',
                                    borderRadius: '2px',
                                }}
                            >
                                {formatCameraMode(camera)}
                            </span>
                        )}
                    </Flex>
                </span>
            </Flex>
        </Flex>
    );
    if (actions === undefined) {
        return details;
    }
    return (
        <Flex gap='size-200' justifyContent='space-between' alignItems='start'>
            {details}
            <Flex flexShrink={0}>{actions}</Flex>
        </Flex>
    );
};

export const CameraFeed = ({
    camera,
    empty = false,
    alignProjectId,
}: {
    camera: SchemaProjectCamera;
    empty?: boolean;
    /** Offer the camera alignment overlay, with this project's datasets as references. */
    alignProjectId?: string;
}) => {
    // Only live cameras of this page have an alignment overlay (their feed is a `WebsocketCamera`).
    const align =
        alignProjectId !== undefined && !isSimulationCamera(camera) && camera.fingerprint ? (
            <CameraAlignmentButton projectId={alignProjectId} camera={camera.name} />
        ) : undefined;
    return (
        <Flex direction='column' gap='size-200' height='100%' minHeight={0}>
            {empty === false && camera && <CameraHeading camera={camera} actions={align} />}

            <Grid
                columns={[minmax(0, '1fr')]}
                rows={[minmax(0, '1fr')]}
                gap='size-400'
                width='100%'
                flex={1}
                minHeight={0}
            >
                <CameraWell
                    width={isSimulationCamera(camera) ? undefined : camera.payload.width}
                    height={isSimulationCamera(camera) ? undefined : camera.payload.height}
                >
                    {isSimulationCamera(camera) ? (
                        <SimulationCameraStream key={camera.id} camera={camera} />
                    ) : camera.fingerprint ? (
                        <WebsocketCamera camera={camera} alignProjectId={alignProjectId} />
                    ) : (
                        <Flex width='100%' height='100%' justifyContent='center' alignItems='center'>
                            <Text>Reselect this camera to preview it.</Text>
                        </Flex>
                    )}
                </CameraWell>
            </Grid>
        </Flex>
    );
};
