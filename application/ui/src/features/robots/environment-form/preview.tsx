import { Suspense, useEffect, useMemo, useRef } from 'react';

import { Content, Flex, Heading, IllustratedMessage, Loading, Text, View } from '@geti-ui/ui';
import { IDockviewPanelProps } from 'dockview';
import { DockviewReact, DockviewReadyEvent, IDockviewReactProps } from 'dockview-react';

import { $api } from '../../../api/client';
import { SchemaEnvironmentDraft } from '../../../api/openapi-spec';
import { physicalAiTheme } from '../../dockview';
import { createDockPanelSync, DockPanelSpec } from '../../dockview/layout';
import { useProjectId } from '../../projects/use-project';
import { CameraCell, CameraPaneActions } from '../../runtime-session/cells/camera-cell';
import { RobotCell } from '../../runtime-session/cells/robot-cell';
import { RuntimeSessionProvider } from '../../runtime-session/runtime-session-provider';
import { ReactComponent as RobotIllustration } from './../../../assets/illustrations/INTEL_08_NO-TESTS.svg';
import { EnvironmentForm, EnvironmentFormState, useEnvironmentForm } from './provider';

const EmptyPreview = () => {
    return (
        <IllustratedMessage>
            <RobotIllustration />

            <Flex direction='column' gap='size-200'>
                <Content>
                    <Text>
                        Choose the robots and cameras you&apos; like to add using the form on the left. After connecting
                        the robots and cameras, the preview will appear here.
                    </Text>
                </Content>
                <Heading>Setup your new environment</Heading>
            </Flex>
        </IllustratedMessage>
    );
};

const components = {
    follower: (
        props: IDockviewPanelProps<{
            title: string;
            follower_id: string;
            leader_id: string | undefined;
            camera_ids: string[];
        }>
    ) => {
        return (
            <Suspense fallback={<Loading mode='inline' />}>
                <RobotCell follower_id={props.params.follower_id} />
            </Suspense>
        );
    },
    camera: (props: IDockviewPanelProps<{ camera_id: string }>) => {
        return (
            <Suspense fallback={<Loading mode='inline' />}>
                <CameraCell camera_id={props.params.camera_id} />
            </Suspense>
        );
    },
    default: (props: IDockviewPanelProps<{ title: string }>) => {
        return <div style={{ padding: '20px', color: 'white' }}>{props.params.title}</div>;
    },
} satisfies IDockviewReactProps['components'];

const toPanelSpecs = (
    environment: EnvironmentFormState,
    cameraNameMap: Record<string, string>,
    cameraIds: string[]
): DockPanelSpec[] | null => {
    if (environment === null) {
        return null;
    }

    return [
        ...environment.cameras.map(({ camera_id }) => ({
            id: camera_id,
            title: cameraNameMap[camera_id] ?? camera_id,
            component: 'camera',
            params: {
                title: cameraNameMap[camera_id] ?? camera_id,
                camera_id,
            },
            column: 'camera' as const,
        })),
        ...environment.robots.map((robot) => {
            const teleoperator_id = robot.teleoperator.type === 'robot' ? robot.teleoperator.robot_id : undefined;
            return {
                id: robot.robot_id,
                params: {
                    title: 'Follower',
                    follower_id: robot.robot_id,
                    leader_id: teleoperator_id,
                    camera_ids: cameraIds,
                },
                title: 'Follower',
                component: 'follower',
                column: 'follower' as const,
            };
        }),
    ];
};

const ActualPreview = () => {
    const environment = useEnvironmentForm();
    const { project_id } = useProjectId();
    const dock = useRef<ReturnType<typeof createDockPanelSync> | null>(null);

    const camerasQuery = $api.useSuspenseQuery('get', '/api/projects/{project_id}/cameras', {
        params: { path: { project_id } },
    });

    const cameraNameMap: Record<string, string> = useMemo(() => {
        const map: Record<string, string> = {};
        for (const camera of camerasQuery.data) {
            if (camera.id == undefined) {
                continue;
            }
            map[camera.id] = camera.name;
        }
        return map;
    }, [camerasQuery.data]);

    const cameraIds = useMemo(() => environment.cameras.map(({ camera_id }) => camera_id), [environment.cameras]);

    const onReady = (event: DockviewReadyEvent): void => {
        dock.current?.dispose();
        dock.current = createDockPanelSync(event.api);
        const specs = toPanelSpecs(environment, cameraNameMap, cameraIds);
        if (specs) {
            dock.current.sync(specs);
        }
    };

    useEffect(() => {
        const specs = toPanelSpecs(environment, cameraNameMap, cameraIds);
        if (dock.current && specs) {
            dock.current.sync(specs);
        }
    }, [environment, cameraNameMap, cameraIds]);

    useEffect(() => () => dock.current?.dispose(), []);

    return (
        <DockviewReact
            onReady={onReady}
            components={components}
            rightHeaderActionsComponent={CameraPaneActions}
            theme={physicalAiTheme}
        />
    );
};

/** What the session loads: the form's devices, saved or not. A fixed name, so typing one does not reconnect. */
const toDraft = (environment: EnvironmentForm): SchemaEnvironmentDraft => ({
    name: 'Environment preview',
    robots: environment.robots.map((robot) => ({
        robot_id: robot.robot_id,
        tele_operator: robot.teleoperator,
    })),
    cameras: environment.cameras.map(({ camera_id }) => ({ camera_id })),
});

const CenteredLoading = () => {
    return (
        <Flex width='100%' height='100%' alignItems={'center'} justifyContent={'center'}>
            <Loading mode='inline' />
        </Flex>
    );
};

export const Preview = () => {
    const environment = useEnvironmentForm();
    const { project_id } = useProjectId();

    const hasRobots = environment.robots.length > 0;
    const hasCameras = environment.cameras.length > 0;

    if (hasRobots || hasCameras) {
        return (
            <View height='100%'>
                <RuntimeSessionProvider project_id={project_id} environment={toDraft(environment)}>
                    <Suspense fallback={<CenteredLoading />}>
                        <ActualPreview />
                    </Suspense>
                </RuntimeSessionProvider>
            </View>
        );
    }

    return (
        <View padding={'size-400'} height='100%'>
            <View
                backgroundColor={'gray-200'}
                height={'100%'}
                maxHeight='100vh'
                padding={'size-200'}
                UNSAFE_style={{
                    borderRadius: 'var(--spectrum-alias-border-radius-regular)',
                    borderColor: 'var(--spectrum-global-color-gray-700)',
                    borderWidth: '1px',
                    borderStyle: 'dashed',
                }}
                position={'relative'}
            >
                <EmptyPreview />
            </View>
        </View>
    );
};
