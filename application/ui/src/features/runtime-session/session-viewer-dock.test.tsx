// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useSyncExternalStore } from 'react';

import { describe, expect, it, rs } from '@rstest/core';
import { act, screen, waitFor } from '@testing-library/react';
import type { DockviewApi, IDockviewReactProps } from 'dockview-react';
import * as actualDockview from 'dockview-react' with { rstest: 'importActual' };

import { render } from '../../test-utils/render';
import { SessionViewer } from './session-viewer';

const PROJECT_ID = 'project-1';

interface CameraPanel {
    promise: Promise<void>;
    resolve: () => void;
    settled: boolean;
}

const cameraPanels = new Map<string, CameraPanel>();

function TestCameraCell({ camera_id }: { camera_id: string }) {
    const panel = cameraPanels.get(camera_id);
    if (panel && !panel.settled) {
        throw panel.promise;
    }
    return <div>Camera {camera_id}</div>;
}

rs.mock('./cells/camera-cell', () => ({
    CameraCell: TestCameraCell,
    CameraPaneActions: () => null,
}));

rs.mock('./cells/robot-cell', () => ({
    RobotCell: ({ follower_id }: { follower_id: string }) => <div>Follower {follower_id}</div>,
}));

rs.mock('./workspace/part-controls', () => ({
    usePartControls: () => ({ pendingParts: new Set(), act: rs.fn(), loadEnvironmentDraft: rs.fn() }),
}));

rs.mock('../simulation/robot-simulation', () => ({
    useRobotSimulationLaunch: () => null,
}));

const environment = (cameraIds: string[]) => ({
    environment_id: null,
    robot_id: 'robot-1',
    leader_id: null,
    cameras: cameraIds.map((camera_id) => ({
        camera_id,
        name: camera_id,
        width: 640,
        height: 480,
    })),
});

let currentEnvironment = environment(['camera-1', 'camera-2']);
const listeners = new Set<() => void>();
const updateEnvironment = (next: ReturnType<typeof environment>) => {
    currentEnvironment = next;
    listeners.forEach((listener) => listener());
};
const useEnvironment = () =>
    useSyncExternalStore(
        (listener) => {
            listeners.add(listener);
            return () => listeners.delete(listener);
        },
        () => currentEnvironment
    );

rs.mock('./runtime-session-provider', () => ({
    failureOf: () => null,
    useRuntimeSession: () => ({
        state: { environment: useEnvironment(), dataset: null, model: null },
        statuses: {},
        environmentLoad: null,
        loading: null,
        error: null,
        send: rs.fn(),
        retry: rs.fn(),
    }),
}));

let dockApi: DockviewApi | undefined;
let readyCount = 0;
rs.mock('dockview-react', () => ({
    ...actualDockview,
    DockviewReact: (props: IDockviewReactProps) => (
        <actualDockview.DockviewReact
            {...props}
            onReady={(event) => {
                readyCount += 1;
                dockApi = event.api;
                props.onReady(event);
            }}
        />
    ),
}));

const panelIds = (api: DockviewApi) => api.panels.map((panel) => panel.id).sort();

describe('SessionViewer dock loading', () => {
    it('keeps the dock, arrangement, and closed panels while a new camera cell suspends', async () => {
        let resolveNewCamera = () => {};
        cameraPanels.set('camera-3', {
            promise: new Promise<void>((resolve) => {
                resolveNewCamera = resolve;
            }),
            resolve: () => resolveNewCamera(),
            settled: false,
        });
        render(<SessionViewer cancelHref='/' />, {
            route: `/projects/${PROJECT_ID}/record`,
            path: '/projects/:project_id/record',
        });
        await waitFor(() => expect(dockApi).toBeDefined());
        await screen.findByText('Camera camera-1');
        const api = dockApi;
        if (!api) {
            throw new Error('The dock did not become ready');
        }

        const closed = api.panels.find((panel) => panel.id === 'camera-2');
        if (!closed) {
            throw new Error('camera-2 was not added');
        }
        act(() => api.removePanel(closed));
        expect(panelIds(api)).toEqual(['camera-1', 'robot-1']);

        act(() => updateEnvironment(environment(['camera-1', 'camera-2', 'camera-3'])));

        await waitFor(() => expect(panelIds(api)).toEqual(['camera-1', 'camera-3', 'robot-1']));
        expect(screen.queryByText('Camera camera-3')).not.toBeInTheDocument();
        expect(dockApi).toBe(api);
        expect(readyCount).toBe(1);
        expect(screen.getByText('Camera camera-1')).toBeInTheDocument();
        let root = api.toJSON().grid.root as {
            data: Array<{ type: string; data: { views?: string[] } | Array<{ data: { views: string[] } }> }>;
        };
        const cameraColumn = root.data[0].data as Array<{ data: { views: string[] } }>;
        expect(root.data[0].type).toBe('branch');
        expect(cameraColumn.map((leaf) => leaf.data.views)).toEqual([['camera-1'], ['camera-3']]);
        expect(root.data[1]).toMatchObject({ type: 'leaf', data: { views: ['robot-1'] } });

        const newCamera = cameraPanels.get('camera-3');
        if (!newCamera) {
            throw new Error('camera-3 does not have a pending cell');
        }
        await act(async () => {
            newCamera.settled = true;
            newCamera.resolve();
            await newCamera.promise;
        });
        await screen.findByText('Camera camera-3');
        expect(dockApi).toBe(api);
        expect(readyCount).toBe(1);

        act(() => updateEnvironment(environment(['camera-1', 'camera-2', 'camera-3'])));
        await waitFor(() => expect(screen.queryByText('Camera camera-2')).not.toBeInTheDocument());
        expect(dockApi).toBe(api);
        expect(panelIds(api)).toEqual(['camera-1', 'camera-3', 'robot-1']);
        root = api.toJSON().grid.root as typeof root;
        expect(root.data[0].type).toBe('branch');
        expect(root.data[1]).toMatchObject({ type: 'leaf', data: { views: ['robot-1'] } });
    });
});
