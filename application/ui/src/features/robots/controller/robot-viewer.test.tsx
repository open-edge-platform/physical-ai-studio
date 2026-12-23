// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { ReactNode, Suspense } from 'react';

import { describe, expect, it, rs } from '@rstest/core';
import { QueryClientProvider } from '@tanstack/react-query';
import { render as renderWithWrapper, screen, waitFor } from '@testing-library/react';
import { HttpResponse } from 'msw';
import * as THREE from 'three';
import URDFLoader from 'urdf-loader' with { rstest: 'importActual' };
import { URDFJoint, URDFRobot } from 'urdf-loader/src/URDFClasses.js';

import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { createQueryClient } from '../../../query-client/query-client';
import { render } from '../../../test-utils/render';
import { RobotModelsProvider } from '../robot-models-context';
import { RobotViewer } from './robot-viewer';

type Load = (
    manager: THREE.LoadingManager,
    url: string,
    onLoad: (model: unknown) => void,
    onProgress: unknown,
    onError: (error: Error) => void
) => void;

const { load } = rs.hoisted(() => ({ load: rs.fn<Load>() }));

// Exercise the Three objects and React lifecycle without a WebGL context.
rs.mock('@react-three/fiber', () => ({
    Canvas: ({ children }: { children: ReactNode }) => <div data-testid='robot-canvas'>{children}</div>,
}));
rs.mock('@react-three/drei', () => ({ OrbitControls: () => null, PerspectiveCamera: () => null }));
rs.mock('../robot-viewer-scene', () => ({ RobotViewerScene: () => null, useConfigureModelShadows: () => {} }));
rs.mock('urdf-loader', () => ({
    default: class {
        manager: THREE.LoadingManager;
        packages: Record<string, string> = {};

        constructor(manager: THREE.LoadingManager) {
            this.manager = manager;
        }

        load(url: string, onLoad: (model: unknown) => void, onProgress: unknown, onError: (error: Error) => void) {
            load(this.manager, url, onLoad, onProgress, onError);
        }
    },
}));

const ROBOT_TYPE = 'SO101_Follower';
const CATALOG_JOINT = 'actuator';

const mockCatalog = (urdfPath: string | null, targets = [CATALOG_JOINT]) =>
    server.use(
        http.get('/api/robots/catalog', () =>
            HttpResponse.json([
                {
                    type: ROBOT_TYPE,
                    display_name: 'Robot',
                    role: 'follower',
                    urdf_path: urdfPath,
                    package_map: {},
                    joint_map: urdfPath === null ? {} : { 'arm.pos': targets },
                    zero_calibration: null,
                    simulation: null,
                },
            ])
        )
    );

const viewer = (ghostAngles?: Record<string, number>) => (
    <RobotModelsProvider>
        <RobotViewer
            robot={{ type: ROBOT_TYPE, payload: { connection_string: '', serial_number: '', unit: 'normalized' } }}
            ghostAngles={ghostAngles}
        />
    </RobotModelsProvider>
);
const renderViewer = () => render(viewer());

describe('RobotViewer', () => {
    beforeEach(() => {
        load.mockReset();
    });

    it('says the robot has no 3D model when its type has no URDF, without loading one', async () => {
        mockCatalog(null);

        renderViewer();

        expect(await screen.findByRole('status')).toHaveTextContent('No 3D model for this robot');
        expect(screen.queryByText('Loading robot model...')).not.toBeInTheDocument();
        expect(load).not.toHaveBeenCalled();
    });

    it('says the robot has no 3D model when its URDF fails to load', async () => {
        mockCatalog(`/api/robots/catalog/${ROBOT_TYPE}/urdf`);
        load.mockImplementation((manager, url, _onLoad, _onProgress, onError) => {
            manager.itemStart(url);
            onError(new Error(`URDFLoader: Failed to load url '${url}' with error code 404 : Not Found.`));
            manager.itemError(url);
            manager.itemEnd(url);
        });

        renderViewer();

        const alert = await screen.findByRole('alert');
        expect(alert).toHaveTextContent('No 3D model for this robot');
        expect(alert).toHaveTextContent('error code 404');
        expect(screen.queryByText('Loading robot model...')).not.toBeInTheDocument();
        expect(load).toHaveBeenCalledWith(
            expect.anything(),
            `/api/robots/catalog/${ROBOT_TYPE}/urdf`,
            expect.anything(),
            undefined,
            expect.anything()
        );
    });

    it('shows the model once its URDF and meshes have loaded', async () => {
        mockCatalog(`/api/robots/catalog/${ROBOT_TYPE}/urdf`);
        let finish = () => {};
        load.mockImplementation((manager, url, onLoad) => {
            manager.itemStart(url);
            onLoad(Object.assign(new THREE.Group(), { joints: {} }));
            finish = () => manager.itemEnd(url);
        });

        renderViewer();

        expect(await screen.findByText('Loading robot model...')).toBeInTheDocument();
        finish();
        await waitFor(() => expect(screen.queryByText('Loading robot model...')).not.toBeInTheDocument());
        expect(screen.getByTestId('robot-canvas')).toBeInTheDocument();
        expect(screen.queryByText('No 3D model for this robot')).not.toBeInTheDocument();
        expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    });

    it.each([
        { mapping: 'only the motor', targets: [CATALOG_JOINT], valid: true },
        { mapping: 'a mimic joint', targets: [CATALOG_JOINT, 'left_finger'], valid: false },
        { mapping: 'a duplicate motor', targets: [CATALOG_JOINT, CATALOG_JOINT], valid: false },
        { mapping: 'an unknown joint', targets: [CATALOG_JOINT, 'missing'], valid: false },
    ])('only drives a cloned mimic chain for a valid mapping: $mapping', async ({ targets, valid }) => {
        mockCatalog(`/api/robots/catalog/${ROBOT_TYPE}/urdf`, targets);
        // Both fingers are kinematic siblings of the motor, but the right finger mimics it transitively.
        const model = new URDFLoader().parse(`
            <robot name="gripper">
                <link name="base" />
                ${[CATALOG_JOINT, 'left_finger', 'right_finger']
                    .map(
                        (name) => `
                        <link name="${name}_link">
                            <visual><geometry><box size="1 1 1" /></geometry></visual>
                        </link>
                        <joint name="${name}" type="${name === CATALOG_JOINT ? 'revolute' : 'prismatic'}">
                            <parent link="base" />
                            <child link="${name}_link" />
                            <limit lower="-1" upper="1" />
                            ${name === 'left_finger' ? `<mimic joint="${CATALOG_JOINT}" multiplier="0.5" />` : ''}
                            ${name === 'right_finger' ? '<mimic joint="left_finger" multiplier="-1" offset="0.1" />' : ''}
                        </joint>`
                    )
                    .join('')}
            </robot>`);
        model.setJointValue(CATALOG_JOINT, -0.5);
        const clone = rs.spyOn(model, 'clone');
        load.mockImplementation((manager, url, onLoad) => {
            manager.itemStart(url);
            onLoad(model);
            manager.itemEnd(url);
        });

        const { container } = render(viewer({ 'arm.pos': 75 }));
        await waitFor(() => expect(container.querySelector('primitive')).not.toBeNull());
        expect(container.querySelectorAll('primitive')).toHaveLength(valid ? 2 : 1);
        if (!valid) {
            expect(clone).not.toHaveBeenCalled();
            return;
        }

        const ghost = clone.mock.results[0].value as URDFRobot;
        expect(ghost.joints[CATALOG_JOINT].angle).toBeCloseTo(0.75);
        expect(ghost.joints.left_finger.angle).toBeCloseTo(0.375);
        expect(ghost.joints.right_finger.angle).toBeCloseTo(-0.275);
        expect(ghost.joints.left_finger.getObjectByProperty('isMesh', true)?.visible).toBe(true);
        expect(ghost.joints.right_finger.getObjectByProperty('isMesh', true)?.visible).toBe(true);
        expect(model.joints[CATALOG_JOINT].angle).toBeCloseTo(-0.5);
        expect(model.joints.left_finger.angle).toBeCloseTo(-0.25);
        expect(model.joints.right_finger.angle).toBeCloseTo(0.35);
    });

    it.each(['fixed', 'revolute'] as const)('only overlays a complete pose with a %s base joint', async (baseType) => {
        mockCatalog(`/api/robots/catalog/${ROBOT_TYPE}/urdf`);
        const model = new URDFRobot();
        model.links = {};
        const joint = new URDFJoint();
        joint.name = joint.urdfName = CATALOG_JOINT;
        joint.jointType = 'revolute';
        joint.limit.lower = -1;
        joint.limit.upper = 1;
        const base = new URDFJoint();
        base.name = base.urdfName = 'base';
        base.jointType = baseType;
        base.add(new THREE.Mesh(), joint);
        model.joints = { [base.name]: base, [joint.name]: joint };
        joint.add(new THREE.Mesh());
        model.add(base);
        model.setJointValue(joint.name, -0.5);
        const clone = rs.spyOn(model, 'clone');
        load.mockImplementation((manager, url, onLoad) => {
            manager.itemStart(url);
            onLoad(model);
            manager.itemEnd(url);
        });

        const client = createQueryClient();
        const { container, rerender } = renderWithWrapper(viewer({ 'arm.pos': 75 }), {
            wrapper: ({ children }) => (
                <QueryClientProvider client={client}>
                    <Suspense>{children}</Suspense>
                </QueryClientProvider>
            ),
        });
        await waitFor(() => expect(container.querySelector('primitive')).not.toBeNull());
        if (baseType !== 'fixed') {
            expect(clone).not.toHaveBeenCalled();
            expect(container.querySelectorAll('primitive')).toHaveLength(1);
            return;
        }
        expect(clone).toHaveBeenCalled();
        const ghost = clone.mock.results[0].value as URDFRobot;
        expect(ghost.joints[joint.name].angle).toBeCloseTo(0.75);
        expect(joint.angle).toBeCloseTo(-0.5);
        const movingMesh = ghost.joints[joint.name].children[0] as THREE.Mesh;
        expect(movingMesh.material).toMatchObject({ transparent: true, depthWrite: false });
        expect((movingMesh.material as THREE.MeshBasicMaterial).color.getHexString()).toBe('38bdf8');
        expect(ghost.joints.base.children[0].visible).toBe(false);
        expect(container.querySelectorAll('primitive')).toHaveLength(2);

        const dispose = rs.spyOn(movingMesh.material as THREE.Material, 'dispose');
        const measuredMesh = joint.children[0] as THREE.Mesh;
        const disposeMeasured = rs.spyOn(measuredMesh.material as THREE.Material, 'dispose');
        const disposeGeometry = rs.spyOn(movingMesh.geometry, 'dispose');
        rerender(viewer({ 'unmapped.pos': 75 }));
        expect(container.querySelectorAll('primitive')).toHaveLength(1);
        expect(dispose).toHaveBeenCalledOnce();
        expect(disposeMeasured).not.toHaveBeenCalled();
        expect(disposeGeometry).not.toHaveBeenCalled();
    });
});
