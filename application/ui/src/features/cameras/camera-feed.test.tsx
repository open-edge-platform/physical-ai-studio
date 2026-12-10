// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it, rs } from '@rstest/core';
import { fireEvent, screen, waitFor } from '@testing-library/react';
import { HttpResponse } from 'msw';

import { SchemaProjectCamera } from '../../api/types';
import { http } from '../../api/utils';
import { server } from '../../msw-node-setup';
import { render } from '../../test-utils/render';
import { CameraFeed } from './camera-feed';
import { RETRY_STREAM_MS } from './simulation-camera-stream';

// jsdom has no camera socket: the live feed is a plain canvas.
rs.mock('./websocket-camera', () => ({
    WebsocketCamera: ({ camera }: { camera: SchemaProjectCamera }) => <canvas aria-label={`Camera: ${camera.name}`} />,
}));

const PROJECT_ID = 'project-1';

const simulationCamera = {
    id: 'cam-1',
    name: 'Sim arm wrist',
    driver: 'simulation',
    fingerprint: { robot_id: 'robot-1', camera: 'wrist' },
    hardware_name: 'wrist',
    payload: { robot_id: 'robot-1', camera: 'wrist' },
} satisfies SchemaProjectCamera;

const mockSimulation = (simulation: { running: boolean; http_url?: string }) =>
    server.use(
        http.get('/api/projects/{project_id}/robots/{robot_id}/simulation', () =>
            HttpResponse.json({ owner_name: 'sim', cameras: [], ...simulation })
        )
    );

const renderFeed = () =>
    render(<CameraFeed camera={simulationCamera} />, {
        route: `/projects/${PROJECT_ID}/cameras/cam-1`,
        path: '/projects/:project_id/cameras/:camera_id',
    });

describe('CameraFeed of a simulation camera', () => {
    it("streams through Studio's own address, without a resolution of its own", async () => {
        mockSimulation({ running: true, http_url: 'http://127.0.0.1:50001' });
        renderFeed();

        expect(await screen.findByRole('img', { name: 'Camera: Sim arm wrist' })).toHaveAttribute(
            'src',
            `/api/projects/${PROJECT_ID}/robots/robot-1/simulation/http/cameras/wrist/mjpeg`
        );
        expect(screen.getByText('Simulation camera wrist')).toBeInTheDocument();
        expect(screen.queryByText(/ x .* @ /)).not.toBeInTheDocument();
    });

    it('asks to start the simulation while the stream does not load, and tries it again', async () => {
        mockSimulation({ running: true, http_url: 'http://127.0.0.1:50001' });
        renderFeed();

        fireEvent.error(await screen.findByRole('img', { name: 'Camera: Sim arm wrist' }));

        expect(await screen.findByText('Start the simulation to see this camera.')).toBeInTheDocument();
        await waitFor(
            () =>
                expect(screen.getByRole('img', { name: 'Camera: Sim arm wrist' })).toHaveAttribute(
                    'src',
                    `/api/projects/${PROJECT_ID}/robots/robot-1/simulation/http/cameras/wrist/mjpeg?attempt=1`
                ),
            { timeout: RETRY_STREAM_MS + 2_000 }
        );
        expect(screen.queryByText('Start the simulation to see this camera.')).not.toBeInTheDocument();
    });

    it('asks to start the simulation while it does not run', async () => {
        mockSimulation({ running: false });
        renderFeed();

        expect(await screen.findByText('Start the simulation to see this camera.')).toBeInTheDocument();
        expect(screen.queryByRole('img', { name: 'Camera: Sim arm wrist' })).not.toBeInTheDocument();
    });
});

const usbCamera = {
    id: 'cam-2',
    name: 'overview',
    driver: 'usb_camera',
    fingerprint: { bus: 'usb-0000:00:14.0-1', serial: 'CP1234' },
    hardware_name: 'Orbbec Gemini 305',
    payload: { width: 640, height: 480, fps: 30 },
} satisfies SchemaProjectCamera;

/** The outermost box around `inner` that does not also hold `outside`. */
const boxOf = (inner: HTMLElement, outside: HTMLElement) => {
    let box = inner;
    while (box.parentElement !== null && !box.parentElement.contains(outside)) {
        box = box.parentElement;
    }
    return box;
};

describe('CameraFeed alignment', () => {
    const route = { route: `/projects/${PROJECT_ID}/cameras/cam-2`, path: '/projects/:project_id/cameras/:camera_id' };

    it("puts Align in the header row above the feed, so the feed keeps the page's full width", async () => {
        render(<CameraFeed camera={usbCamera} alignProjectId={PROJECT_ID} />, route);

        const align = await screen.findByRole('button', { name: 'Align overview' });
        const heading = screen.getByRole('heading', { name: 'overview' });
        const feed = boxOf(screen.getByLabelText('Camera: overview'), heading);

        // The button shares a row with the heading, and nothing of it is next to or over the image.
        expect(boxOf(align, feed)).toContainElement(heading);
        expect(feed).not.toContainElement(align);
        expect(align.compareDocumentPosition(feed) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    });

    it('offers no Align without a project, nor for a simulation camera', async () => {
        mockSimulation({ running: true, http_url: 'http://127.0.0.1:50001' });
        const { unmount } = render(<CameraFeed camera={usbCamera} />, route);
        expect(await screen.findByLabelText('Camera: overview')).toBeInTheDocument();
        expect(screen.queryByRole('button', { name: /Align/ })).not.toBeInTheDocument();
        unmount();

        render(<CameraFeed camera={simulationCamera} alignProjectId={PROJECT_ID} />, route);
        expect(await screen.findByRole('img', { name: 'Camera: Sim arm wrist' })).toBeInTheDocument();
        expect(screen.queryByRole('button', { name: /Align/ })).not.toBeInTheDocument();
    });
});
