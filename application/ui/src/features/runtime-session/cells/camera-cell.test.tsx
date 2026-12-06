import { rs } from '@rstest/core';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { render } from '../../../test-utils/render';
import { CameraCell } from './camera-cell';

let statuses: Record<string, { type: 'status'; component: string; state: string; error?: string | null }> = {};
let overlaysEnabled = false;
let hiddenCameras: Record<string, boolean> = {};
const updateOverlayPrefs = rs.fn((patch: { hiddenCameras?: Record<string, boolean> }) => {
    if (patch.hiddenCameras) hiddenCameras = patch.hiddenCameras;
});

rs.mock('../runtime-session-provider', () => ({
    useRuntimeSession: () => ({
        state: {
            environment: { cameras: [{ camera_id: 'c1', key: 'gripper', width: 640, height: 480 }] },
            model: {
                vision_maps: overlaysEnabled ? { source: 'attention', head: 'auto' } : null,
            },
            control: { type: 'model' },
        },
        statuses,
        attention: {
            value: {
                vision_maps: { gripper: [[0, 1]] },
                modality_shares: { 'camera:gripper': 0.42, state: 0.58 },
            },
            subscribe: () => () => undefined,
        },
        overlayPrefs: { opacity: 0.55, colormap: 'turbo', hiddenCameras },
        updateOverlayPrefs,
        frame: () => ({ subscribe: () => () => undefined }),
    }),
}));

describe('CameraCell', () => {
    beforeEach(() => {
        statuses = {};
        overlaysEnabled = false;
        hiddenCameras = {};
        updateOverlayPrefs.mockClear();
    });

    it('only mounts the overlay and camera share badge when inspection is enabled', async () => {
        const user = userEvent.setup();
        const { rerender } = render(<CameraCell camera_id='c1' />);
        expect(screen.queryByRole('img', { name: 'Vision overlay: gripper' })).not.toBeInTheDocument();

        overlaysEnabled = true;
        rerender(<CameraCell camera_id='c1' />);
        expect(screen.getByRole('img', { name: 'Vision overlay: gripper' })).toBeInTheDocument();
        expect(screen.getByTestId('camera-attention-share-gripper')).toHaveTextContent('42%');

        await user.click(screen.getByRole('button', { name: 'Hide overlay for gripper' }));
        expect(updateOverlayPrefs).toHaveBeenCalledWith({ hiddenCameras: { gripper: true } });

        overlaysEnabled = false;
        rerender(<CameraCell camera_id='c1' />);
        expect(screen.queryByRole('img', { name: 'Vision overlay: gripper' })).not.toBeInTheDocument();
    });

    it('warns that the image is frozen while its camera reconnects', async () => {
        statuses = {
            'environment/gripper': {
                type: 'status',
                component: 'environment/gripper',
                state: 'starting',
                error: 'No frames',
            },
        };
        render(<CameraCell camera_id='c1' />);
        expect(await screen.findByRole('alert')).toHaveTextContent(/frozen/i);
    });

    it('shows no warning while the camera runs', () => {
        statuses = { 'environment/gripper': { type: 'status', component: 'environment/gripper', state: 'running' } };
        render(<CameraCell camera_id='c1' />);
        expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    });

    it('shows no warning while the camera first starts', () => {
        statuses = { 'environment/gripper': { type: 'status', component: 'environment/gripper', state: 'starting' } };
        render(<CameraCell camera_id='c1' />);
        expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    });
});
