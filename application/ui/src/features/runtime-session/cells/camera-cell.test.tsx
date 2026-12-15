import { fireEvent, screen } from '@testing-library/react';

import { render } from '../../../test-utils/render';
import { CameraCell, CameraPaneActions } from './camera-cell';

let statuses: Record<string, { type: 'status'; component: string; state: string; error?: string | null }> = {};
type TestCamera = {
    camera_id: string;
    key: string;
    width: number;
    height: number;
    has_color?: boolean;
    depth_key?: string | null;
};
const gripper: TestCamera = { camera_id: 'c1', key: 'gripper', width: 640, height: 480 };
let cameras: TestCamera[] = [gripper];

beforeEach(() => {
    cameras = [gripper];
});

rs.mock('../runtime-session-provider', () => ({
    useRuntimeSession: () => ({
        state: { environment: { cameras } },
        statuses,
        frame: () => ({ subscribe: () => () => undefined }),
    }),
}));

describe('CameraCell', () => {
    it('warns that the image is frozen while its camera reconnects', async () => {
        statuses = {
            'environment/gripper': {
                type: 'status',
                component: 'environment/gripper',
                state: 'starting',
                error: 'no frames for 2.0s; reconnecting',
            },
        };
        render(<CameraCell camera_id='c1' />);

        expect(await screen.findByRole('alert')).toHaveTextContent(/frozen.*reconnecting/i);
        // The last frame stays visible under the warning.
        expect(screen.getByLabelText('Camera: gripper')).toBeInTheDocument();
    });

    it('shows no warning while the camera runs', async () => {
        statuses = {
            'environment/gripper': { type: 'status', component: 'environment/gripper', state: 'running' },
        };
        render(<CameraCell camera_id='c1' />);

        expect(await screen.findByLabelText('Camera: gripper')).toBeInTheDocument();
        expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    });

    it('shows no warning while the camera first starts', async () => {
        statuses = {
            'environment/gripper': { type: 'status', component: 'environment/gripper', state: 'starting' },
        };
        render(<CameraCell camera_id='c1' />);

        expect(await screen.findByLabelText('Camera: gripper')).toBeInTheDocument();
        expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    });

    it('has no Align button on the image: it is in the pane header', async () => {
        statuses = {
            'environment/gripper': { type: 'status', component: 'environment/gripper', state: 'running' },
        };
        render(<CameraCell camera_id='c1' />, { route: '/projects/p1/run', path: '/projects/:project_id/run' });

        expect(await screen.findByLabelText('Camera: gripper')).toBeInTheDocument();
        expect(screen.queryByRole('button', { name: /Align/ })).not.toBeInTheDocument();
    });

    it('switches a camera recording color and depth between the two', async () => {
        statuses = {};
        cameras = [{ camera_id: 'c1', key: 'top', width: 640, height: 480, has_color: true, depth_key: 'top_depth' }];
        render(<CameraCell camera_id='c1' />);

        expect(await screen.findByLabelText('Camera: top')).toBeInTheDocument();
        fireEvent.click(screen.getByRole('button', { name: 'Show depth of top' }));
        expect(await screen.findByLabelText('Camera: top_depth')).toBeInTheDocument();
        fireEvent.click(screen.getByRole('button', { name: 'Show color of top' }));
        expect(await screen.findByLabelText('Camera: top')).toBeInTheDocument();
    });

    it('shows the depth of a depth-only camera, without a switch', async () => {
        statuses = {};
        cameras = [{ camera_id: 'c1', key: 'top', width: 640, height: 480, has_color: false, depth_key: 'top_depth' }];
        render(<CameraCell camera_id='c1' />);

        expect(await screen.findByLabelText('Camera: top_depth')).toBeInTheDocument();
        expect(screen.queryByRole('button')).not.toBeInTheDocument();
    });
});

describe('CameraPaneActions', () => {
    const pane = (params: Record<string, string>) => ({ params }) as never;

    it("offers Align for the pane's camera inside a project only", async () => {
        const { unmount } = render(<CameraPaneActions activePanel={pane({ camera_id: 'c1' })} />);
        expect(screen.queryByRole('button', { name: 'Align gripper' })).not.toBeInTheDocument();
        unmount();

        render(<CameraPaneActions activePanel={pane({ camera_id: 'c1' })} />, {
            route: '/projects/p1/run',
            path: '/projects/:project_id/run',
        });
        expect(await screen.findByRole('button', { name: 'Align gripper' })).toBeInTheDocument();
    });

    it('offers nothing for a pane without a camera', async () => {
        render(
            <>
                <CameraPaneActions activePanel={pane({ robot_id: 'r1' })} />
                <CameraPaneActions activePanel={undefined} />
                <span>rendered</span>
            </>,
            { route: '/projects/p1/run', path: '/projects/:project_id/run' }
        );
        expect(await screen.findByText('rendered')).toBeInTheDocument();
        expect(screen.queryByRole('button', { name: /Align/ })).not.toBeInTheDocument();
    });
});
