import { rs } from '@rstest/core';
import { fireEvent, screen, waitFor } from '@testing-library/react';

import { render } from '../../../test-utils/render';
import { getEffectiveBindings } from '../../hotkeys/key-combo';
import { InferenceMode } from '../workspace/inference-mode';
import { InferenceSettingsProvider } from '../workspace/inference-settings';
import { HomeButton, TELEOP_CONTROL, TeleopSwitches } from './robot-cell';

const send = rs.fn(async (_command: unknown) => ({ ok: true }));
const setAutoHome = rs.fn();
let session: Record<string, unknown> = {};

const sessionWith = ({
    control,
    autoHome,
    canHome,
    isRecording = false,
}: {
    control: object | null;
    autoHome: boolean;
    canHome: boolean;
    isRecording?: boolean;
}) => ({
    state: { environment: { can_home: canHome }, control, dataset: { is_recording: isRecording } },
    statuses: {},
    send,
    autoHome,
    setAutoHome,
});

rs.mock('../runtime-session-provider', () => ({
    ERROR_TOAST: {},
    failureOf: () => null,
    useRuntimeSession: () => session,
    useSessionJoints: () => [],
}));
// The cell's 3D viewer is not under test.
rs.mock('../../robots/controller/robot-viewer', () => ({
    RobotViewer: () => null,
    UnavailableRobotViewer: () => null,
}));

describe('TeleopSwitches', () => {
    beforeEach(() => {
        send.mockClear();
        setAutoHome.mockClear();
    });

    it('engages with Space but ignores typing, focused buttons and repeated keys', async () => {
        session = sessionWith({ control: null, autoHome: true, canHome: true });
        render(
            <>
                <TeleopSwitches hotkey={getEffectiveBindings()['recording.toggle_teleop']} />
                <textarea />
                <button>Other action</button>
            </>
        );

        await screen.findByText('Spacebar');
        fireEvent.keyDown(screen.getByRole('textbox'), { key: ' ' });
        fireEvent.keyDown(screen.getByRole('button'), { key: ' ' });
        fireEvent.keyDown(window, { key: ' ', repeat: true });
        fireEvent.keyDown(window, { key: ' ' });

        await waitFor(() =>
            expect(send).toHaveBeenCalledWith({ command: 'set_control', control: TELEOP_CONTROL, home: false })
        );
        expect(send).toHaveBeenCalledTimes(1);
    });

    it('uses the configured shortcut and respects Auto-home when disengaging', async () => {
        session = sessionWith({ control: { type: 'teleop' }, autoHome: true, canHome: true });
        render(<TeleopSwitches hotkey='T' />);
        await screen.findByText('T');
        fireEvent.keyDown(window, { key: ' ' });
        fireEvent.keyDown(window, { key: 't' });

        await waitFor(() => expect(send).toHaveBeenCalledWith({ command: 'set_control', control: null, home: true }));
        expect(send).toHaveBeenCalledTimes(1);
    });

    it('does not switch control during recording', async () => {
        session = sessionWith({ control: { type: 'teleop' }, autoHome: true, canHome: true, isRecording: true });
        render(<TeleopSwitches hotkey=' ' />);
        await screen.findByText('Spacebar');
        fireEvent.keyDown(window, { key: ' ' });
        expect(send).not.toHaveBeenCalled();
    });

    it('sends the follower home when teleoperation is switched off with Auto-home on', async () => {
        session = sessionWith({ control: { type: 'teleop' }, autoHome: true, canHome: true });
        render(<TeleopSwitches />);

        fireEvent.click(await screen.findByRole('switch', { name: 'Teleoperate' }));

        await waitFor(() => expect(send).toHaveBeenCalledWith({ command: 'set_control', control: null, home: true }));
    });

    it('holds the follower when teleoperation is switched off with Auto-home off', async () => {
        session = sessionWith({ control: { type: 'teleop' }, autoHome: false, canHome: true });
        render(<TeleopSwitches />);

        fireEvent.click(await screen.findByRole('switch', { name: 'Teleoperate' }));

        await waitFor(() => expect(send).toHaveBeenCalledWith({ command: 'set_control', control: null, home: false }));
    });

    it('holds the follower when Auto-home is switched off, which stops a move home', async () => {
        session = sessionWith({ control: null, autoHome: true, canHome: true });
        render(<TeleopSwitches />);

        fireEvent.click(await screen.findByRole('switch', { name: 'Auto-home' }));

        expect(setAutoHome).toHaveBeenCalledWith(false);
        expect(send).toHaveBeenCalledWith({ command: 'set_control', control: null, home: false });
    });

    it('queues a hold when Auto-home is disabled before the teleop stop is acknowledged', async () => {
        const stop = Promise.withResolvers<{ ok: boolean }>();
        send.mockReturnValueOnce(stop.promise);
        session = sessionWith({ control: { type: 'teleop' }, autoHome: true, canHome: true });
        render(<TeleopSwitches />);
        fireEvent.click(await screen.findByRole('switch', { name: 'Teleoperate' }));
        await waitFor(() => expect(send).toHaveBeenCalledWith({ command: 'set_control', control: null, home: true }));
        fireEvent.click(screen.getByRole('switch', { name: 'Auto-home' }));
        expect(send).toHaveBeenLastCalledWith({ command: 'set_control', control: null, home: false });
        stop.resolve({ ok: true });
    });

    it('does not stop active teleoperation just to change the Auto-home preference', async () => {
        session = sessionWith({ control: { type: 'teleop' }, autoHome: true, canHome: true });
        render(<TeleopSwitches />);
        fireEvent.click(await screen.findByRole('switch', { name: 'Auto-home' }));
        expect(send).not.toHaveBeenCalled();
    });

    it('offers Auto-home only for a follower with a home pose', async () => {
        session = sessionWith({ control: null, autoHome: false, canHome: false });
        render(<TeleopSwitches />);

        expect(await screen.findByRole('switch', { name: 'Teleoperate' })).toBeInTheDocument();
        expect(screen.queryByRole('switch', { name: 'Auto-home' })).not.toBeInTheDocument();
    });
});

describe('HomeButton', () => {
    const renderPanel = () =>
        render(
            <InferenceSettingsProvider>
                <InferenceMode />
            </InferenceSettingsProvider>,
            { route: '/projects/p/inference', path: '/projects/:project_id/inference' }
        );

    beforeEach(() => {
        send.mockClear();
    });

    it('offers manual homing directly below Play in inference mode', async () => {
        session = sessionWith({ control: null, autoHome: false, canHome: true });
        renderPanel();

        const play = await screen.findByRole('button', { name: 'Play' });
        const home = screen.getByRole('button', { name: 'Send To Home Pose' });
        expect(play.nextElementSibling).toBe(home);
        fireEvent.click(home);
        await waitFor(() => expect(send).toHaveBeenCalledWith({ command: 'set_control', control: null, home: true }));
    });

    it('does not offer manual homing while the model is running', async () => {
        session = sessionWith({ control: { type: 'model' }, autoHome: false, canHome: true });
        renderPanel();

        await screen.findByRole('button', { name: 'Stop' });
        expect(screen.queryByRole('button', { name: 'Send To Home Pose' })).not.toBeInTheDocument();
    });

    it('sends the follower home, ending teleoperation', async () => {
        session = sessionWith({ control: { type: 'teleop' }, autoHome: false, canHome: true });
        render(<HomeButton />);

        fireEvent.click(await screen.findByRole('button', { name: 'Send To Home Pose' }));

        await waitFor(() => expect(send).toHaveBeenCalledWith({ command: 'set_control', control: null, home: true }));
    });

    it('is disabled during an episode, which a move home would discard', async () => {
        session = sessionWith({ control: null, autoHome: false, canHome: true, isRecording: true });
        render(<HomeButton />);

        expect(await screen.findByRole('button', { name: 'Send To Home Pose' })).toBeDisabled();
    });

    it('is offered only for a follower with a home pose', () => {
        session = sessionWith({ control: null, autoHome: false, canHome: false });
        const { container } = render(<HomeButton />);

        expect(container).not.toHaveTextContent('Send To Home Pose');
    });
});
