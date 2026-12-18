import { useEffect, useReducer } from 'react';

import { beforeEach, rs } from '@rstest/core';
import { act, fireEvent, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { render } from '../../../test-utils/render';
import { PartsPanel } from './parts-panel';

const statuses = {
    environment: { type: 'status', component: 'environment', state: 'running' },
    'environment/follower': { type: 'status', component: 'environment/follower', state: 'running' },
    'environment/leader': { type: 'status', component: 'environment/leader', state: 'failed', error: 'Unplugged' },
};

let environmentError: string | null;
let pendingParts: Set<string>;
const bench = { name: 'Bench', cameras: [] };
let environment: typeof bench | null;
const dataset = { is_recording: false, name: 'test' };
rs.mock('../runtime-session-provider', () => ({
    failureOf: (_statuses: unknown, component: string) => (component === 'environment' ? environmentError : null),
    useRuntimeSession: () => ({ state: { environment, dataset }, statuses }),
}));
const actOnPart = rs.fn();
rs.mock('./part-controls', () => ({
    usePartControls: () => ({ pendingParts, act: actOnPart }),
}));

describe('PartsPanel', () => {
    beforeEach(() => {
        actOnPart.mockClear();
        environmentError = null;
        pendingParts = new Set();
        environment = bench;
        dataset.is_recording = false;
        statuses['environment/leader'].state = 'failed';
    });

    it('offers reload when only the environment fails', () => {
        statuses['environment/leader'].state = 'running';
        environmentError = 'Environment failed';
        render(<PartsPanel />);

        expect(screen.getByRole('button', { name: 'Reload environment' })).toBeInTheDocument();
    });

    it('hides the recovery action while the environment is pending', () => {
        pendingParts.add('environment');
        render(<PartsPanel />);

        expect(screen.queryByRole('button', { name: 'Reload environment' })).not.toBeInTheDocument();
        expect(screen.queryByRole('button', { name: 'Environment actions' })).not.toBeInTheDocument();
    });

    it('offers keyboard activation of the recovery button when a device fails', async () => {
        const user = userEvent.setup();
        render(<PartsPanel />);

        await user.tab(); // Show devices
        await user.tab(); // Environment actions
        await user.tab();
        expect(screen.getByRole('button', { name: 'Reload environment' })).toHaveFocus();
        await user.keyboard('{Enter}');

        expect(actOnPart).toHaveBeenCalledExactlyOnceWith('environment', 'reload');
    });

    it('keeps reload in the menu without a recovery button when the environment is healthy', async () => {
        statuses['environment/leader'].state = 'running';
        const user = userEvent.setup();
        render(<PartsPanel />);

        expect(screen.queryByRole('button', { name: 'Reload environment' })).not.toBeInTheDocument();
        await user.tab(); // Show devices
        await user.tab();
        expect(screen.getByRole('button', { name: 'Environment actions' })).toHaveFocus();
        await user.keyboard('{ArrowDown}');
        expect(await screen.findByRole('menuitem', { name: 'Reload' })).toHaveFocus();
        await user.keyboard('{Enter}');
        expect(actOnPart).toHaveBeenCalledExactlyOnceWith('environment', 'reload');
    });

    it('offers Load instead of Reload for an unloaded environment', async () => {
        environment = null;
        const user = userEvent.setup();
        render(<PartsPanel />);

        expect(screen.queryByRole('button', { name: 'Reload environment' })).not.toBeInTheDocument();
        await user.click(screen.getByRole('button', { name: 'Environment actions' }));
        expect(await screen.findByRole('menuitem', { name: 'Load…' })).toBeInTheDocument();
        expect(screen.queryByRole('menuitem', { name: 'Reload' })).not.toBeInTheDocument();
    });

    it('removes both reload actions when recording starts with the menu open', async () => {
        let refresh: () => void;
        const Panel = () => {
            const [, rerender] = useReducer((version: number) => version + 1, 0);
            useEffect(() => {
                refresh = rerender;
            }, []);
            return <PartsPanel />;
        };
        const user = userEvent.setup();
        render(<Panel />);
        expect(screen.getByRole('button', { name: 'Reload environment' })).toBeInTheDocument();
        await user.click(screen.getByRole('button', { name: 'Environment actions' }));
        expect(await screen.findByRole('menuitem', { name: 'Reload' })).toBeInTheDocument();

        dataset.is_recording = true;
        act(() => refresh());
        expect(screen.queryByRole('menuitem', { name: 'Reload' })).not.toBeInTheDocument();
        expect(screen.getByRole('menuitem', { name: 'Swap…' })).toBeInTheDocument();
        await user.keyboard('{Escape}');
        expect(screen.queryByRole('button', { name: 'Reload environment' })).not.toBeInTheDocument();

        dataset.is_recording = false;
        act(() => refresh());
        expect(screen.getByRole('button', { name: 'Reload environment' })).toBeInTheDocument();
    });

    it('groups the devices under the environment, and expands to show which failed and why', async () => {
        render(<PartsPanel />);

        expect(await screen.findByText(/1 device failed/)).toBeInTheDocument();
        expect(screen.queryByText('Leader')).not.toBeInTheDocument();
        expect(screen.queryByText('Unplugged')).not.toBeInTheDocument();

        fireEvent.click(screen.getByRole('button', { name: 'Show devices' }));

        expect(screen.getByText('Follower')).toBeInTheDocument();
        expect(screen.getByText('Leader')).toBeInTheDocument();
        expect(screen.getByText('Unplugged')).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Hide devices' })).toHaveAttribute('aria-expanded', 'true');
    });
});
