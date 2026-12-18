import { toast } from '@geti-ui/ui';
import { afterEach, describe, expect, it, rs } from '@rstest/core';
import { act, screen } from '@testing-library/react';
import useWebSocket from 'react-use-websocket';

import { render } from '../../test-utils/render';
import { ERROR_TOAST, RuntimeSessionProvider, useRuntimeSession } from './runtime-session-provider';

rs.mock('react-use-websocket', () => ({
    default: rs.fn(() => ({ sendJsonMessage: rs.fn() })),
}));

afterEach(() => {
    rs.restoreAllMocks();
    rs.clearAllMocks();
});

const SessionStatus = () => {
    const { state, error } = useRuntimeSession();
    return <div>{error ? 'Connection error' : (state?.environment?.settings_notice ?? 'Ready')}</div>;
};

it('reports a failed hand opening without hiding the controls during homing', async () => {
    const notify = rs.spyOn(toast, 'negative').mockReturnValue(rs.fn());
    render(
        <RuntimeSessionProvider project_id='project' environment={null}>
            <SessionStatus />
        </RuntimeSessionProvider>
    );
    await screen.findByText('Ready');
    const onMessage = rs.mocked(useWebSocket).mock.calls.at(-1)?.[1]?.onMessage;
    const message = { type: 'error', error_code: 'home_gripper_failed', message: 'Hand blocked', session_alive: true };
    act(() => onMessage?.(new MessageEvent('message', { data: JSON.stringify(message) })));
    expect(notify).toHaveBeenCalledWith(message.message, ERROR_TOAST);
    expect(screen.getByText('Ready')).toBeInTheDocument();
});

it.each(['robot_settings_invalid', 'environment_load_required', 'environment_reload_required'])(
    'keeps the viewer connected for %s and clears the notice with the next resolved state',
    async (error_code) => {
        render(
            <RuntimeSessionProvider project_id='project' environment={null}>
                <SessionStatus />
            </RuntimeSessionProvider>
        );
        await screen.findByText('Ready');
        const onMessage = rs.mocked(useWebSocket).mock.calls.at(-1)?.[1]?.onMessage;
        const receive = (message: object) =>
            act(() => onMessage?.(new MessageEvent('message', { data: JSON.stringify(message) })));
        const error = { type: 'error', component: 'environment', error_code, message: 'Check settings' };
        receive({ ...error, session_alive: true });
        receive({ type: 'state', data: { environment: { settings_notice: error.message } } });
        expect(screen.getByText(error.message)).toBeInTheDocument();
        receive({ type: 'state', data: { environment: { settings_notice: null } } });
        expect(screen.getByText('Ready')).toBeInTheDocument();
        receive({ ...error, session_alive: false });
        expect(screen.getByText('Connection error')).toBeInTheDocument();
    }
);

describe('recording notifications', () => {
    it('shows why an episode was discarded even though the dataset worker is still running', () => {
        const notify = rs.spyOn(toast, 'negative').mockReturnValue(rs.fn());
        render(
            <RuntimeSessionProvider project_id='project' environment={null}>
                {null}
            </RuntimeSessionProvider>
        );
        const onMessage = rs.mocked(useWebSocket).mock.calls.at(-1)?.[1]?.onMessage;
        expect(onMessage).toBeDefined();
        const error = 'Episode discarded because camera "front" stopped sending frames.';

        act(() => {
            onMessage?.(
                new MessageEvent('message', {
                    data: JSON.stringify({ type: 'status', component: 'dataset', state: 'running', error }),
                })
            );
        });

        expect(notify).toHaveBeenCalledWith(error, ERROR_TOAST);
    });

    it('does not notify for ordinary dataset status updates', () => {
        const notify = rs.spyOn(toast, 'negative').mockReturnValue(rs.fn());
        render(
            <RuntimeSessionProvider project_id='project' environment={null}>
                {null}
            </RuntimeSessionProvider>
        );
        const onMessage = rs.mocked(useWebSocket).mock.calls.at(-1)?.[1]?.onMessage;

        act(() => {
            onMessage?.(
                new MessageEvent('message', {
                    data: JSON.stringify({ type: 'status', component: 'dataset', state: 'running' }),
                })
            );
        });

        expect(notify).not.toHaveBeenCalled();
    });
});
