import { afterEach, describe, expect, it, rs } from '@rstest/core';
import { act, fireEvent, screen } from '@testing-library/react';
import useWebSocket from 'react-use-websocket';

import { render } from '../../test-utils/render';
import { RuntimeSessionProvider, useRuntimeSession } from './runtime-session-provider';

rs.mock('react-use-websocket', () => ({
    default: rs.fn(() => ({ sendJsonMessage: rs.fn() })),
}));

afterEach(() => {
    rs.clearAllMocks();
});

const AutoHome = () => {
    const { autoHome, setAutoHome } = useRuntimeSession();

    return <button onClick={() => setAutoHome(!autoHome)}>{autoHome ? 'on' : 'off'}</button>;
};

/** A session whose state messages the test sends. */
const renderSession = () => {
    render(
        <RuntimeSessionProvider project_id='project' environment={null}>
            <AutoHome />
        </RuntimeSessionProvider>
    );
    const onMessage = rs.mocked(useWebSocket).mock.calls.at(-1)?.[1]?.onMessage;

    return (robot_id: string, auto_home: boolean) =>
        act(() => {
            const environment = { robot_id, leader_id: null, can_home: true, auto_home };
            const data = { session_id: 'session', environment, control: null, dataset: null, model: null };
            onMessage?.(new MessageEvent('message', { data: JSON.stringify({ type: 'state', data }) }));
        });
};

describe('Auto-home', () => {
    it("starts as the follower's configuration asks", async () => {
        const sendState = renderSession();
        expect(await screen.findByRole('button')).toHaveTextContent('off');

        sendState('fr3', true);

        expect(screen.getByRole('button')).toHaveTextContent('on');
    });

    it('keeps what the user chose, for the follower it was chosen on', async () => {
        const sendState = renderSession();
        sendState('fr3', true);

        fireEvent.click(await screen.findByRole('button'));
        // Every change in the session is a new state message, with the same default in it.
        sendState('fr3', true);
        expect(screen.getByRole('button')).toHaveTextContent('off');

        sendState('other', true);
        expect(screen.getByRole('button')).toHaveTextContent('on');
        fireEvent.click(screen.getByRole('button'));
        sendState('fr3', true);
        expect(screen.getByRole('button')).toHaveTextContent('off');
    });
});
