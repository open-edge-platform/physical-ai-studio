// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useEffect } from 'react';

import { beforeEach, describe, expect, it, rs } from '@rstest/core';
import { act, render, screen } from '@testing-library/react';

import { RuntimeSessionProvider, useRuntimeSession } from './runtime-session-provider';

/** The socket as the provider sees it: what it sent, query params, and callbacks. */
const socket = {
    sent: [] as Array<{ command: string; request_id: string; environment?: { name: string }; keep?: boolean }>,
    queryParams: undefined as Record<string, number> | undefined,
    receive: (_message: object) => {},
    open: () => {},
    close: () => {},
    reconnectStop: () => {},
};

const sendJsonMessage = (message: (typeof socket.sent)[number], keep?: boolean) =>
    socket.sent.push({ ...message, keep });

rs.mock('react-use-websocket', () => ({
    default: (
        _url: string,
        options: {
            queryParams?: Record<string, number>;
            onOpen?: () => void;
            onClose?: () => void;
            onReconnectStop?: (attempts: number) => void;
            onMessage: (event: MessageEvent) => void;
        }
    ) => {
        socket.queryParams = options.queryParams;
        socket.receive = (message) => options.onMessage({ data: JSON.stringify(message) } as MessageEvent);
        socket.open = () => options.onOpen?.();
        socket.close = () => options.onClose?.();
        socket.reconnectStop = () => options.onReconnectStop?.(5);
        return { sendJsonMessage };
    },
}));

const draft = (name: string) => ({ name, robots: [{ robot_id: name, tele_operator: { type: 'none' as const } }] });

type Session = ReturnType<typeof useRuntimeSession>;
let session: Session;
const Probe = ({ onSession }: { onSession: (value: Session) => void }) => {
    const value = useRuntimeSession();
    useEffect(() => {
        onSession(value);
    });
    return <span>{JSON.stringify(value.environmentLoad)}</span>;
};

const provider = (environment: ReturnType<typeof draft> | null = null) => (
    <RuntimeSessionProvider project_id='project-1' environment={environment}>
        <Probe onSession={(value) => (session = value)} />
    </RuntimeSessionProvider>
);

const sendState = (environment: object | null = null) =>
    socket.receive({ type: 'state', data: { session_id: 's1', environment, dataset: null, model: null } });

beforeEach(() => {
    socket.sent = [];
    socket.queryParams = undefined;
});

describe('RuntimeSessionProvider environment loads', () => {
    it('keeps the newest load, whichever answers last', () => {
        render(
            <RuntimeSessionProvider project_id='project-1' environment={null}>
                <Probe
                    onSession={(value) => {
                        session = value;
                    }}
                />
            </RuntimeSessionProvider>
        );
        act(() => socket.open());

        act(() => {
            void session.send({ command: 'load_environment', environment: draft('A'), unload_incompatible: false });
            void session.send({ command: 'load_environment', environment: draft('B'), unload_incompatible: false });
        });
        const [first, second] = socket.sent;
        // The first load fails only after the second was sent: its failure is not what the session is loading.
        act(() =>
            socket.receive({
                type: 'ack',
                request_id: first.request_id,
                ok: false,
                error: { message: 'Start the simulation', error_code: 'simulation_not_running' },
            })
        );
        expect(session.environmentLoad).toEqual({ draft: draft('B'), error: null });

        act(() => socket.receive({ type: 'ack', request_id: second.request_id, ok: true }));
        expect(session.environmentLoad).toEqual({ draft: draft('B'), error: null });
        expect(screen.getByText(/"B"/)).toBeInTheDocument();
    });

    it('keeps why an environment failed while it loads again, until it answers', () => {
        socket.sent = [];
        render(
            <RuntimeSessionProvider project_id='project-1' environment={null}>
                <Probe
                    onSession={(value) => {
                        session = value;
                    }}
                />
            </RuntimeSessionProvider>
        );
        act(() => socket.open());
        const notRunning = { message: 'Start the simulation', error_code: 'simulation_not_running' };

        act(() => {
            void session.send({ command: 'load_environment', environment: draft('A'), unload_incompatible: false });
        });
        act(() => socket.receive({ type: 'ack', request_id: socket.sent[0].request_id, ok: false, error: notRunning }));
        act(() => {
            void session.send({ command: 'load_environment', environment: draft('A'), unload_incompatible: false });
        });
        // Its simulation was started, and A loads again: what recovers it stays shown meanwhile.
        expect(session.environmentLoad?.error?.error_code).toBe('simulation_not_running');

        act(() => socket.receive({ type: 'ack', request_id: socket.sent[1].request_id, ok: true }));
        expect(session.environmentLoad).toEqual({ draft: draft('A'), error: null });
    });

    it('auto-loads on the first session, clears stale errors on reconnect, and reloads on env change', async () => {
        const { rerender } = render(provider(draft('Bench')));

        act(() => {
            socket.open();
            sendState();
            socket.receive({
                type: 'error',
                component: 'session',
                message: 'Busy',
                error_code: 'device_in_use',
                session_alive: true,
            });
        });
        expect(socket.sent.map((m) => m.command)).toEqual(['unload_environment']);
        expect(session.error?.error_code).toBe('device_in_use');

        // The close answers the pending unload; the load after it must not be sent.
        socket.sent = [];
        await act(async () => socket.close());
        expect(socket.sent).toEqual([]);
        expect(session.connection).toBe('reconnecting');
        expect(session.loading).toBeNull();
        expect(session.sessionLost).toBe(true);

        act(() => {
            socket.open();
            sendState();
        });
        expect(session.error).toBeNull();
        expect(socket.sent).toEqual([]);
        expect(session.sessionLost).toBe(true);

        act(() => sendState({ environment_id: 'e1', name: 'Bench', robot_id: 'r1', cameras: [] }));
        expect(session.sessionLost).toBe(false);
        expect(socket.sent).toEqual([]);

        rerender(provider(draft('Edited')));
        expect(socket.sent.map((m) => m.command)).toEqual(['unload_environment']);
    });

    it('does not send or queue commands while the socket is closed', async () => {
        render(provider());
        act(() => socket.open());
        act(() => void session.send({ command: 'unload_environment' }));
        expect(socket.sent[0].keep).toBe(false);

        socket.sent = [];
        act(() => socket.close());
        const ack = await session.send({ command: 'unload_environment' });
        expect(ack).toMatchObject({ ok: false, error: { error_code: 'connection_closed' } });
        expect(socket.sent).toEqual([]);
    });

    it('stops on reconnect stop and opens a fresh socket on reconnect', () => {
        render(provider());
        act(() => {
            socket.close();
            socket.reconnectStop();
        });
        expect(session.connection).toBe('closed');
        expect(session.error).toBeNull();

        const before = socket.queryParams;
        act(() => session.reconnect());
        expect(session.connection).toBe('reconnecting');
        expect(socket.queryParams).not.toEqual(before);
    });
});
