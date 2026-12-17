// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useEffect } from 'react';

import { describe, expect, it, rs } from '@rstest/core';
import { act, render, screen } from '@testing-library/react';

import { RuntimeSessionProvider, useRuntimeSession } from './runtime-session-provider';

/** The socket as the provider sees it: what it sent, and a way to answer as the server. */
const socket = {
    sent: [] as Array<{ command: string; request_id: string; environment?: { name: string } }>,
    receive: (_message: object) => {},
};

const sendJsonMessage = (message: (typeof socket.sent)[number]) => socket.sent.push(message);

rs.mock('react-use-websocket', () => ({
    default: (_url: string, options: { onMessage: (event: MessageEvent) => void }) => {
        socket.receive = (message) =>
            options.onMessage({ data: message instanceof Blob ? message : JSON.stringify(message) } as MessageEvent);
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

    it('drops old or mismatched leader poses and expires a silent stream', async () => {
        socket.sent = [];
        rs.useFakeTimers();
        try {
            render(
                <RuntimeSessionProvider project_id='project-1' environment={null}>
                    <Probe
                        onSession={(value) => {
                            session = value;
                        }}
                    />
                </RuntimeSessionProvider>
            );
            const environment = { robot_id: 'follower', leader_id: 'leader' };
            const current = { session_id: 'session', environment, control: null };
            const pose = {
                session_id: 'session',
                robot_id: 'follower',
                leader_id: 'leader',
                joints: { 'arm.pos': 40 },
            };
            const frame = (leader_pose: typeof pose) => {
                const header = JSON.stringify({ type: 'observation', timestamp: 1, frames: [], leader_pose });
                const length = new Uint8Array(4);
                new DataView(length.buffer).setUint32(0, header.length);
                return new Blob([length, header]);
            };
            act(() => socket.receive({ type: 'state', data: current }));
            // Finish the provider's automatic unload for an empty initial draft.
            const [{ request_id }] = socket.sent;
            await act(async () => socket.receive({ type: 'ack', request_id, ok: true }));
            await act(async () => socket.receive(frame(pose)));
            expect(session.leaderPose.value).toEqual(pose);

            await act(async () => {
                socket.receive(frame(pose)); // still decoding as the same pair starts reloading
                socket.receive({ type: 'status', component: 'environment', state: 'starting' });
            });
            expect(session.leaderPose.value).toBeNull();
            act(() => socket.receive({ type: 'status', component: 'environment', state: 'running' }));
            await act(async () => socket.receive(frame({ ...pose, leader_id: 'previous-leader' })));
            expect(session.leaderPose.value).toBeNull();

            await act(async () => socket.receive(frame(pose)));
            expect(session.leaderPose.value).toEqual(pose);
            // A newer reading arrives before expiry, but its Blob header finishes decoding after expiry.
            const nextPose = { ...pose, joints: { 'arm.pos': 50 } };
            const delayed = frame(nextPose);
            const headerLength = delayed.slice(0, 4);
            let releaseHeader!: (value: ArrayBuffer) => void;
            rs.spyOn(headerLength, 'arrayBuffer').mockReturnValue(
                new Promise((resolve) => {
                    releaseHeader = resolve;
                })
            );
            const slice = delayed.slice.bind(delayed);
            rs.spyOn(delayed, 'slice').mockImplementation((start, end, type) =>
                start === 0 && end === 4 ? headerLength : slice(start, end, type)
            );
            await act(async () => rs.advanceTimersByTimeAsync(500));
            act(() => socket.receive(delayed));
            await act(async () => rs.advanceTimersByTimeAsync(251));
            expect(session.leaderPose.value).toBeNull();
            const length = await slice(0, 4).arrayBuffer();
            await act(async () => releaseHeader(length));
            expect(session.leaderPose.value).toEqual(nextPose);

            await act(async () => socket.receive(frame(pose)));
            act(() => socket.receive({ type: 'state', data: { ...current, control: { type: 'teleop' } } }));
            expect(session.leaderPose.value).toBeNull();
            await act(async () => socket.receive(frame(pose)));
            expect(session.leaderPose.value).toBeNull();
        } finally {
            rs.useRealTimers();
        }
    });
});
