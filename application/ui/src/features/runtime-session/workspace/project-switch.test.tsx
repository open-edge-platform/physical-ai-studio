// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useEffect, useRef } from 'react';

import { beforeEach, describe, expect, it, rs } from '@rstest/core';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import { HttpResponse } from 'msw';
import { useNavigate } from 'react-router';

import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { render } from '../../../test-utils/render';
import { useProjectId } from '../../projects/use-project';
import { RuntimeSessionProvider } from '../runtime-session-provider';
import { InferenceMode } from './inference-mode';
import { InferenceSettingsProvider } from './inference-settings';

// model-a and model-m are project-1's, model-p2 is project-2's; model-m takes a fixed set of tasks.
const DEFAULT_TASKS: Record<string, string> = {
    'model-a': 'Pick the cube',
    'model-m': 'Do something else',
    'model-p2': 'Stack the plates',
};
const FIXED_TASKS: Record<string, string[]> = { 'model-m': ['pick', 'place'] };

type Options = { onOpen?: () => void; onMessage: (event: MessageEvent) => void };
type Sent = { command: string; request_id: string; control?: { task: string } };

/** Each project's session socket, as the provider last set it up, and what was sent on it. */
const sockets = new Map<string, Options>();
const sent: Array<Sent & { project: string }> = [];
const projectOf = (url: string) => (url.includes('project-2') ? 'project-2' : 'project-1');

rs.mock('react-use-websocket', () => ({
    default: function useWebSocket(url: string, options: Options) {
        const project = projectOf(url);
        sockets.set(project, options);
        // Like the real hook: one send for as long as the hook is mounted, on its current socket.
        const latest = useRef({ project, options });
        latest.current = { project, options };
        useEffect(() => {
            latest.current.options.onOpen?.();
        }, []);
        const sendJsonMessage = useCallback((message: Sent) => {
            const current = latest.current;
            sent.push({ ...message, project: current.project });
            // Every command succeeds, after the provider waits for it.
            queueMicrotask(() =>
                current.options.onMessage({
                    data: JSON.stringify({ type: 'ack', request_id: message.request_id, ok: true }),
                } as MessageEvent)
            );
        }, []);
        return { sendJsonMessage };
    },
}));

/** The session of ``project`` reports that ``model_id`` is loaded, as its server would. */
const report = (project: string, model_id: string) =>
    act(() =>
        sockets.get(project)?.onMessage({
            data: JSON.stringify({
                type: 'state',
                data: {
                    session_id: project,
                    environment: { name: 'Bench', cameras: [] },
                    model: {
                        model_id,
                        name: model_id,
                        backend: 'torch',
                        device: 'cpu',
                        tasks: FIXED_TASKS[model_id] ?? [],
                    },
                },
            }),
        } as MessageEvent)
    );

const Workspace = () => {
    const { project_id } = useProjectId();
    const navigate = useNavigate();
    return (
        <RuntimeSessionProvider project_id={project_id} environment={null}>
            <InferenceSettingsProvider>
                <InferenceMode />
            </InferenceSettingsProvider>
            <button onClick={() => navigate('/projects/project-2/inference')}>Open project-2</button>
        </RuntimeSessionProvider>
    );
};

/** The task the next Play sends, on ``project``'s session. */
const played = async (project: string) => {
    const before = sent.length;
    fireEvent.click(await screen.findByRole('button', { name: 'Play' }));
    await waitFor(() => expect(sent.slice(before).some((message) => message.command === 'set_control')).toBe(true));
    const command = sent.slice(before).find((message) => message.command === 'set_control');
    expect(command?.project).toBe(project);
    return command?.control?.task;
};

const storedTask = (project: string): string | null => {
    const raw = window.sessionStorage.getItem(`physicalai:inferenceSettings:${project}`);
    return raw === null ? null : (JSON.parse(raw) as { task: string }).task;
};

beforeEach(() => {
    window.sessionStorage.clear();
    sockets.clear();
    sent.length = 0;
    server.use(
        http.get(
            '/api/models/{model_id}',
            ({ params }) =>
                HttpResponse.json({
                    model: { id: params.model_id, dataset_id: `dataset-of-${params.model_id}` },
                }) as never
        ),
        http.get(
            '/api/dataset/{dataset_id}',
            ({ params }) =>
                HttpResponse.json({
                    id: params.dataset_id,
                    default_task: DEFAULT_TASKS[String(params.dataset_id).replace('dataset-of-', '')],
                }) as never
        )
    );
});

describe('Inference settings across an in-place project change', () => {
    // The last project's session can still answer after the change, until its socket closes.
    it.each([
        { name: 'a free-text model', previous: 'model-a', shown: 'Pick the cube' },
        { name: 'a fixed-task model', previous: 'model-m', shown: 'pick' },
    ])(
        "fills another project's task from its own model, not from the last project's $name",
        async ({ previous, shown }) => {
            render(<Workspace />, { route: '/projects/project-1/inference', path: '/projects/:project_id/inference' });
            report('project-1', previous);
            await waitFor(() => expect(storedTask('project-1')).toBe(shown));
            expect(await played('project-1')).toBe(shown);

            fireEvent.click(screen.getByRole('button', { name: 'Open project-2' }));
            await act(async () => {});
            report('project-1', previous);
            await act(async () => {});
            expect(storedTask('project-2')).toBeNull();

            report('project-2', 'model-p2');
            await waitFor(async () =>
                expect(await screen.findByRole('textbox', { name: 'Task' })).toHaveValue('Stack the plates')
            );
            expect(await played('project-2')).toBe('Stack the plates');
            expect(storedTask('project-2')).toBe('Stack the plates');
        }
    );
});
