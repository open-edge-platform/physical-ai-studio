// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { beforeEach, describe, expect, it, rs } from '@rstest/core';
import { act, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { SchemaAckMessage } from '../../../api/openapi-spec';
import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { render } from '../../../test-utils/render';
import { PartControlsProvider, usePartControls } from './part-controls';

const incompatible: SchemaAckMessage = {
    type: 'ack',
    request_id: '1',
    ok: false,
    error: {
        message: 'This would unload dataset',
        error_code: 'incompatible_parts',
        parts: [{ part: 'dataset', name: 'Blocks', reasons: ["camera 'wrist': no such camera"] }],
    },
};
const ack: SchemaAckMessage = { type: 'ack', request_id: '2', ok: true };
const send = rs.fn(async () => incompatible);

rs.mock('../runtime-session-provider', () => ({
    savedEnvironmentDraft: rs.fn(),
    useRuntimeSession: () => ({ state: null, loading: null, send }),
}));
rs.mock('../../projects/use-project', () => ({
    useProjectId: () => ({ project_id: 'project-1' }),
    useProject: () => ({ datasets: [] }),
}));

beforeEach(() => {
    send.mockReset();
});

const draft = { id: 'environment-2', name: 'Franka bench', robots: [], cameras: [] };

const LoadButton = () => {
    const { loadEnvironmentDraft } = usePartControls();
    return <button onClick={() => loadEnvironmentDraft(draft)}>Load it</button>;
};

const ReloadButtons = () => {
    const { pendingParts, act: actOnPart } = usePartControls();
    return (
        <>
            <button disabled={pendingParts.has('environment')} onClick={() => actOnPart('environment', 'reload')}>
                Reload environment
            </button>
            <button disabled={pendingParts.has('model')} onClick={() => actOnPart('model', 'unload')}>
                Unload model
            </button>
        </>
    );
};

describe('PartControlsProvider environment reload', () => {
    it('keeps the reload pending while another part command is queued', async () => {
        server.use(
            http.get('/api/projects/{project_id}/environments', () => HttpResponse.json([])),
            http.get('/api/projects/{project_id}/models', () => HttpResponse.json([]))
        );
        const reload = Promise.withResolvers<Awaited<ReturnType<typeof send>>>();
        const unload = Promise.withResolvers<Awaited<ReturnType<typeof send>>>();
        send.mockImplementationOnce(() => reload.promise).mockImplementationOnce(() => unload.promise);
        const user = userEvent.setup();
        render(
            <PartControlsProvider>
                <ReloadButtons />
            </PartControlsProvider>
        );

        const button = screen.getByRole('button', { name: 'Reload environment' });
        await user.click(button);
        expect(send).toHaveBeenLastCalledWith({ command: 'reload_environment' });
        expect(button).toBeDisabled();
        const modelButton = screen.getByRole('button', { name: 'Unload model' });
        await user.click(modelButton);
        expect(send).toHaveBeenLastCalledWith({ command: 'unload_model' });
        expect(button).toBeDisabled();

        await act(async () => reload.resolve(ack));
        expect(button).toBeEnabled();
        expect(modelButton).toBeDisabled();
        await act(async () => unload.resolve(ack));
        expect(modelButton).toBeEnabled();
    });
});

describe('PartControlsProvider loading an environment draft', () => {
    it('asks before unloading parts the environment does not fit, as a swap does', async () => {
        server.use(
            http.get('/api/projects/{project_id}/environments', () => HttpResponse.json([])),
            http.get('/api/projects/{project_id}/models', () => HttpResponse.json([]))
        );
        const confirmed = Promise.withResolvers<Awaited<ReturnType<typeof send>>>();
        send.mockResolvedValueOnce(incompatible).mockImplementationOnce(() => confirmed.promise);
        const user = userEvent.setup();
        render(
            <PartControlsProvider>
                <LoadButton />
                <ReloadButtons />
            </PartControlsProvider>
        );

        const reload = screen.getByRole('button', { name: 'Reload environment' });
        await user.click(screen.getByRole('button', { name: 'Load it' }));

        expect(await screen.findByText('Unload parts that no longer fit?')).toBeInTheDocument();
        await waitFor(() =>
            expect(send).toHaveBeenCalledWith({
                command: 'load_environment',
                environment: draft,
                unload_incompatible: false,
            })
        );
        await user.click(screen.getByRole('button', { name: 'Unload and continue' }));
        await waitFor(() =>
            expect(send).toHaveBeenLastCalledWith({
                command: 'load_environment',
                environment: draft,
                unload_incompatible: true,
            })
        );
        expect(reload).toBeDisabled();
        await act(async () => confirmed.resolve(ack));
        expect(reload).toBeEnabled();
    });
});
