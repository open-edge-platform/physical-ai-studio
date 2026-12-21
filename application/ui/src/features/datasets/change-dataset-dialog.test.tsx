// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { rs } from '@rstest/core';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { SchemaDatasetOutput } from '../../api/openapi-spec';
import { http } from '../../api/utils';
import { server } from '../../msw-node-setup';
import { createQueryClient } from '../../query-client/query-client';
import { getMockedDataset } from '../../test-utils/mocks/mock-dataset';
import { render } from '../../test-utils/render';
import { ChangeDatasetDialog } from './change-dataset-dialog';

const DATASET_ID = 'dataset-1';
const PROJECT_ID = 'project-1';

const datasetQueryKey = ['get', '/api/dataset/{dataset_id}', { params: { path: { dataset_id: DATASET_ID } } }] as const;
const projectQueryKey = [
    'get',
    '/api/projects/{project_id}',
    { params: { path: { project_id: PROJECT_ID } } },
] as const;
const projectsListQueryKey = ['get', '/api/projects'] as const;

const dataset = getMockedDataset({ id: DATASET_ID, project_id: PROJECT_ID, name: 'pick-dataset' });

const renderChangeDatasetDialog = (
    onDone: (dataset: SchemaDatasetOutput | undefined) => void,
    queryClient: ReturnType<typeof createQueryClient>
) => render(<ChangeDatasetDialog dataset={dataset} onDone={onDone} />, { queryClient });

const renameDataset = async (user: ReturnType<typeof userEvent.setup>, name: string) => {
    const textField = await screen.findByLabelText(/Dataset name/);
    await user.clear(textField);
    await user.type(textField, name);
    await user.click(screen.getByRole('button', { name: 'Save' }));
};

describe('ChangeDatasetDialog', () => {
    it('submits trimmed name and calls onDone with updated dataset', async () => {
        let receivedBody: unknown;
        let receivedDatasetId: string | undefined;
        const updatedDataset = getMockedDataset({ id: DATASET_ID, project_id: PROJECT_ID, name: 'renamed' });

        server.use(
            http.put('/api/dataset/{dataset_id}', async ({ request, params }) => {
                receivedBody = await request.json();
                receivedDatasetId = params.dataset_id;
                return HttpResponse.json(updatedDataset);
            })
        );

        const user = userEvent.setup();
        const onDone = rs.fn();
        renderChangeDatasetDialog(onDone, createQueryClient());

        await renameDataset(user, '  renamed  ');

        await waitFor(() => expect(onDone).toHaveBeenCalledWith(updatedDataset));

        expect(receivedBody).toEqual({ name: 'renamed' });
        expect(receivedDatasetId).toBe(DATASET_ID);
    });

    it.each(['  Sort the blocks  ', ''])('saves a task-only edit (%j)', async (task) => {
        let receivedBody: unknown;
        const updatedDataset = { ...dataset, default_task: task.trim() };
        server.use(
            http.put('/api/dataset/{dataset_id}', async ({ request }) => {
                receivedBody = await request.json();
                return HttpResponse.json(updatedDataset);
            })
        );

        const user = userEvent.setup();
        const onDone = rs.fn();
        renderChangeDatasetDialog(onDone, createQueryClient());

        const taskField = await screen.findByRole('textbox', { name: 'Default task' });
        expect(taskField).toHaveValue(dataset.default_task);
        await user.clear(taskField);
        if (task !== '') {
            await user.type(taskField, task);
        }
        await user.click(screen.getByRole('button', { name: 'Save' }));

        await waitFor(() => expect(onDone).toHaveBeenCalledWith(updatedDataset));
        expect(receivedBody).toEqual({ name: dataset.name, default_task: task.trim() });
    });

    it('invalidates dataset, project, and projects list queries after saving', async () => {
        server.use(
            http.put('/api/dataset/{dataset_id}', () => HttpResponse.json(getMockedDataset({ name: 'renamed' })))
        );

        const queryClient = createQueryClient();
        queryClient.setQueryData(datasetQueryKey, dataset);
        queryClient.setQueryData(projectQueryKey, { id: PROJECT_ID, name: 'test-project' });
        queryClient.setQueryData(projectsListQueryKey, [{ id: PROJECT_ID, name: 'test-project' }]);

        const user = userEvent.setup();
        renderChangeDatasetDialog(rs.fn(), queryClient);

        await renameDataset(user, 'renamed');

        await waitFor(() => {
            expect(queryClient.getQueryState(datasetQueryKey)?.isInvalidated).toBe(true);
            expect(queryClient.getQueryState(projectQueryKey)?.isInvalidated).toBe(true);
            expect(queryClient.getQueryState(projectsListQueryKey)?.isInvalidated).toBe(true);
        });
    });

    it('calls onDone(undefined) on cancel without submitting', async () => {
        let putCalled = false;
        server.use(
            http.put('/api/dataset/{dataset_id}', () => {
                putCalled = true;
                return HttpResponse.json(dataset);
            })
        );

        const user = userEvent.setup();
        const onDone = rs.fn();
        renderChangeDatasetDialog(onDone, createQueryClient());

        await user.click(await screen.findByRole('button', { name: 'Cancel' }));

        expect(onDone).toHaveBeenCalledWith(undefined);
        expect(putCalled).toBe(false);
    });

    it('disables Save for unchanged values and requires a dataset name', async () => {
        const user = userEvent.setup();
        renderChangeDatasetDialog(rs.fn(), createQueryClient());

        const textField = await screen.findByLabelText(/Dataset name/);
        const saveButton = screen.getByRole('button', { name: 'Save' });

        expect(textField).toHaveValue(dataset.name);
        expect(saveButton).toBeDisabled();

        await user.type(textField, '  ');
        expect(saveButton).toBeDisabled();

        await user.type(textField, '-2');

        expect(saveButton).toBeEnabled();

        await user.clear(textField);

        expect(saveButton).toBeDisabled();
    });
});
