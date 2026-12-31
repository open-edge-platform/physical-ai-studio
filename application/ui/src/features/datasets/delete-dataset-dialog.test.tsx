// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useState } from 'react';

import { DialogContainer } from '@geti-ui/ui';
import { rs } from '@rstest/core';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { http } from '../../api/utils';
import { server } from '../../msw-node-setup';
import { getMockedDataset } from '../../test-utils/mocks/mock-dataset';
import { render } from '../../test-utils/render';
import { DeleteDatasetDialog } from './delete-dataset-dialog';

const DATASET_ID = 'dataset-1';

const dataset = getMockedDataset({ id: DATASET_ID });

const mockEpisodes = () => {
    server.use(http.get('/api/dataset/{dataset_id}/episodes', () => HttpResponse.json([])));
};

const DialogHarness = ({ onDone, onCancel = rs.fn() }: { onDone: () => void; onCancel?: () => void }) => {
    const [isOpen, setIsOpen] = useState(true);

    return (
        <DialogContainer onDismiss={() => setIsOpen(false)}>
            {isOpen && (
                <DeleteDatasetDialog
                    dataset={dataset}
                    onDone={() => {
                        onDone();
                        setIsOpen(false);
                    }}
                    onCancel={() => {
                        onCancel();
                        setIsOpen(false);
                    }}
                />
            )}
        </DialogContainer>
    );
};

const renderDialog = (onDone: () => void, onCancel?: () => void) =>
    render(<DialogHarness onDone={onDone} onCancel={onCancel} />, {
        route: `/projects/${dataset.project_id}/datasets/${DATASET_ID}`,
        path: '/projects/:project_id/datasets/:dataset_id',
    });

describe('DeleteDatasetDialog', () => {
    it('closes after deleting the dataset', async () => {
        let deletedDatasetId: string | undefined;
        mockEpisodes();
        server.use(
            http.delete('/api/dataset/{dataset_id}', ({ params }) => {
                deletedDatasetId = params.dataset_id;
                return new HttpResponse(null, { status: 204 });
            })
        );

        const user = userEvent.setup();
        const onDone = rs.fn();
        renderDialog(onDone);

        await user.click(await screen.findByRole('button', { name: 'Delete' }));

        await waitFor(() => expect(onDone).toHaveBeenCalledTimes(1));
        expect(deletedDatasetId).toBe(DATASET_ID);
        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    });

    it('keeps the dialog open and shows the backend error when deletion fails', async () => {
        mockEpisodes();
        server.use(
            http.delete('/api/dataset/{dataset_id}', () =>
                HttpResponse.json(
                    {
                        detail: [
                            {
                                loc: [],
                                msg: 'Dataset is currently in use by an active job.',
                                type: 'conflict',
                            },
                        ],
                    },
                    { status: 409 }
                )
            )
        );

        const user = userEvent.setup();
        const onDone = rs.fn();
        renderDialog(onDone);

        await user.click(await screen.findByRole('button', { name: 'Delete' }));

        expect(await screen.findByText('Dataset is currently in use by an active job.')).toBeInTheDocument();
        expect(screen.getByRole('dialog')).toBeInTheDocument();
        expect(onDone).not.toHaveBeenCalled();
    });

    it('closes without deleting when cancelled', async () => {
        let deleteCalled = false;
        mockEpisodes();
        server.use(
            http.delete('/api/dataset/{dataset_id}', () => {
                deleteCalled = true;
                return new HttpResponse(null, { status: 204 });
            })
        );

        const user = userEvent.setup();
        const onCancel = rs.fn();
        renderDialog(rs.fn(), onCancel);

        await user.click(await screen.findByRole('button', { name: 'Cancel' }));

        expect(onCancel).toHaveBeenCalledTimes(1);
        expect(deleteCalled).toBe(false);
        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    });
});
