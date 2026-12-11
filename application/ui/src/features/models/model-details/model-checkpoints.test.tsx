// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { getMockedModel } from '../../../test-utils/mocks/mock-model';
import { render } from '../../../test-utils/render';
import { ModelCheckpoints } from './model-checkpoints';

const model = getMockedModel({ id: 'model-1', project_id: 'project-1', name: 'SmolVLA' });

const checkpoints = [
    {
        filename: 'pct-50-epoch-3-step-150.ckpt',
        label: '50% (epoch 3, step 150)',
        epoch: 3,
        step: 150,
        percentage: 50,
        size_bytes: 512 * 1024 ** 2,
        created_at: '2026-12-10T10:00:00Z',
    },
];

describe('ModelCheckpoints', () => {
    it('renders nothing when no checkpoints exist', () => {
        render(<ModelCheckpoints model={model} checkpoints={[]} />);
        expect(screen.queryByText('Saved checkpoints')).not.toBeInTheDocument();
    });

    it('promotes a checkpoint to a standalone model', async () => {
        const user = userEvent.setup();
        let promotedFilename: string | undefined;

        server.use(
            http.post('/api/models/{model_id}/checkpoints/{filename}/promote', ({ params }) => {
                promotedFilename = params.filename;
                return HttpResponse.json(getMockedModel({ id: 'model-2', name: 'SmolVLA (50% (epoch 3, step 150))' }), {
                    status: 201,
                });
            })
        );

        render(<ModelCheckpoints model={model} checkpoints={checkpoints} />);

        expect(screen.getByText('50% (epoch 3, step 150)')).toBeInTheDocument();
        expect(screen.getByText('512.0 MB')).toBeInTheDocument();

        await user.click(screen.getByRole('button', { name: 'Create model' }));

        await waitFor(() => expect(promotedFilename).toBe('pct-50-epoch-3-step-150.ckpt'));
    });

    it('deletes a checkpoint', async () => {
        const user = userEvent.setup();
        let deletedFilename: string | undefined;

        server.use(
            http.delete('/api/models/{model_id}/checkpoints/{filename}', ({ params }) => {
                deletedFilename = params.filename;
                return new HttpResponse(null, { status: 204 });
            })
        );

        render(<ModelCheckpoints model={model} checkpoints={checkpoints} />);

        await user.click(screen.getByRole('button', { name: 'Delete' }));

        await waitFor(() => expect(deletedFilename).toBe('pct-50-epoch-3-step-150.ckpt'));
    });
});
