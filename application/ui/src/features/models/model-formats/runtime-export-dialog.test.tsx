import { DialogContainer } from '@geti-ui/ui';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { getMockedEnvironmentOutput } from '../../../test-utils/mocks/mock-environment';
import { getMockedModel } from '../../../test-utils/mocks/mock-model';
import { getMockedRecordingEnvironment } from '../../../test-utils/mocks/mock-recording-environment';
import { render } from '../../../test-utils/render';
import { RuntimeExportDialog } from './runtime-export-dialog';

const firstEnvironment = getMockedEnvironmentOutput();
const recordedEnvironment = getMockedEnvironmentOutput({ id: 'environment-2', name: 'Recorded environment' });

const renderDialog = (environmentIds: string[]) => {
    server.use(
        http.get('/api/projects/{project_id}/environments', () =>
            HttpResponse.json([firstEnvironment, recordedEnvironment])
        ),
        http.get('/api/dataset/{dataset_id}/recording-environments', () =>
            HttpResponse.json(environmentIds.map((id) => getMockedRecordingEnvironment({ id, environment_id: id })))
        ),
        http.get('/api/models/{model_id}/tasks', () => HttpResponse.json([])),
        http.get('/api/system/devices/inference', () =>
            HttpResponse.json([{ type: 'cpu', name: 'CPU', backend: 'openvino', device: 'CPU' }])
        )
    );

    render(
        <DialogContainer onDismiss={() => {}}>
            <RuntimeExportDialog close={() => {}} model={getMockedModel()} backend='openvino' />
        </DialogContainer>
    );
};

describe('Runtime export environment selection', () => {
    it('defaults to the unique recording environment instead of the first project environment', async () => {
        renderDialog([recordedEnvironment.id]);

        await waitFor(() =>
            expect(screen.getByRole('button', { name: 'Download' })).toHaveAttribute(
                'href',
                expect.stringContaining(`environment_id=${recordedEnvironment.id}`)
            )
        );
    });

    it.each([
        { case: 'no association', ids: [] },
        { case: 'multiple associations', ids: [firstEnvironment.id, recordedEnvironment.id] },
        { case: 'a missing environment', ids: ['deleted-environment'] },
    ])('requires selection with $case', async ({ ids }) => {
        const user = userEvent.setup();
        renderDialog(ids);

        await screen.findByRole('button', { name: /CPU.*Device/ });
        const picker = await screen.findByRole('button', { name: /Select.* Environment/ });
        expect(screen.getByRole('button', { name: 'Download' })).toBeDisabled();
        await user.click(picker);
        await user.click(await screen.findByRole('option', { name: recordedEnvironment.name }));
        expect(await screen.findByRole('button', { name: 'Download' })).toHaveAttribute(
            'href',
            expect.stringContaining(`environment_id=${recordedEnvironment.id}`)
        );
    });
});
