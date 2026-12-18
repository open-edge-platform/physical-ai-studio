import { rs } from '@rstest/core';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { SchemaEnvironmentOutput, SchemaRecordingEnvironment } from '../../../api/openapi-spec';
import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { getMockedEnvironmentOutput } from '../../../test-utils/mocks/mock-environment';
import { getMockedRecordingEnvironment } from '../../../test-utils/mocks/mock-recording-environment';
import { render } from '../../../test-utils/render';
import { RecordingEnvironmentGate } from './recording-environment-gate';

const firstEnvironment = getMockedEnvironmentOutput();
const secondEnvironment = getMockedEnvironmentOutput({ id: 'environment-2', name: 'Second environment' });
const thirdEnvironment = getMockedEnvironmentOutput({ id: 'environment-3', name: 'Third environment' });
const association = getMockedRecordingEnvironment();

const mockEnvironments = (environments: SchemaEnvironmentOutput[], associations: SchemaRecordingEnvironment[] = []) => {
    const create = rs.fn<(body: unknown) => void>();
    server.use(
        http.get('/api/projects/{project_id}/environments', () => HttpResponse.json(environments)),
        http.get('/api/dataset/{dataset_id}/recording-environments', () => HttpResponse.json(associations)),
        http.post('/api/dataset/{dataset_id}/recording-environments', async ({ request }) => {
            create(await request.json());
            return HttpResponse.json(association, { status: 201 });
        })
    );
    return create;
};

const renderGate = () =>
    render(
        <RecordingEnvironmentGate project_id='project-1' dataset_id='dataset-1' onCancel={() => {}}>
            {(environment) => <div>Ready: {environment.id}</div>}
        </RecordingEnvironmentGate>
    );

describe('RecordingEnvironmentGate', () => {
    it('refetches and reuses an association created by another tab after a conflict', async () => {
        mockEnvironments([firstEnvironment]);
        let created = false;
        const create = rs.fn();
        server.use(
            http.get('/api/dataset/{dataset_id}/recording-environments', () =>
                HttpResponse.json(created ? [association] : [])
            ),
            http.post('/api/dataset/{dataset_id}/recording-environments', () => {
                create();
                created = true;
                return HttpResponse.json({ detail: [] }, { status: 409 });
            })
        );

        renderGate();

        expect(await screen.findByText(`Ready: ${association.id}`)).toBeInTheDocument();
        expect(create).toHaveBeenCalledOnce();
    });

    it('reuses an existing association without prompting or creating another', async () => {
        const create = mockEnvironments([firstEnvironment, secondEnvironment], [association]);
        renderGate();

        expect(await screen.findByText(`Ready: ${association.id}`)).toBeInTheDocument();
        expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
        expect(create).not.toHaveBeenCalled();
    });

    it('automatically uses the sole eligible environment without prompting', async () => {
        const create = mockEnvironments([firstEnvironment, { ...secondEnvironment, cameras: [] }]);
        renderGate();

        expect(await screen.findByText(`Ready: ${association.id}`)).toBeInTheDocument();
        expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
        expect(create).toHaveBeenCalledExactlyOnceWith({ environment_id: firstEnvironment.id });
    });

    it('shows the selection when automatically using the sole environment fails', async () => {
        mockEnvironments([firstEnvironment]);
        let attempts = 0;
        server.use(
            http.post('/api/dataset/{dataset_id}/recording-environments', () => {
                attempts += 1;
                if (attempts === 1) return HttpResponse.json({ detail: [] }, { status: 500 });
                return HttpResponse.json(association, { status: 201 });
            })
        );
        renderGate();

        expect(await screen.findByText('Could not associate this environment. Please try again.')).toBeInTheDocument();
        await userEvent.click(screen.getByRole('button', { name: 'Use environment' }));
        expect(await screen.findByText(`Ready: ${association.id}`)).toBeInTheDocument();
        expect(attempts).toBe(2);
    });

    it('offers only environments with cameras, even if a camera-less environment is already associated', async () => {
        const user = userEvent.setup();
        const create = mockEnvironments(
            [firstEnvironment, { ...secondEnvironment, cameras: [] }, thirdEnvironment],
            [{ ...association, environment_id: secondEnvironment.id }]
        );
        renderGate();

        await user.click(await screen.findByRole('button', { name: /Select.* Environment/ }));

        expect(await screen.findByRole('option', { name: firstEnvironment.name })).toBeInTheDocument();
        expect(screen.getByRole('option', { name: thirdEnvironment.name })).toBeInTheDocument();
        expect(screen.queryByRole('option', { name: secondEnvironment.name })).not.toBeInTheDocument();
        expect(create).not.toHaveBeenCalled();
    });

    it('explains why recording is unavailable when no environment has cameras', async () => {
        const create = mockEnvironments([{ ...firstEnvironment, cameras: [] }]);
        renderGate();

        expect(await screen.findByText(/add a camera to an environment/i)).toBeInTheDocument();
        expect(screen.queryByRole('button', { name: 'Use environment' })).not.toBeInTheDocument();
        expect(create).not.toHaveBeenCalled();
    });

    it('keeps the selection open when association fails and allows retrying', async () => {
        const user = userEvent.setup();
        mockEnvironments([firstEnvironment, secondEnvironment]);
        let attempts = 0;
        server.use(
            http.post('/api/dataset/{dataset_id}/recording-environments', () => {
                attempts += 1;
                if (attempts === 1) return HttpResponse.json({ detail: [] }, { status: 500 });
                return HttpResponse.json(association, { status: 201 });
            })
        );
        renderGate();

        await user.click(await screen.findByRole('button', { name: /Select.* Environment/ }));
        await user.click(await screen.findByRole('option', { name: firstEnvironment.name }));
        await user.click(screen.getByRole('button', { name: 'Use environment' }));
        expect(await screen.findByText('Could not associate this environment. Please try again.')).toBeInTheDocument();
        expect(screen.queryByText(`Ready: ${association.id}`)).not.toBeInTheDocument();
        await user.click(screen.getByRole('button', { name: 'Use environment' }));
        expect(await screen.findByText(`Ready: ${association.id}`)).toBeInTheDocument();
        expect(attempts).toBe(2);
    });

    it('offers environment creation when the project has no environments', async () => {
        const create = mockEnvironments([]);
        renderGate();

        expect(await screen.findByRole('button', { name: 'Create environment' })).toHaveAttribute(
            'href',
            '/projects/project-1/environments/new'
        );
        expect(screen.queryByRole('button', { name: 'Use environment' })).not.toBeInTheDocument();
        expect(create).not.toHaveBeenCalled();
    });
});
