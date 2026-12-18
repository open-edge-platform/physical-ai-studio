import { rs } from '@rstest/core';
import { screen } from '@testing-library/react';
import { HttpResponse } from 'msw';

import { SchemaEnvironmentWithRelations } from '../../../api/openapi-spec';
import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { getMockedEnvironment } from '../../../test-utils/mocks/mock-environment';
import { getMockedModel } from '../../../test-utils/mocks/mock-model';
import { getMockedRecordingEnvironment } from '../../../test-utils/mocks/mock-recording-environment';
import { render } from '../../../test-utils/render';
import { InferencePage } from './inference-page';

rs.mock('../../runtime-session/runtime-session-provider', () => ({
    environmentDraft: (environment: SchemaEnvironmentWithRelations) => environment,
    RuntimeSessionProvider: ({ environment }: { environment: SchemaEnvironmentWithRelations | null }) => (
        <div data-testid='runtime-session' data-environment-id={environment?.id ?? 'none'} />
    ),
}));

it.each([
    { environments: [], expected: 'none' },
    { environments: ['environment-2'], expected: 'environment-2' },
    { environments: ['environment-1', 'environment-2'], expected: 'none' },
])('starts inference with $expected for associations $environments', async ({ environments, expected }) => {
    server.use(
        http.get('/api/models/{model_id}', () =>
            HttpResponse.json({ model: getMockedModel(), exports: [], training_summary: null, hparams: null })
        ),
        http.get('/api/dataset/{dataset_id}/recording-environments', () =>
            HttpResponse.json(environments.map((id) => getMockedRecordingEnvironment({ id, environment_id: id })))
        ),
        http.get('/api/projects/{project_id}/environments/{environment_id}', ({ params }) =>
            HttpResponse.json(getMockedEnvironment({ id: params.environment_id }))
        )
    );

    render(<InferencePage />, {
        route: '/projects/project-1/models/model-1/inference/openvino',
        path: '/projects/:project_id/models/:model_id/inference/:backend',
    });

    expect(await screen.findByTestId('runtime-session')).toHaveAttribute('data-environment-id', expected);
});
