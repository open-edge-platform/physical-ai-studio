import { rs } from '@rstest/core';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { getMockedExportVariant } from '../../../test-utils/mocks/mock-export-variant';
import { getMockedModelDetailResponse } from '../../../test-utils/mocks/mock-model-detail-response';
import { render } from '../../../test-utils/render';
import { DatasetEvaluationPage } from './dataset-evaluation-page';
import { StartDatasetEvaluationDialog } from './start-dataset-evaluation-dialog';

rs.mock('../../../components/app-footer/app-footer', () => ({
    AppFooter: () => null,
}));

describe('StartDatasetEvaluationDialog', () => {
    it('pre-selects the first episode and submits the chosen INT8 variant', async () => {
        const detail = getMockedModelDetailResponse();
        detail.model = {
            ...detail.model,
            id: 'model-1',
            project_id: 'project-1',
            dataset_id: 'ds-1',
            available_backends: ['openvino'],
        };
        detail.exports[0].variants = [getMockedExportVariant(), getMockedExportVariant({ id: 'int8' })];

        let submittedBody: unknown = null;
        server.use(
            http.get('/api/projects/{project_id}', () =>
                HttpResponse.json({
                    id: 'project-1',
                    name: 'Bench',
                    datasets: [{ id: 'ds-1', name: 'Demo DS', path: '/tmp/ds', project_id: 'project-1' }],
                } as never)
            ),
            http.get('/api/dataset/{dataset_id}/episodes', () =>
                HttpResponse.json([
                    { episode_index: 0, length: 40, tasks: ['pick cup'] },
                    { episode_index: 1, length: 50, tasks: ['place cup'] },
                ] as never)
            ),
            http.get('/api/models/{model_id}', () => HttpResponse.json(detail)),
            http.get('/api/policies/backends', () => HttpResponse.json({ act: ['openvino'] })),
            http.get('/api/system/devices/inference', () =>
                HttpResponse.json([{ type: 'cpu', name: 'CPU', backend: 'openvino', device: 'CPU' }])
            ),
            http.post('/api/models/{model_id}/evaluations', async ({ request }) => {
                submittedBody = await request.json();
                return HttpResponse.json({ id: 'run-1' } as never, { status: 202 });
            })
        );

        const user = userEvent.setup();
        render(<StartDatasetEvaluationDialog model={detail.model} close={() => {}} />, {
            path: '*',
            route: '/projects/project-1/models',
        });

        await user.click(await screen.findByRole('button', { name: /Model format/ }));
        await user.click(await screen.findByRole('option', { name: 'INT8' }));
        await waitFor(() => expect(screen.getByRole('button', { name: 'Start inspection' })).toBeEnabled());
        await user.click(screen.getByRole('button', { name: 'Start inspection' }));

        await waitFor(() =>
            expect(submittedBody).toMatchObject({
                dataset_id: 'ds-1',
                episode_indices: [0],
                backend: 'openvino',
                device: 'CPU',
                variant: 'int8',
            })
        );
    });
});

describe('DatasetEvaluationPage', () => {
    it('shows the failure alert instead of an endless spinner when a run fails before any episode finishes', async () => {
        server.use(
            http.get('/api/models/{model_id}/evaluations/{run_id}', () =>
                HttpResponse.json({
                    id: 'run-1',
                    model_id: 'model-1',
                    project_id: 'project-1',
                    dataset_id: 'ds-1',
                    dataset_name: 'Demo DS',
                    model_name: 'Pi0.5',
                    policy: 'pi05',
                    backend: 'openvino',
                    device: 'CPU',
                    variant: 'original',
                    frame_stride: 10,
                    episode_indices: [0],
                    status: 'failed',
                    progress: 0,
                    frames_done: 0,
                    frames_total: 10,
                    error: 'Model expects camera top',
                    created_at: '2026-12-05T00:00:00Z',
                    completed_at: '2026-12-05T00:00:01Z',
                    size_bytes: 0,
                    introspection: {
                        sources: [],
                        num_layers: 0,
                        num_heads: 0,
                        default_layers: null,
                        supports_modality: false,
                        supports_tokens: false,
                        supports_live_toggle: false,
                    },
                    episodes: [],
                })
            )
        );

        render(<DatasetEvaluationPage />, {
            path: '/projects/:project_id/models/:model_id/evaluations/:run_id',
            route: '/projects/project-1/models/model-1/evaluations/run-1',
        });

        expect(await screen.findByText(/Inspection failed: Model expects camera top/)).toBeInTheDocument();
        expect(screen.queryByRole('progressbar')).not.toBeInTheDocument();
    });
});
