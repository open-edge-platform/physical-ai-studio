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

    it('defaults to torch when only onnx and torch exports exist and disables Start when no exports exist', async () => {
        const detail = getMockedModelDetailResponse();
        detail.model = {
            ...detail.model,
            id: 'model-2',
            project_id: 'project-1',
            dataset_id: 'ds-1',
            available_backends: ['onnx', 'torch'],
        };
        detail.exports = [
            { type: 'onnx', variants: [getMockedExportVariant()] } as never,
            { type: 'torch', variants: [getMockedExportVariant()] } as never,
        ];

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
                HttpResponse.json([{ episode_index: 0, length: 40, tasks: ['pick cup'] }] as never)
            ),
            http.get('/api/models/{model_id}', () => HttpResponse.json(detail)),
            http.get('/api/policies/backends', () => HttpResponse.json({ act: ['torch'] })),
            http.get('/api/system/devices/inference', () =>
                HttpResponse.json([{ type: 'cpu', name: 'CPU', backend: 'torch', device: 'cpu' }])
            ),
            http.post('/api/models/{model_id}/evaluations', async ({ request }) => {
                submittedBody = await request.json();
                return HttpResponse.json({ id: 'run-2' } as never, { status: 202 });
            })
        );

        const user = userEvent.setup();
        const { unmount } = render(<StartDatasetEvaluationDialog model={detail.model} close={() => {}} />, {
            path: '*',
            route: '/projects/project-1/models',
        });

        await waitFor(() => expect(screen.getByRole('button', { name: 'Start inspection' })).toBeEnabled());
        await user.click(screen.getByRole('button', { name: 'Start inspection' }));
        await waitFor(() => expect(submittedBody).toMatchObject({ backend: 'torch', device: 'cpu' }));
        unmount();

        // Model with zero exports must keep Start disabled even if a CPU device exists.
        const emptyDetail = { ...detail, model: { ...detail.model, available_backends: [] }, exports: [] };
        server.use(http.get('/api/models/{model_id}', () => HttpResponse.json(emptyDetail)));
        render(<StartDatasetEvaluationDialog model={emptyDetail.model} close={() => {}} />, {
            path: '*',
            route: '/projects/project-1/models',
        });
        await screen.findByText(/#0 \(40 frames\)/);
        expect(screen.getByRole('button', { name: 'Start inspection' })).toBeDisabled();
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

    it.each([false, true])('hides results if the episode is unavailable or stale (stale: %s)', async (stale) => {
        server.use(
            http.get('/api/models/{model_id}/evaluations/{run_id}', () =>
                HttpResponse.json({
                    id: 'run-missing-ep',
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
                    status: 'completed',
                    progress: 1,
                    frames_done: 1,
                    frames_total: 1,
                    error: null,
                    created_at: '2026-12-05T00:00:00Z',
                    completed_at: '2026-12-05T00:00:01Z',
                    size_bytes: 100,
                    introspection: {
                        sources: [],
                        num_layers: 0,
                        num_heads: 0,
                        default_layers: null,
                        supports_modality: false,
                        supports_tokens: false,
                    },
                    episodes: [
                        {
                            episode_index: 0,
                            length: 10,
                            fps: 30,
                            tasks: ['pick'],
                            evaluated_frames: 1,
                            mae: 0.1,
                            rmse: 0.1,
                            max_frame_mae: 0.1,
                            worst_frame_index: 0,
                            size_bytes: 100,
                        },
                    ],
                })
            ),
            http.get('/api/dataset/{dataset_id}/episodes/{episode_index}', () =>
                HttpResponse.json(
                    stale
                        ? {
                              episode_index: 0,
                              fps: 30,
                              length: 10,
                              tasks: ['edited task'],
                              actions: [],
                              action_keys: ['j0'],
                              videos: {},
                          }
                        : null
                )
            ),
            http.post('/api/models/{model_id}/evaluations/{run_id}/episodes/{episode_index}', () =>
                HttpResponse.json({
                    run_id: 'run-missing-ep',
                    episode_index: 0,
                    fps: 30,
                    length: 10,
                    action_keys: ['j0'],
                    cameras: ['top'],
                    tasks: ['pick'],
                    introspection: {
                        sources: [],
                        num_layers: 0,
                        num_heads: 0,
                        default_layers: null,
                        supports_modality: false,
                        supports_tokens: false,
                    },
                    frames: [],
                    attention: {},
                    dataset_stale: stale,
                })
            )
        );

        render(<DatasetEvaluationPage />, {
            path: '/projects/:project_id/models/:model_id/evaluations/:run_id',
            route: '/projects/project-1/models/model-1/evaluations/run-missing-ep',
        });

        const message = stale
            ? /The dataset changed after this inspection/
            : /Could not load episode #0 inspection data/;
        expect(await screen.findByText(message)).toBeInTheDocument();
        expect(screen.queryByText('edited task')).not.toBeInTheDocument();
        expect(screen.queryByRole('progressbar')).not.toBeInTheDocument();
    });
});
