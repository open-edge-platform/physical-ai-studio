import { rs } from '@rstest/core';
import { act, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { SchemaModelExportJob } from '../../../api/openapi-spec';
import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { createQueryClient } from '../../../query-client/query-client';
import { getMockedModel } from '../../../test-utils/mocks/mock-model';
import {
    getMockedBackendExportDetail,
    getMockedCheckpoint,
    getMockedModelDetail,
} from '../../../test-utils/mocks/mock-model-detail';
import { getMockedModelExportJob } from '../../../test-utils/mocks/mock-model-export-job';
import { getMockedOptimizeModelJob } from '../../../test-utils/mocks/mock-optimize-model-job';
import { getMockedTrainJob } from '../../../test-utils/mocks/mock-train-job';
import { getMockedTrainJobPayload } from '../../../test-utils/mocks/mock-train-job-payload';
import { render } from '../../../test-utils/render';
import { JOBS_QUERY_KEY } from '../../jobs/use-job-cache';
import { ModelFormats } from './model-formats';

const model = getMockedModel();

describe('ModelFormats', () => {
    beforeEach(() => {
        server.use(
            http.get('/api/models/{model_id}', () => HttpResponse.json(getMockedModelDetail())),
            http.get('/api/system/devices/inference', () => HttpResponse.json([])),
            http.get('/api/jobs', () => HttpResponse.json([]))
        );
    });

    it('hides missing model formats and offers only available export actions', async () => {
        render(<ModelFormats model={model} />);
        const user = userEvent.setup();
        await user.click(await screen.findByRole('button', { name: 'Add model format' }));
        expect(screen.getByRole('dialog', { name: 'Add model format' })).toBeInTheDocument();
        expect(screen.getByRole('radiogroup', { name: 'Model format' })).toBeInTheDocument();
        expect(
            screen.getByText(
                'Export the stored checkpoint or create an optimized model format. Existing model formats stay unchanged.'
            )
        ).toBeInTheDocument();
        expect(screen.getByRole('radio', { name: /PyTorch/ })).toBeChecked();
        expect(screen.getByRole('radio', { name: /ONNX/ })).toBeInTheDocument();
        expect(screen.getAllByRole('radio').map((item) => item.getAttribute('value'))).toEqual([
            'torch',
            'openvino',
            'onnx',
        ]);
        expect(screen.queryByRole('radio', { name: /ExecuTorch/ })).not.toBeInTheDocument();
        expect(screen.queryByRole('region')).not.toBeInTheDocument();
        expect(screen.queryByText('Unavailable')).not.toBeInTheDocument();
    });

    it('opens the add-model-format dialog with the keyboard and restores focus on dismissal', async () => {
        render(<ModelFormats model={model} />);
        const user = userEvent.setup();
        const addModelFormat = await screen.findByRole('button', { name: 'Add model format' });
        await waitFor(() => expect(addModelFormat).toBeEnabled());
        expect(within(addModelFormat).getByText('Export to another inference backend')).toBeInTheDocument();
        await user.tab();
        expect(addModelFormat).toHaveFocus();
        await user.keyboard('{Enter}');
        expect(screen.getByRole('radio', { name: /ONNX/ })).toBeInTheDocument();
        await user.keyboard('{Escape}');
        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
        await waitFor(() => expect(addModelFormat).toHaveFocus());
    });

    it('does not request an export until confirmed and allows canceling the selection', async () => {
        const submitted = rs.fn();
        server.use(
            http.post('/api/models/{model_id}/exports/{backend}', () => {
                submitted();
                return HttpResponse.json(getMockedModelExportJob(), { status: 202 });
            })
        );
        render(<ModelFormats model={model} />);
        const user = userEvent.setup();
        await user.click(await screen.findByRole('button', { name: 'Add model format' }));
        await user.click(screen.getByRole('radio', { name: /ONNX/ }));
        expect(screen.getByRole('radio', { name: /ONNX/ })).toBeChecked();
        expect(screen.queryByLabelText('ONNX model format')).not.toBeInTheDocument();
        expect(submitted).not.toHaveBeenCalled();
        await user.click(screen.getByRole('button', { name: 'Cancel' }));
        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
        expect(submitted).not.toHaveBeenCalled();
    });

    it('excludes existing backends from the dialog', async () => {
        server.use(
            http.get('/api/models/{model_id}', () =>
                HttpResponse.json(getMockedModelDetail({ exports: [getMockedBackendExportDetail()] }))
            )
        );
        render(<ModelFormats model={model} />);
        const user = userEvent.setup();
        await user.click(await screen.findByRole('button', { name: 'Add model format' }));
        expect(screen.queryByRole('radio', { name: /PyTorch/ })).not.toBeInTheDocument();
        expect(screen.getByRole('radio', { name: /OpenVINO/ })).toBeChecked();
        expect(screen.getByRole('radio', { name: /ONNX/ })).toBeInTheDocument();
    });

    it.each(['Optimize', 'Add model format'])(
        'offers the right formats from %s and submits INT8 optimization',
        async (entryPoint) => {
            const optimized = rs.fn();
            const exported = rs.fn();
            server.use(
                http.get('/api/models/{model_id}', () =>
                    HttpResponse.json(
                        getMockedModelDetail({
                            exports: [getMockedBackendExportDetail({ type: 'openvino' })],
                            available_actions: [
                                { backend: 'openvino', operation: 'int8_sym' },
                                { backend: 'onnx', operation: 'export' },
                                { backend: 'executorch', operation: 'export' },
                            ],
                        })
                    )
                ),
                http.post('/api/models/{model_id}/optimize', ({ params }) => {
                    optimized(params.model_id);
                    return HttpResponse.json(getMockedOptimizeModelJob(), { status: 202 });
                }),
                http.post('/api/models/{model_id}/exports/{backend}', () => {
                    exported();
                    return HttpResponse.json(getMockedModelExportJob(), { status: 202 });
                })
            );
            render(<ModelFormats model={model} />);
            const user = userEvent.setup();
            const trigger = await screen.findByRole('button', { name: entryPoint });
            await waitFor(() => expect(trigger).toBeEnabled());
            await user.click(trigger);
            const dialog = screen.getByRole('dialog', { name: 'Add model format' });
            expect(within(dialog).getByRole('radio', { name: /OpenVINO · INT8/ })).toBeChecked();
            expect(
                within(dialog)
                    .getAllByRole('radio')
                    .map((item) => item.getAttribute('value'))
            ).toEqual(entryPoint === 'Optimize' ? ['openvino'] : ['openvino', 'onnx', 'executorch']);
            expect(within(dialog).queryByText('INT8 compresses weights, not activations.')).not.toBeInTheDocument();
            expect(optimized).not.toHaveBeenCalled();
            await user.click(within(dialog).getByRole('button', { name: 'Optimize to INT8' }));
            await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
            expect(optimized).toHaveBeenCalledExactlyOnceWith(model.id);
            expect(exported).not.toHaveBeenCalled();
        }
    );

    it('sorts model format cards by backend rather than API response order', async () => {
        server.use(
            http.get('/api/models/{model_id}', () =>
                HttpResponse.json(
                    getMockedModelDetail({
                        exports: ['executorch', 'onnx', 'torch', 'openvino'].map((type) =>
                            getMockedBackendExportDetail({ type })
                        ),
                        available_actions: [],
                    })
                )
            )
        );
        render(<ModelFormats model={model} />);
        await screen.findByRole('region', { name: 'PyTorch model format' });
        expect(screen.getAllByRole('region').map((card) => card.getAttribute('aria-label'))).toEqual([
            'PyTorch model format',
            'OpenVINO model format',
            'ONNX model format',
            'ExecuTorch model format',
        ]);
    });

    it.each(['completed', 'canceled'] as const)(
        'offers the backend again after a %s job without reviving older failures',
        async (status) => {
            server.use(
                http.get('/api/models/{model_id}', () =>
                    HttpResponse.json(getMockedModelDetail({ exports: [getMockedBackendExportDetail()] }))
                ),
                http.get('/api/jobs', () =>
                    HttpResponse.json([
                        getMockedModelExportJob({
                            id: 'old-failed-job',
                            status: 'failed',
                            created_at: '2026-11-18T10:00:00Z',
                            payload: {
                                model_id: 'model-1',
                                backend: 'onnx',
                                operation: 'export',
                                cancellation_requested: false,
                            },
                        }),
                        getMockedModelExportJob({
                            status,
                            created_at: '2026-11-19T10:00:00Z',
                            payload: {
                                model_id: 'model-1',
                                backend: 'onnx',
                                operation: 'export',
                                cancellation_requested: false,
                            },
                        }),
                    ])
                )
            );
            render(<ModelFormats model={model} />);
            await waitFor(() => expect(screen.getByRole('button', { name: 'Add model format' })).toBeEnabled());
            expect(screen.getByRole('region', { name: 'PyTorch model format' })).toBeInTheDocument();
            expect(screen.queryByRole('region', { name: 'ONNX model format' })).not.toBeInTheDocument();
            expect(screen.queryByText(/Refreshing model format/)).not.toBeInTheDocument();
            await userEvent.setup().click(screen.getByRole('button', { name: 'Add model format' }));
            expect(screen.getByRole('radio', { name: /ONNX/ })).toBeInTheDocument();
        }
    );

    it('can request a new export when a previous job for that backend completed', async () => {
        const oldJob = getMockedModelExportJob({ status: 'completed', message: 'Old export created' });
        let accept: () => void = () => undefined;
        const accepted = new Promise<void>((resolve) => {
            accept = resolve;
        });
        let jobs = [oldJob];
        server.use(
            http.get('/api/jobs', () => HttpResponse.json(jobs)),
            http.post('/api/models/{model_id}/exports/{backend}', async () => {
                await accepted;
                jobs = [getMockedModelExportJob({ id: 'new-export-job', created_at: '2026-11-19T11:00:00Z' }), oldJob];
                return HttpResponse.json(jobs[0], { status: 202 });
            })
        );
        render(<ModelFormats model={model} />);
        const user = userEvent.setup();
        await waitFor(() => expect(screen.getByRole('button', { name: 'Add model format' })).toBeEnabled());
        await user.click(screen.getByRole('button', { name: 'Add model format' }));
        await user.click(screen.getByRole('button', { name: 'Export model' }));
        expect(within(screen.getByRole('dialog')).getByRole('status')).toHaveTextContent('Requesting export');
        await act(async () => {
            accept();
        });
        const card = await screen.findByRole('region', { name: 'PyTorch model format' });
        expect(await within(card).findByText('Export queued')).toBeInTheDocument();
        expect(within(card).queryByText(/Old export created/)).not.toBeInTheDocument();
    });

    it('immediately shows only the requested model format, then follows its job to completion', async () => {
        let accept: () => void = () => undefined;
        const accepted = new Promise<void>((resolve) => {
            accept = resolve;
        });
        let jobs: SchemaModelExportJob[] = [];
        const submitted = rs.fn();
        server.use(
            http.get('/api/jobs', () => HttpResponse.json(jobs)),
            http.post('/api/models/{model_id}/exports/{backend}', async ({ params }) => {
                submitted(params);
                await accepted;
                jobs = [getMockedModelExportJob()];
                return HttpResponse.json(jobs[0], { status: 202 });
            })
        );
        const queryClient = createQueryClient();
        render(<ModelFormats model={model} />, { queryClient });
        const user = userEvent.setup();
        await user.click(await screen.findByRole('button', { name: 'Add model format' }));
        await user.click(screen.getByRole('button', { name: 'Export model' }));
        const dialog = screen.getByRole('dialog', { name: 'Add model format' });
        expect(within(dialog).getByRole('status')).toHaveTextContent('Requesting export');
        expect(within(dialog).getByRole('button', { name: /Export model/ })).toBeDisabled();
        expect(within(dialog).getByRole('button', { name: 'Cancel' })).toBeDisabled();
        expect(within(dialog).getByRole('radio', { name: /ONNX/ })).toBeDisabled();
        await user.keyboard('{Escape}');
        expect(dialog).toBeInTheDocument();
        const card = await screen.findByLabelText('PyTorch model format');
        expect(card).toHaveAttribute('aria-busy', 'true');
        expect(screen.queryByLabelText('ONNX model format')).not.toBeInTheDocument();
        expect(screen.getByLabelText('Add model format', { selector: 'button' })).toBeDisabled();
        expect(submitted).toHaveBeenCalledWith({ model_id: 'model-1', backend: 'torch' });
        await act(async () => {
            accept();
        });
        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
        expect(await screen.findByText('Export queued')).toBeInTheDocument();
        act(() => {
            queryClient.setQueryData(JOBS_QUERY_KEY, [getMockedModelExportJob({ status: 'running', progress: 40 })]);
        });
        await waitFor(() => expect(within(card).getByRole('status')).toHaveTextContent('Exporting model'));
        expect(card).toHaveAttribute('aria-busy', 'true');
        expect(within(card).queryByRole('progressbar')).not.toBeInTheDocument();
        expect(within(card).queryByText('Size')).not.toBeInTheDocument();

        act(() => {
            queryClient.setQueryData(
                ['get', '/api/models/{model_id}', { params: { path: { model_id: model.id } } }],
                getMockedModelDetail({
                    exports: [getMockedBackendExportDetail()],
                })
            );
            queryClient.setQueryData(JOBS_QUERY_KEY, [getMockedModelExportJob({ status: 'completed', progress: 100 })]);
        });
        expect(await screen.findByRole('button', { name: 'Actions for PyTorch Original' })).toBeInTheDocument();
        expect(within(card).queryByRole('progressbar')).not.toBeInTheDocument();
        expect(card).toHaveAttribute('aria-busy', 'false');
        expect(within(card).getByText('Size')).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Add model format' })).toBeEnabled();
    });

    it('scopes an existing export to its backend and model', async () => {
        server.use(
            http.get('/api/jobs', () =>
                HttpResponse.json([
                    getMockedModelExportJob({ status: 'running' }),
                    getMockedModelExportJob({
                        id: 'other-model-job',
                        status: 'running',
                        payload: {
                            model_id: 'other-model',
                            backend: 'onnx',
                            operation: 'export',
                            cancellation_requested: false,
                        },
                    }),
                ])
            )
        );
        render(<ModelFormats model={model} />);
        const card = await screen.findByRole('region', { name: 'PyTorch model format' });
        expect(within(card).getByRole('button', { name: 'Cancel export' })).toBeInTheDocument();
        expect(screen.queryByRole('region', { name: 'ONNX model format' })).not.toBeInTheDocument();
        expect(screen.queryByRole('region', { name: 'OpenVINO model format' })).not.toBeInTheDocument();
    });

    it.each(['pending', 'running', 'failed'] as const)(
        'shows the background-export treatment only for active jobs (%s)',
        async (status) => {
            server.use(http.get('/api/jobs', () => HttpResponse.json([getMockedModelExportJob({ status })])));
            render(<ModelFormats model={model} />);
            const card = await screen.findByRole('region', { name: 'PyTorch model format' });
            const isActive = status === 'pending' || status === 'running';
            expect(card).toHaveAttribute('aria-busy', String(isActive));
            expect(within(card).queryByRole('progressbar')).not.toBeInTheDocument();
            if (isActive) {
                expect(within(card).queryByText('Size')).not.toBeInTheDocument();
                expect(within(card).getByRole('button', { name: 'Cancel export' })).toBeEnabled();
            } else {
                expect(within(card).getByText('Size')).toBeInTheDocument();
                expect(within(card).getByRole('button', { name: 'Retry export' })).toBeEnabled();
            }
        }
    );

    it('keeps existing exports visible even when the latest export job was canceled', async () => {
        server.use(
            http.get('/api/models/{model_id}', () =>
                HttpResponse.json(getMockedModelDetail({ exports: [getMockedBackendExportDetail()] }))
            ),
            http.get('/api/jobs', () => HttpResponse.json([getMockedModelExportJob({ status: 'canceled' })]))
        );
        render(<ModelFormats model={model} />);
        const card = await screen.findByRole('region', { name: 'PyTorch model format' });
        expect(within(card).getByRole('button', { name: 'Actions for PyTorch Original' })).toBeEnabled();
        expect(within(card).queryByRole('button', { name: 'Retry export' })).not.toBeInTheDocument();
        expect(card).toHaveAttribute('aria-busy', 'false');
    });

    it.each(['torch', 'openvino'] as const)('keeps a partial %s export visible and retryable', async (backend) => {
        const label = backend === 'torch' ? 'PyTorch' : 'OpenVINO';
        const submitted = rs.fn();
        let jobs: SchemaModelExportJob[] = [];
        server.use(
            http.get('/api/jobs', () => HttpResponse.json(jobs)),
            http.get('/api/models/{model_id}', () =>
                HttpResponse.json(
                    getMockedModelDetail({
                        model: getMockedModel({ available_backends: ['onnx'] }),
                        exports: [
                            getMockedBackendExportDetail({ type: backend, size_bytes: 0, file_count: 0, variants: [] }),
                            getMockedBackendExportDetail({ type: 'onnx' }),
                        ],
                        available_actions: [{ backend, operation: 'export' }],
                    })
                )
            ),
            http.post('/api/models/{model_id}/exports/{backend}', ({ params }) => {
                submitted(params.backend);
                jobs = [
                    getMockedModelExportJob({
                        payload: { model_id: 'model-1', backend, operation: 'export', cancellation_requested: false },
                    }),
                ];
                return HttpResponse.json(jobs[0], { status: 202 });
            })
        );
        render(<ModelFormats model={model} />);
        const card = await screen.findByRole('region', { name: `${label} model format` });
        expect(within(card).getByRole('status')).toHaveTextContent('Export failed');
        expect(within(card).getByText('Size')).toBeInTheDocument();
        expect(within(card).queryByRole('button', { name: /Actions for/ })).not.toBeInTheDocument();
        expect(within(card).queryByRole('button', { name: /Download/ })).not.toBeInTheDocument();
        expect(within(card).queryByRole('button', { name: /runtime export/ })).not.toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Actions for ONNX Original' })).toBeEnabled();
        await waitFor(() => expect(within(card).getByRole('button', { name: 'Retry export' })).toBeEnabled());
        await userEvent.setup().click(within(card).getByRole('button', { name: 'Retry export' }));
        expect(await within(card).findByText('Export queued')).toBeInTheDocument();
        expect(card).toHaveAttribute('aria-busy', 'true');
        expect(submitted).toHaveBeenCalledWith(backend);
    });

    it('keeps existing model formats usable while another backend exports', async () => {
        server.use(
            http.get('/api/models/{model_id}', () =>
                HttpResponse.json(
                    getMockedModelDetail({
                        exports: [getMockedBackendExportDetail({ type: 'onnx' })],
                    })
                )
            ),
            http.get('/api/jobs', () => HttpResponse.json([getMockedModelExportJob({ status: 'running' })]))
        );
        render(<ModelFormats model={model} />);
        const card = await screen.findByRole('region', { name: 'ONNX model format' });
        expect(within(card).getByRole('button', { name: 'Actions for ONNX Original' })).toBeEnabled();
        expect(within(card).queryByRole('status')).not.toBeInTheDocument();
        expect(card).toHaveAttribute('aria-busy', 'false');
        expect(await screen.findByRole('region', { name: 'PyTorch model format' })).toHaveAttribute(
            'aria-busy',
            'true'
        );
    });

    it('does not offer an export when no backend is available', async () => {
        server.use(
            http.get('/api/models/{model_id}', () => HttpResponse.json(getMockedModelDetail({ available_actions: [] })))
        );
        render(<ModelFormats model={model} />);
        expect(await screen.findByText('No exported model formats are available for this model.')).toBeInTheDocument();
        expect(screen.queryByRole('button', { name: 'Add model format' })).not.toBeInTheDocument();
    });

    it('blocks new exports and offers recovery if job status cannot be loaded', async () => {
        server.use(http.get('/api/jobs', () => HttpResponse.error()));
        render(<ModelFormats model={model} />);
        expect(await screen.findByText('Unable to load export status.')).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Add model format' })).toBeDisabled();
        server.use(http.get('/api/jobs', () => HttpResponse.json([])));
        await userEvent.setup().click(screen.getByRole('button', { name: 'Retry job status' }));
        await waitFor(() => expect(screen.getByRole('button', { name: 'Add model format' })).toBeEnabled());
    });

    it('keeps a failed request in the dialog and on its own card and allows retrying', async () => {
        server.use(
            http.post('/api/models/{model_id}/exports/{backend}', () =>
                HttpResponse.json(
                    { detail: [{ loc: [], msg: 'Checkpoint unavailable', type: 'value_error' }] },
                    { status: 422 }
                )
            )
        );
        render(<ModelFormats model={model} />);
        const user = userEvent.setup();
        await user.click(await screen.findByRole('button', { name: 'Add model format' }));
        await user.click(screen.getByRole('radio', { name: /ONNX/ }));
        await user.click(screen.getByRole('button', { name: 'Export model' }));
        const dialog = screen.getByRole('dialog', { name: 'Add model format' });
        expect(await within(dialog).findByRole('alert')).toHaveTextContent('Checkpoint unavailable');
        expect(within(dialog).getByRole('button', { name: 'Export model' })).toBeEnabled();
        expect(within(dialog).getByRole('radio', { name: /ONNX/ })).toBeChecked();
        await user.click(within(dialog).getByRole('button', { name: 'Cancel' }));
        const card = await screen.findByRole('region', { name: 'ONNX model format' });
        expect(await within(card).findByRole('alert')).toHaveTextContent('Checkpoint unavailable');
        expect(within(card).getByRole('button', { name: 'Retry export' })).toBeEnabled();
        expect(card).toHaveAttribute('aria-busy', 'false');
        expect(screen.queryByRole('region', { name: 'PyTorch model format' })).not.toBeInTheDocument();
        await waitFor(() => expect(screen.getByRole('button', { name: 'Add model format' })).toBeEnabled());
    });

    it('retries the selected backend in the dialog and closes only after the request succeeds', async () => {
        let jobs: SchemaModelExportJob[] = [];
        const submitted = rs.fn();
        server.use(
            http.get('/api/jobs', () => HttpResponse.json(jobs)),
            http.post('/api/models/{model_id}/exports/{backend}', ({ params }) => {
                submitted(params.backend);
                if (submitted.mock.calls.length === 1) {
                    return HttpResponse.json(
                        { detail: [{ loc: [], msg: 'Please try again', type: 'value_error' }] },
                        { status: 422 }
                    );
                }
                jobs = [getMockedModelExportJob()];
                return HttpResponse.json(jobs[0], { status: 202 });
            })
        );
        render(<ModelFormats model={model} />);
        const user = userEvent.setup();
        await user.click(await screen.findByRole('button', { name: 'Add model format' }));
        await user.click(screen.getByRole('button', { name: 'Export model' }));
        const dialog = screen.getByRole('dialog');
        expect(await within(dialog).findByRole('alert')).toHaveTextContent('Please try again');
        expect(within(dialog).getByRole('radio', { name: /PyTorch/ })).toBeChecked();
        await user.click(within(dialog).getByRole('button', { name: 'Export model' }));
        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
        expect(submitted.mock.calls).toEqual([['torch'], ['torch']]);
        const card = await screen.findByRole('region', { name: 'PyTorch model format' });
        expect(within(card).getByRole('status')).toHaveTextContent('Export queued');
    });

    it('distills a selected milestone and blocks conflicting jobs', async () => {
        const source = getMockedCheckpoint({ can_distill: true });
        const final = getMockedCheckpoint({ id: 'step-300', is_default: true, kind: 'final', label: 'Final' });
        const job = getMockedTrainJob({
            payload: getMockedTrainJobPayload({
                distillation: { model_id: 'model-1', checkpoint_id: source.id },
            }),
        });
        const requests: unknown[] = [];
        server.use(
            http.get('/api/models/{model_id}', () =>
                HttpResponse.json(getMockedModelDetail({ checkpoints: [source, final] }))
            ),
            http.get('/api/jobs', () => HttpResponse.json(requests.length ? [job] : [])),
            http.post('/api/models/{model_id}/checkpoints/{checkpoint_id}/distill', async ({ params, request }) => {
                requests.push([params.checkpoint_id, await request.json()]);
                return HttpResponse.json(job, { status: 202 });
            })
        );
        render(<ModelFormats model={model} />);
        const user = userEvent.setup();
        await user.click(await screen.findByRole('button', { name: /Checkpoint/i }));
        expect(screen.queryByRole('button', { name: 'Distill with SnapFlow' })).not.toBeInTheDocument();
        await user.click(await screen.findByRole('option', { name: /50%/ }));
        await user.click(await screen.findByRole('button', { name: 'Distill with SnapFlow' }));
        const input = await screen.findByRole('textbox', { name: 'Distillation epochs' });
        await user.clear(input);
        await user.type(input, '5');
        await user.tab();
        await user.click(screen.getByRole('button', { name: 'Start distillation' }));
        expect(await screen.findByText(/SnapFlow distillation queued/)).toBeInTheDocument();
        expect(requests).toEqual([['step-150', { epochs: 5 }]]);
        expect(screen.getByRole('button', { name: 'Delete checkpoint' })).toBeDisabled();
        expect(screen.getByRole('button', { name: 'Add model format' })).toBeDisabled();
    });

    it('shows distillation metrics for the selected child, not the original run', async () => {
        const child = getMockedCheckpoint({
            id: 'step-150-snapflow-123',
            method: 'snapflow',
            distillation_job_id: 'job-1',
            parent_checkpoint_id: 'step-150',
        });
        const requests: (string | null)[] = [];
        server.use(
            http.get('/api/models/{model_id}', () => HttpResponse.json(getMockedModelDetail({ checkpoints: [child] })))
        );
        class MetricsSource extends EventTarget {
            close = rs.fn();
            constructor(url: string) {
                super();
                requests.push(new URL(url).searchParams.get('checkpoint_id'));
            }
        }
        rs.stubGlobal('EventSource', MetricsSource);
        try {
            render(<ModelFormats model={model} />);
            const user = userEvent.setup();
            await user.click(await screen.findByRole('button', { name: 'View distillation metrics' }));
            await waitFor(() => expect(requests).toContain(child.id));
        } finally {
            rs.unstubAllGlobals();
        }
    });

    it('switches between saved checkpoints, scopes exports by checkpoint_id, and deletes non-default checkpoints', async () => {
        const exportRequests: Array<{ backend: string; checkpointId: string | null }> = [];
        const deletedCheckpoints: string[] = [];
        let checkpoints = [
            getMockedCheckpoint(),
            getMockedCheckpoint({
                id: 'step-300-snapflow',
                label: 'Final (SnapFlow) (epoch 6, step 300)',
                kind: 'final' as const,
                is_default: true,
                epoch: 6,
                step: 300,
                percentage: null,
                method: 'snapflow' as const,
                parent_checkpoint_id: 'step-150',
                size_bytes: 60 * 1024 ** 2,
                created_at: '2026-04-01T12:10:00Z',
                exports: [getMockedBackendExportDetail({ type: 'openvino' })],
            }),
        ];

        server.use(
            http.get('/api/models/{model_id}', () =>
                HttpResponse.json(
                    getMockedModelDetail({
                        exports: [getMockedBackendExportDetail({ type: 'openvino' })],
                        default_checkpoint_id: 'step-300-snapflow',
                        checkpoints,
                    })
                )
            ),
            http.post('/api/models/{model_id}/exports/{backend}', ({ params, request }) => {
                const checkpointId = new URL(request.url).searchParams.get('checkpoint_id');
                exportRequests.push({ backend: params.backend, checkpointId });
                return HttpResponse.json(
                    getMockedModelExportJob({
                        payload: {
                            model_id: 'model-1',
                            checkpoint_id: checkpointId,
                            backend: 'torch',
                            operation: 'export',
                            cancellation_requested: false,
                        },
                    }),
                    { status: 202 }
                );
            }),
            http.delete('/api/models/{model_id}/checkpoints/{checkpoint_id}', ({ params }) => {
                deletedCheckpoints.push(params.checkpoint_id);
                checkpoints = checkpoints.filter((item) => item.id !== params.checkpoint_id);
                return new HttpResponse(null, { status: 204 });
            })
        );

        render(<ModelFormats model={model} />);
        const user = userEvent.setup();

        // Default checkpoint is selected initially and cannot be deleted.
        expect(await screen.findByRole('region', { name: 'OpenVINO model format' })).toBeInTheDocument();
        expect(screen.queryByRole('button', { name: 'Delete checkpoint' })).not.toBeInTheDocument();

        // Switch to the 50% milestone checkpoint.
        await user.click(screen.getByRole('button', { name: /Checkpoint/i }));
        await user.click(await screen.findByRole('option', { name: /50% \(epoch 3, step 150\)/ }));

        expect(screen.queryByRole('region', { name: 'OpenVINO model format' })).not.toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Delete checkpoint' })).toBeEnabled();

        // Exports follow the selection, not the model default.
        await user.click(screen.getByRole('button', { name: 'Add model format' }));
        await user.click(screen.getByRole('button', { name: 'Export model' }));
        await waitFor(() => expect(exportRequests).toEqual([{ backend: 'torch', checkpointId: 'step-150' }]));

        // Deleting the non-default checkpoint requires confirmation, then returns to the default checkpoint.
        await user.click(screen.getByRole('button', { name: 'Delete checkpoint' }));
        expect(deletedCheckpoints).toEqual([]);
        const confirmDialog = await screen.findByRole('dialog', { name: 'Delete checkpoint' });
        await user.click(within(confirmDialog).getByRole('button', { name: 'Delete' }));
        await waitFor(() => expect(deletedCheckpoints).toEqual(['step-150']));
        expect(await screen.findByRole('region', { name: 'OpenVINO model format' })).toBeInTheDocument();
    });
});
