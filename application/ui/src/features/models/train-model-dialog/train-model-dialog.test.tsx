import { act, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { SchemaModel } from '../../../api/openapi-spec';
import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { createQueryClient } from '../../../query-client/query-client';
import { getMockedDataset } from '../../../test-utils/mocks/mock-dataset';
import { getMockedDeviceInfo } from '../../../test-utils/mocks/mock-device-info';
import { getMockedEpisode } from '../../../test-utils/mocks/mock-episode';
import { getMockedRemoteTrainer } from '../../../test-utils/mocks/mock-remote-trainer';
import { getMockedRerunSettings } from '../../../test-utils/mocks/mock-settings';
import { getMockedTrainJob } from '../../../test-utils/mocks/mock-train-job';
import { getMockedTrainJobPayload } from '../../../test-utils/mocks/mock-train-job-payload';
import { render } from '../../../test-utils/render';
import { TrainModelDialog } from './train-model-dialog';

const projectId = 'b8b28d4f-e78f-48ad-afb8-03d060178a3c';
const remoteTrainerId = '16ea95a7-6f49-4c19-b22b-91cf89f8d34b';
const datasetId = '9f4e20fb-7dd8-4d2c-b207-a6d554311a12';

const remoteTrainer = {
    id: remoteTrainerId,
    name: 'managed-trainer',
    connection_mode: 'direct' as const,
    url: 'https://trainer.example.test/api',
    connection: { connection_mode: 'direct' as const, url: 'https://trainer.example.test/api' },
    created_at: '2026-07-14T12:00:00Z',
};

const healthyRemoteTrainer = {
    remote_trainer_id: remoteTrainerId,
    status: 'healthy' as const,
    checked_at: '2026-07-16T12:00:00Z',
    latency_ms: 24,
    devices: [],
    reason_code: null,
};

const baseModel = {
    id: '9340adfd-9632-4c54-8acd-8304f9dfda91',
    name: 'Test model',
    dataset_id: datasetId,
    policy: 'act',
} as SchemaModel;

const testDataset = getMockedDataset({ id: datasetId, name: 'Test dataset', project_id: projectId });
const otherDataset = getMockedDataset({ id: 'other-dataset', name: 'Other dataset', project_id: projectId });

const mockProjectWithRemoteTrainer = (datasets = [testDataset, otherDataset]) => {
    server.use(
        http.get('/api/projects/{project_id}', () =>
            HttpResponse.json({
                id: projectId,
                name: 'Test project',
                datasets,
            })
        ),
        http.get('/api/system/devices/training', () =>
            HttpResponse.json({ mode: 'local', remote_available: true, devices: [] })
        ),
        http.get('/api/remote-trainers', () => HttpResponse.json([remoteTrainer])),
        http.get('/api/jobs', () => HttpResponse.json([])),
        http.get('/api/settings', () =>
            HttpResponse.json({
                video_recording: {
                    preset: null,
                },
                trainer: {
                    request_timeout_s: 30,
                    download_read_timeout_s: 120,
                    stream_reconnect_max_s: 900,
                    stream_reconnect_backoff_max_s: 30,
                },
                huggingface: { hf_token: null },
                ssh: {
                    connect_timeout_s: 10,
                    command_timeout_s: 15,
                    preflight_timeout_s: 30,
                    image_pull_timeout_s: 1800,
                    trainer_shm_size_gb: 32,
                },
                hotkeys: { bindings: {} },
                rerun: getMockedRerunSettings(),
            })
        ),
        http.get('/api/policies/available', () =>
            HttpResponse.json([
                { id: 'act', name: 'ACT', description: 'ACT policy', min_vram: 2 * 1024 ** 3 },
                { id: 'smolvla', name: 'SmolVLA', description: 'SmolVLA policy', min_vram: 3 * 1024 ** 3 },
                { id: 'molmoact2', name: 'MolmoAct2', description: 'MolmoAct2 policy', min_vram: 80 * 1024 ** 3 },
                { id: 'pi05', name: 'Pi0.5', description: 'Pi0.5 policy', min_vram: 40 * 1024 ** 3 },
                { id: 'rldx1', name: 'RLDX-1', description: 'RLDX-1 policy', min_vram: 40 * 1024 ** 3 },
                { id: 'xr0', name: 'XR0', description: 'XR0 policy', min_vram: 60 * 1024 ** 3 },
            ])
        ),
        http.get('/api/policies/backends', () =>
            HttpResponse.json({
                act: ['torch', 'openvino', 'onnx', 'executorch'],
                smolvla: ['torch', 'openvino'],
                pi05: ['torch', 'openvino'],
                xr0: ['torch', 'openvino'],
            })
        ),
        http.get('/api/dataset/{dataset_id}/episodes', () =>
            HttpResponse.json([getMockedEpisode({ episode_index: 0, tasks: ['Test task'], length: 100 })])
        ),
        http.get('/api/dataset/{dataset_id}/episodes/{episode_index}', () =>
            HttpResponse.json({
                episode_index: 0,
                length: 100,
                fps: 30,
                tasks: ['Test task'],
                actions: [],
                action_keys: [],
                videos: {
                    'observation.images.top': { start: 0, end: 3, path: 'top.mp4' },
                    'observation.images.wrist': { start: 0, end: 3, path: 'wrist.mp4' },
                },
            })
        ),
        http.get('/api/remote-trainers/providers/modal/schema', () => HttpResponse.json({ gpu_choices: [] })),
        http.get('/api/policies/{policy}/training-backend/{backend}/huggingface-access', ({ params }) => {
            const policy = params.policy;
            return HttpResponse.json({
                requirements:
                    policy === 'act'
                        ? []
                        : [
                              {
                                  repository: 'google/paligemma-3b-pt-224',
                                  status: 'missing_token',
                                  required: policy === 'pi05',
                                  access_url: 'https://huggingface.co/google/paligemma-3b-pt-224',
                              },
                          ],
            });
        })
    );
};

const renderDialog = (props: { baseModel?: SchemaModel } = {}) =>
    render(<TrainModelDialog {...props} close={() => undefined} />, {
        route: `/projects/${projectId}/models`,
        path: '/projects/:project_id/models',
    });

// Training is submitted from the last wizard step, so a test that wants to press
// Train has to walk through the steps in between first. How many those are depends
// on the policy, so walk until Train shows up.
const goToLastStep = async (user: ReturnType<typeof userEvent.setup>) => {
    while (screen.queryByRole('button', { name: 'Next' }) !== null) {
        await user.click(screen.getByRole('button', { name: 'Next' }));
    }
};

// SnapFlow is offered on the training parameters step, which SmolVLA reaches
// through its feature-mapping step. Waiting for each step to render keeps Next
// from being pressed before the mapping has loaded and enabled it.
const goToSmolVlaTrainingParameters = async (user: ReturnType<typeof userEvent.setup>) => {
    await user.click(screen.getByRole('button', { name: 'Next' }));
    await screen.findByLabelText(/Gripper/i, { selector: 'button' });
    await user.click(screen.getByRole('button', { name: 'Next' }));
    await screen.findByRole('slider', { name: /batch size/i });
};

describe('TrainModelDialog', () => {
    it('automatically selects the only dataset when the dialog opens', async () => {
        mockProjectWithRemoteTrainer([testDataset]);

        renderDialog();

        expect(await screen.findByRole('button', { name: /Dataset/ })).toHaveTextContent(testDataset.name);
        await waitFor(() => expect(screen.getByRole('button', { name: 'Next' })).toBeEnabled());
    });

    it.each([{ datasets: [] }, { datasets: [testDataset, otherDataset] }])(
        'leaves dataset selection empty with $datasets.length datasets',
        async ({ datasets }) => {
            mockProjectWithRemoteTrainer(datasets);

            renderDialog();

            expect(await screen.findByRole('button', { name: /Dataset/ })).toHaveTextContent('Select…');
            expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled();
        }
    );

    it('keeps the base model dataset selected when retraining', async () => {
        mockProjectWithRemoteTrainer();

        renderDialog({ baseModel: { ...baseModel, dataset_id: otherDataset.id } });

        expect(await screen.findByRole('button', { name: /Dataset/ })).toHaveTextContent(otherDataset.name);
        await waitFor(() => expect(screen.getByRole('button', { name: 'Next' })).toBeEnabled());
    });

    it('defaults the name to the selected policy until the user edits it', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();

        renderDialog();

        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
        expect(screen.queryByRole('textbox', { name: /Name/ })).not.toBeInTheDocument();
        await user.click(screen.getByRole('button', { name: 'Next' }));
        expect(await screen.findByRole('textbox', { name: /Name/ })).toHaveValue('ACT');

        await user.click(screen.getByRole('button', { name: 'Back' }));
        await user.click(screen.getByLabelText('Select SmolVLA policy'));
        await goToSmolVlaTrainingParameters(user);
        const name = screen.getByRole('textbox', { name: /Name/ });
        expect(name).toHaveValue('SmolVLA');

        await user.clear(name);
        await user.type(name, 'My model');
        await user.click(screen.getByRole('button', { name: 'Back' }));
        await user.click(screen.getByRole('button', { name: 'Back' }));
        await user.click(screen.getByLabelText('Select ACT policy'));
        await user.click(screen.getByRole('button', { name: 'Next' }));
        expect(screen.getByRole('textbox', { name: /Name/ })).toHaveValue('My model');
    });

    it('shows the name above the summary on training parameters and in the summary afterwards', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        renderDialog();

        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
        await user.click(screen.getByLabelText('Select SmolVLA policy'));
        await user.click(screen.getByRole('button', { name: 'Next' }));
        await screen.findByLabelText(/Gripper/i, { selector: 'button' });
        expect(screen.queryByRole('textbox', { name: /Name/ })).not.toBeInTheDocument();
        expect(screen.queryByText('Name')).not.toBeInTheDocument();

        await user.click(screen.getByRole('button', { name: 'Next' }));
        const name = screen.getByRole('textbox', { name: /Name/ });
        const summary = screen.getByText('Device');
        expect(name.compareDocumentPosition(summary) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
        await user.clear(name);
        await user.type(name, 'My training run');
        await user.click(screen.getByRole('button', { name: 'Next' }));

        expect(screen.queryByRole('textbox', { name: /Name/ })).not.toBeInTheDocument();
        expect(screen.getByText('Name')).toBeInTheDocument();
        expect(screen.getByText('My training run')).toBeInTheDocument();

        await user.click(screen.getByRole('button', { name: 'Back' }));
        const restoredName = screen.getByRole('textbox', { name: /Name/ });
        expect(restoredName).toHaveValue('My training run');
        await user.type(restoredName, ' updated');
        await user.click(screen.getByRole('button', { name: 'Next' }));
        expect(screen.getByText('My training run updated')).toBeInTheDocument();
    });

    it.each(['', '   '])('blocks progress when the name is blank (%j)', async (value) => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();

        renderDialog({ baseModel });
        await waitFor(() => expect(screen.getByRole('button', { name: 'Next' })).toBeEnabled());
        await user.click(screen.getByRole('button', { name: 'Next' }));

        const name = screen.getByRole('textbox', { name: /Name/ });
        await user.clear(name);
        if (value) {
            await user.type(name, value);
        }

        expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled();

        await user.click(screen.getByRole('button', { name: 'Back' }));
        expect(screen.getByRole('button', { name: 'Next' })).toBeEnabled();
        await user.click(screen.getByRole('button', { name: 'Next' }));
        expect(screen.getByRole('textbox', { name: /Name/ })).toHaveValue(value);
        expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled();
    });

    it.each([
        { model: undefined, customName: undefined, expectedName: 'ACT' },
        { model: undefined, customName: 'My new model', expectedName: 'My new model' },
        { model: baseModel, customName: undefined, expectedName: baseModel.name },
        { model: baseModel, customName: 'My retrained model', expectedName: 'My retrained model' },
    ])('submits the model name $expectedName', async ({ model, customName, expectedName }) => {
        const user = userEvent.setup();
        let submitted: Record<string, unknown> | undefined;
        mockProjectWithRemoteTrainer();
        server.use(
            http.post('/api/jobs:train', async ({ request }) => {
                submitted = (await request.json()) as Record<string, unknown>;
                return HttpResponse.json({}, { status: 201 });
            })
        );

        renderDialog({ baseModel: model });
        if (model === undefined) {
            await user.click(await screen.findByRole('button', { name: /select…/i }));
            await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
        }
        await waitFor(() => expect(screen.getByRole('button', { name: 'Next' })).toBeEnabled());
        await user.click(screen.getByRole('button', { name: 'Next' }));
        const name = await screen.findByRole('textbox', { name: /Name/ });
        await waitFor(() => expect(name).toHaveValue(model?.name ?? 'ACT'));
        if (customName !== undefined) {
            await user.clear(name);
            await user.type(name, customName);
        }
        await goToLastStep(user);
        await user.click(screen.getByRole('button', { name: 'Train' }));

        await waitFor(() => expect(submitted).toMatchObject({ model_name: expectedName }));
    });

    it('does not submit a remote job when the final health check fails', async () => {
        const user = userEvent.setup();
        let healthCheckCount = 0;
        let jobSubmitted = false;

        mockProjectWithRemoteTrainer();
        server.use(
            http.get('/api/remote-trainers/{remote_trainer_id}/health', () => {
                healthCheckCount += 1;
                return healthCheckCount === 1
                    ? HttpResponse.json(healthyRemoteTrainer)
                    : HttpResponse.json({ detail: [] }, { status: 503 });
            }),
            http.post('/api/jobs:train', () => {
                jobSubmitted = true;
                return HttpResponse.json({}, { status: 201 });
            })
        );

        renderDialog();

        // Multiple datasets require an explicit selection.
        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
        await user.click(await screen.findByRole('button', { name: /this machine \(local\)/i }));
        await user.click(await screen.findByRole('option', { name: remoteTrainer.name }));
        await screen.findByText('Remote trainer selected');
        await goToLastStep(user);
        await user.click(screen.getByRole('button', { name: 'Train' }));

        await waitFor(() => expect(healthCheckCount).toBeGreaterThan(1));
        expect(jobSubmitted).toBe(false);
    });

    it('shows the computed training step count for the selected dataset', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        server.use(
            http.get('/api/dataset/{dataset_id}/episodes', () =>
                HttpResponse.json([
                    getMockedEpisode({ episode_index: 0, tasks: ['Test task'], length: 100 }),
                    getMockedEpisode({ episode_index: 1, tasks: ['Test task'], length: 100 }),
                ])
            )
        );

        renderDialog();

        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
        await user.click(screen.getByRole('button', { name: 'Next' }));

        expect(await screen.findByText('Estimated training steps: 60')).toBeInTheDocument();
    });

    it('offers remote trainers when training a new model', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();

        renderDialog();

        await user.click(await screen.findByRole('button', { name: /this machine \(local\)/i }));

        expect(await screen.findByRole('option', { name: remoteTrainer.name })).toBeInTheDocument();
    });

    it('offers local training only when continuing an existing model', async () => {
        // The trainer protocol can receive a dataset but not a base checkpoint, so
        // the backend rejects a remote resume; don't offer what can't be submitted.
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();

        renderDialog({ baseModel });

        await user.click(await screen.findByRole('button', { name: /this machine \(local\)/i }));

        expect(await screen.findByRole('option', { name: /this machine \(local\)/i })).toBeInTheDocument();
        expect(screen.queryByRole('option', { name: remoteTrainer.name })).not.toBeInTheDocument();
    });

    it('warns when SmolVLA is selected without a Hugging Face token', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();

        renderDialog();

        await user.click(await screen.findByLabelText('Select SmolVLA policy'));

        expect(
            await screen.findByText(/This policy downloads pretrained assets from Hugging Face/i)
        ).toBeInTheDocument();
        expect(screen.queryByText(/gated base model/i)).not.toBeInTheDocument();
    });

    it('blocks Pi0.5 training without a Hugging Face token', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();

        renderDialog();
        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
        await user.click(screen.getByLabelText('Select Pi0.5 policy'));

        expect(
            await screen.findByText(/This policy downloads pretrained assets from Hugging Face/i)
        ).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled();
    });

    it('offers SnapFlow distillation only for flow-matching policies', async () => {
        // ACT has no flow-matching sampler to distil, so the backend would
        // reject the request; don't offer what can't be submitted.
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();

        renderDialog();
        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));

        // ACT skips feature mapping, so one Next lands on the training parameters.
        await user.click(screen.getByRole('button', { name: 'Next' }));
        expect(await screen.findByRole('slider', { name: /batch size/i })).toBeInTheDocument();
        expect(screen.queryByRole('checkbox', { name: /snapflow distillation/i })).not.toBeInTheDocument();

        await user.click(screen.getByRole('button', { name: 'Back' }));
        await user.click(await screen.findByLabelText('Select SmolVLA policy'));
        await goToSmolVlaTrainingParameters(user);

        expect(await screen.findByRole('checkbox', { name: /snapflow distillation/i })).toBeInTheDocument();
    });

    it('submits the distillation budget when SnapFlow is enabled', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();

        let submitted: Record<string, unknown> | undefined;
        server.use(
            http.post('/api/jobs:train', async ({ request }) => {
                submitted = (await request.json()) as Record<string, unknown>;
                return HttpResponse.json({}, { status: 201 });
            })
        );

        renderDialog();
        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
        await user.click(screen.getByLabelText('Select SmolVLA policy'));
        await goToSmolVlaTrainingParameters(user);
        expect(screen.getByRole('region', { name: 'Additional options' })).toBeInTheDocument();
        expect(screen.queryByRole('textbox', { name: 'Distillation epochs' })).not.toBeInTheDocument();
        const snapflowCheckbox = await screen.findByRole('checkbox', { name: /snapflow distillation/i });
        await user.click(snapflowCheckbox);
        expect(screen.getByRole('textbox', { name: 'Distillation epochs' })).toBeEnabled();
        await user.click(snapflowCheckbox);
        expect(screen.queryByRole('textbox', { name: 'Distillation epochs' })).not.toBeInTheDocument();
        await user.click(snapflowCheckbox);
        await goToLastStep(user);
        await user.click(screen.getByRole('button', { name: 'Train' }));

        await waitFor(() => expect(submitted).toBeDefined());
        expect(submitted).toMatchObject({
            policy: 'smolvla',
            snapflow_enabled: true,
            snapflow_distill_epochs: 3,
        });
    });

    it('does not ask for distillation when the box is left unchecked', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();

        let submitted: Record<string, unknown> | undefined;
        server.use(
            http.post('/api/jobs:train', async ({ request }) => {
                submitted = (await request.json()) as Record<string, unknown>;
                return HttpResponse.json({}, { status: 201 });
            })
        );

        renderDialog();
        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
        await user.click(screen.getByLabelText('Select SmolVLA policy'));
        await goToSmolVlaTrainingParameters(user);
        await goToLastStep(user);
        await user.click(screen.getByRole('button', { name: 'Train' }));

        await waitFor(() => expect(submitted).toBeDefined());
        expect(submitted).toMatchObject({ snapflow_enabled: false });
    });

    it('submits XR0 training parameters without LoRA or SnapFlow controls', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();

        let submitted: Record<string, unknown> | undefined;
        server.use(
            http.post('/api/jobs:train', async ({ request }) => {
                submitted = (await request.json()) as Record<string, unknown>;
                return HttpResponse.json({}, { status: 201 });
            })
        );

        renderDialog();
        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
        await user.click(await screen.findByLabelText('Select XR0 policy'));

        // XR0 reads no fixed camera order, so one Next lands on the training parameters,
        // which is where the LoRA and SnapFlow controls would be offered.
        await waitFor(() => expect(screen.getByRole('button', { name: 'Next' })).toBeEnabled());
        await user.click(screen.getByRole('button', { name: 'Next' }));
        expect(await screen.findByRole('slider', { name: /batch size/i })).toBeInTheDocument();

        expect(screen.queryByText('LoRA fine-tuning')).not.toBeInTheDocument();
        expect(screen.queryByRole('checkbox', { name: /snapflow distillation/i })).not.toBeInTheDocument();

        await goToLastStep(user);
        await user.click(screen.getByRole('button', { name: 'Train' }));

        await waitFor(() => expect(submitted).toBeDefined());
        expect(submitted).toMatchObject({
            policy: 'xr0',
            lora_enabled: false,
            snapflow_enabled: false,
        });
    });

    it('blocks Pi0.5 training when the token lacks gated-model access', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        server.use(
            http.get('/api/policies/{policy}/training-backend/{backend}/huggingface-access', () =>
                HttpResponse.json({
                    requirements: [
                        {
                            repository: 'google/paligemma-3b-pt-224',
                            status: 'denied',
                            required: true,
                            access_url: 'https://huggingface.co/google/paligemma-3b-pt-224',
                        },
                    ],
                })
            )
        );

        renderDialog();
        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
        await user.click(screen.getByLabelText('Select Pi0.5 policy'));

        expect(await screen.findByText(/does not have access to this policy/i)).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled();
    });

    it('blocks Pi0.5 training when the Hugging Face access check itself fails', async () => {
        // Regression test: a failed check (network error, backend 500, ...) must
        // fail closed for a policy with a required Hub dependency, rather than
        // silently letting training through only to fail deep into a remote run.
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        server.use(
            http.get('/api/policies/{policy}/training-backend/{backend}/huggingface-access', () =>
                HttpResponse.json(
                    { detail: [{ loc: ['path', 'policy'], msg: 'boom', type: 'value_error' }] },
                    { status: 500 }
                )
            )
        );

        renderDialog();
        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
        await user.click(screen.getByLabelText('Select Pi0.5 policy'));

        expect(await screen.findByText(/couldn.t verify Hugging Face access/i)).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled();
    });

    it.each(['unverified', 'denied'] as const)('checks Pi0.5 Hugging Face access on Modal (%s)', async (status) => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer([testDataset]);
        const modalTrainer = getMockedRemoteTrainer({
            id: remoteTrainerId,
            name: 'Modal trainer',
            connection_mode: 'modal',
            connection: {
                connection_mode: 'modal',
                app_name: 'physicalai-trainer',
                function_name: 'train',
                volume_name: 'physicalai-training',
                environment_name: 'main',
            },
        });
        let pi05AccessChecks = 0;
        server.use(
            http.get('/api/remote-trainers', () => HttpResponse.json([modalTrainer])),
            http.get('/api/remote-trainers/{remote_trainer_id}/health', () => HttpResponse.json(healthyRemoteTrainer)),
            http.get('/api/policies/{policy}/training-backend/{backend}/huggingface-access', ({ params }) => {
                if (params.policy === 'pi05' && params.backend === 'modal') pi05AccessChecks++;
                return HttpResponse.json({
                    requirements:
                        params.policy === 'pi05'
                            ? [
                                  {
                                      repository: 'google/paligemma-3b-pt-224',
                                      status: params.backend === 'modal' ? status : 'missing_token',
                                      required: true,
                                      access_url: 'https://huggingface.co/google/paligemma-3b-pt-224',
                                  },
                              ]
                            : [],
                });
            })
        );
        renderDialog();
        await user.click(await screen.findByRole('button', { name: /this machine \(local\)/i }));
        await user.click(await screen.findByRole('option', { name: modalTrainer.name }));
        await user.click(await screen.findByLabelText('Select Pi0.5 policy'));
        if (status === 'denied') {
            expect(await screen.findByText(/does not have access to this policy/i)).toBeInTheDocument();
            expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled();
            return;
        }
        expect(await screen.findByText(/uses the deployed function's HF_TOKEN secret/i)).toBeInTheDocument();
        await waitFor(() => expect(screen.getByRole('button', { name: 'Next' })).toBeEnabled());
        await user.click(screen.getByRole('button', { name: 'Next' }));
        expect(screen.queryByText(/uses the deployed function's HF_TOKEN secret/i)).not.toBeInTheDocument();
        expect(pi05AccessChecks).toBeGreaterThan(0);
        await user.click(screen.getByRole('button', { name: 'Back' }));
        await user.click(screen.getByRole('button', { name: /Modal trainer/ }));
        await user.click(await screen.findByRole('option', { name: /this machine \(local\)/i }));
        expect(await screen.findByText(/no token is configured/i)).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled();
        expect(pi05AccessChecks).toBeGreaterThan(0);
    });

    it('shows a status indicator for each run target so its health is clear at a glance', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        server.use(
            http.get('/api/remote-trainers/{remote_trainer_id}/health', () => HttpResponse.json(healthyRemoteTrainer))
        );

        renderDialog();

        await user.click(await screen.findByRole('button', { name: /this machine \(local\)/i }));

        // Local always has a status (its device state), remote targets reflect live health.
        const localOption = await screen.findByRole('option', { name: /this machine \(local\)/i });
        expect(within(localOption).getByText('CPU only')).toBeInTheDocument();

        const trainerOption = screen.getByRole('option', { name: new RegExp(remoteTrainer.name) });
        await waitFor(() => expect(within(trainerOption).getByText('Healthy')).toBeInTheDocument());
    });

    it.each([
        { type: 'cuda' as const, model: undefined, checklist: true },
        { type: 'xpu' as const, model: undefined, checklist: false },
        { type: 'cuda' as const, model: baseModel, checklist: false },
    ])('selects a local $type GPU for training or retraining ($model)', async ({ type, model, checklist }) => {
        const user = userEvent.setup();
        let submitted: Record<string, unknown> | undefined;
        mockProjectWithRemoteTrainer([testDataset]);
        server.use(
            http.get('/api/system/devices/training', () =>
                HttpResponse.json({
                    mode: 'local',
                    remote_available: true,
                    devices: [
                        getMockedDeviceInfo({ type: 'cpu', index: null, name: 'CPU', memory: null }),
                        getMockedDeviceInfo({ type, index: 3, name: 'Small GPU' }),
                        getMockedDeviceInfo({ type, index: 5, name: 'Large GPU', memory: 24 * 1024 ** 3 }),
                    ],
                })
            ),
            http.post('/api/jobs:train', async ({ request }) => {
                submitted = (await request.json()) as Record<string, unknown>;
                return HttpResponse.json({}, { status: 201 });
            })
        );

        renderDialog({ baseModel: model });
        if (checklist) {
            expect(await screen.findByRole('checkbox', { name: /CUDA 5 — Large GPU/i })).toBeChecked();
            expect(screen.queryByRole('checkbox', { name: /CPU/i })).not.toBeInTheDocument();
            await user.click(screen.getByRole('checkbox', { name: /CUDA 5 — Large GPU/i }));
            await user.click(screen.getByRole('checkbox', { name: /CUDA 3 — Small GPU/i }));
        } else {
            await user.click(await screen.findByRole('button', { name: /(?:CUDA|XPU) 5 — Large GPU/i }));
            expect(screen.queryByRole('option', { name: /CPU/i })).not.toBeInTheDocument();
            await user.click(screen.getByRole('option', { name: /Small GPU/i }));
        }
        const gpuLabel = `${type.toUpperCase()} 3 — Small GPU`;
        expect(screen.getByText(`${gpuLabel}, 8 GB VRAM`)).toBeInTheDocument();
        await waitFor(() => expect(screen.getByRole('button', { name: 'Next' })).toBeEnabled());
        await user.click(screen.getByRole('button', { name: 'Next' }));
        const summaryLabel = `This machine (local) — ${gpuLabel}, 8 GB`;
        expect(screen.getByText(summaryLabel)).toBeInTheDocument();
        await goToLastStep(user);
        expect(screen.getByText(`${gpuLabel}, 8 GB VRAM`)).toBeInTheDocument();
        expect(screen.getByText(summaryLabel)).toBeInTheDocument();
        await user.click(screen.getByRole('button', { name: 'Train' }));
        await waitFor(() =>
            expect(submitted).toMatchObject({
                training_target: 'local',
                device: { type, index: 3 },
                precision: type === 'cuda' ? 'bf16-mixed' : '32-true',
            })
        );
    });

    it.each([
        { gpuCount: 0, expectedDevice: undefined },
        { gpuCount: 1, expectedDevice: { type: 'cuda', index: 0, all_devices: false } },
        { gpuCount: 2, expectedDevice: { type: 'cuda', index: 1, all_devices: false } },
    ])('submits the default local device with $gpuCount GPUs', async ({ gpuCount, expectedDevice }) => {
        const user = userEvent.setup();
        let submitted: Record<string, unknown> | undefined;
        mockProjectWithRemoteTrainer([testDataset]);
        server.use(
            http.get('/api/system/devices/training', () =>
                HttpResponse.json({
                    mode: 'local',
                    remote_available: true,
                    devices: [
                        getMockedDeviceInfo({ type: 'cpu', index: null, name: 'CPU', memory: null }),
                        ...Array.from({ length: gpuCount }, (_, index) =>
                            getMockedDeviceInfo({ index, memory: (index + 1) * 8 * 1024 ** 3 })
                        ),
                    ],
                })
            ),
            http.post('/api/jobs:train', async ({ request }) => {
                submitted = (await request.json()) as Record<string, unknown>;
                return HttpResponse.json({}, { status: 201 });
            })
        );

        renderDialog();
        await waitFor(() => expect(screen.getByRole('button', { name: 'Next' })).toBeEnabled());
        if (gpuCount < 2) {
            expect(screen.queryByRole('button', { name: /^GPU/ })).not.toBeInTheDocument();
        }
        await goToLastStep(user);
        await user.click(screen.getByRole('button', { name: 'Train' }));
        await waitFor(() => expect(submitted).toMatchObject({ training_target: 'local' }));
        expect(submitted?.device).toEqual(expectedDevice);
    });

    it('resets the GPU choice when switching between local and remote targets', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer([testDataset]);
        server.use(
            http.get('/api/system/devices/training', () =>
                HttpResponse.json({
                    mode: 'local',
                    remote_available: true,
                    devices: [
                        getMockedDeviceInfo({ index: 3, name: 'Local small GPU' }),
                        getMockedDeviceInfo({ index: 5, name: 'Local large GPU', memory: 24 * 1024 ** 3 }),
                    ],
                })
            ),
            http.get('/api/remote-trainers/{remote_trainer_id}/health', () =>
                HttpResponse.json({
                    ...healthyRemoteTrainer,
                    devices: [
                        getMockedDeviceInfo({ name: 'Remote GPU zero' }),
                        getMockedDeviceInfo({ index: 1, name: 'Remote GPU one' }),
                    ],
                })
            )
        );

        renderDialog();
        await user.click(await screen.findByRole('checkbox', { name: /CUDA 5 — Local large GPU/i }));
        await user.click(screen.getByRole('checkbox', { name: /CUDA 3 — Local small GPU/i }));
        await user.click(screen.getByRole('button', { name: /this machine \(local\)/i }));
        await user.click(await screen.findByRole('option', { name: remoteTrainer.name }));
        await user.click(await screen.findByRole('checkbox', { name: /CUDA 0 — Remote GPU zero/i }));
        await user.click(screen.getByRole('checkbox', { name: /CUDA 1 — Remote GPU one/i }));
        await user.click(screen.getByRole('button', { name: new RegExp(remoteTrainer.name) }));
        await user.click(screen.getByRole('option', { name: /this machine \(local\)/i }));
        expect(await screen.findByRole('checkbox', { name: /CUDA 5 — Local large GPU/i })).toBeChecked();
        expect(screen.getByRole('checkbox', { name: /CUDA 3 — Local small GPU/i })).not.toBeChecked();
        expect(screen.queryByText(/selected GPU is no longer available/i)).not.toBeInTheDocument();
    });

    it('blocks training if the explicitly selected local GPU disappears', async () => {
        const user = userEvent.setup();
        const queryClient = createQueryClient();
        mockProjectWithRemoteTrainer([testDataset]);
        const devices = [getMockedDeviceInfo(), getMockedDeviceInfo({ index: 1, name: 'Second GPU' })];
        server.use(
            http.get('/api/system/devices/training', () =>
                HttpResponse.json({ mode: 'local', remote_available: true, devices })
            )
        );
        render(<TrainModelDialog close={() => undefined} />, {
            route: `/projects/${projectId}/models`,
            path: '/projects/:project_id/models',
            queryClient,
        });

        await user.click(await screen.findByRole('checkbox', { name: /CUDA 0 — Test GPU/i }));
        await user.click(screen.getByRole('checkbox', { name: /CUDA 1 — Second GPU/i }));
        await waitFor(() => expect(screen.getByRole('button', { name: 'Next' })).toBeEnabled());
        await goToLastStep(user);
        act(() => {
            queryClient.setQueryData(['get', '/api/system/devices/training', {}], {
                mode: 'local',
                remote_available: true,
                devices: devices.slice(0, 1),
            });
        });
        await waitFor(() => expect(screen.getByRole('button', { name: 'Train' })).toBeDisabled());
    });

    it('trains on all local CUDA GPUs when all are ticked and disables incompatible options', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer([testDataset]);
        twoEpisodes();
        server.use(
            http.get('/api/system/devices/training', () =>
                HttpResponse.json({
                    mode: 'local',
                    remote_available: true,
                    devices: [
                        getMockedDeviceInfo({ type: 'cpu', index: null, name: 'CPU', memory: null }),
                        getMockedDeviceInfo({ type: 'cuda', index: 0, name: 'RTX 3090', memory: 24_000_000_000 }),
                        getMockedDeviceInfo({ type: 'cuda', index: 1, name: 'RTX 3090', memory: 24_000_000_000 }),
                    ],
                })
            )
        );
        const submitted = captureSubmission();

        renderDialog();
        expect(await screen.findByRole('checkbox', { name: /CUDA 0 — RTX 3090/i })).toBeChecked();
        expect(screen.getByRole('checkbox', { name: /CUDA 1 — RTX 3090/i })).not.toBeChecked();
        expect(screen.queryByRole('checkbox', { name: /Auto-select/i })).not.toBeInTheDocument();

        await user.click(screen.getByRole('checkbox', { name: /CUDA 1 — RTX 3090/i }));
        expect(await screen.findByText(/2 × RTX 3090, .* VRAM each/)).toBeInTheDocument();

        await user.click(screen.getByRole('button', { name: 'Next' }));
        expect(await screen.findByText('Estimated training steps: 30')).toBeInTheDocument();
        expect(screen.getByRole('slider', { name: 'Batch Size (per GPU)' })).toBeInTheDocument();
        expect(screen.getByText('8 (16 total)')).toBeInTheDocument();
        expect(screen.getByRole('switch', { name: 'Auto' })).toBeDisabled();
        expect(screen.getByRole('checkbox', { name: 'Compile model' })).toBeDisabled();

        await goToLastStep(user);
        await user.click(screen.getByRole('button', { name: 'Train' }));
        await waitFor(() =>
            expect(submitted.body).toMatchObject({
                training_target: 'local',
                device: { type: 'cuda', index: null, all_devices: true },
                auto_scale_batch_size: false,
                compile_model: false,
            })
        );
    });

    it('trains on a chosen subset of local CUDA GPUs and uses mixed wording when GPUs differ', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer([testDataset]);
        twoEpisodes();
        server.use(
            http.get('/api/system/devices/training', () =>
                HttpResponse.json({
                    mode: 'local',
                    remote_available: true,
                    devices: [
                        getMockedDeviceInfo({ type: 'cuda', index: 0, name: 'RTX 3090', memory: 24_000_000_000 }),
                        getMockedDeviceInfo({ type: 'cuda', index: 1, name: 'RTX 3060', memory: 12_000_000_000 }),
                        getMockedDeviceInfo({ type: 'cuda', index: 2, name: 'RTX 3090', memory: 24_000_000_000 }),
                    ],
                })
            )
        );
        const submitted = captureSubmission();

        renderDialog();
        // Best GPU (CUDA 0, 24 GB) is ticked by default; add CUDA 1 (12 GB) for a mixed subset.
        expect(await screen.findByRole('checkbox', { name: /CUDA 0 — RTX 3090/i })).toBeChecked();
        await user.click(screen.getByRole('checkbox', { name: /CUDA 1 — RTX 3060/i }));
        expect(await screen.findByText(/2 mixed GPUs, smallest .* VRAM/)).toBeInTheDocument();

        await user.click(screen.getByRole('button', { name: 'Next' }));
        expect(
            await screen.findByText(/This machine \(local\) — GPUs 0, 1 \(mixed, smallest .* VRAM\)/)
        ).toBeInTheDocument();
        expect(screen.getByRole('switch', { name: 'Auto' })).toBeDisabled();
        expect(screen.getByRole('checkbox', { name: 'Compile model' })).toBeDisabled();

        await goToLastStep(user);
        await user.click(screen.getByRole('button', { name: 'Train' }));
        await waitFor(() =>
            expect(submitted.body).toMatchObject({
                training_target: 'local',
                device: { type: 'cuda', index: null, all_devices: false, indices: [0, 1] },
                auto_scale_batch_size: false,
                compile_model: false,
            })
        );
    });

    it('falls back to a single-GPU picker locally for XPU-only devices, unsupported policies, and retraining', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer([testDataset]);
        server.use(
            http.get('/api/system/devices/training', () =>
                HttpResponse.json({
                    mode: 'local',
                    remote_available: true,
                    devices: [
                        getMockedDeviceInfo({ type: 'xpu', index: 0, name: 'Arc A', memory: 16_000_000_000 }),
                        getMockedDeviceInfo({ type: 'xpu', index: 1, name: 'Arc B', memory: 16_000_000_000 }),
                    ],
                })
            )
        );

        const first = renderDialog();
        await user.click(await screen.findByRole('button', { name: /XPU 0 — Arc A/i }));
        expect(await screen.findByRole('option', { name: /XPU 1 — Arc B/i })).toBeInTheDocument();
        expect(screen.queryByRole('checkbox', { name: /XPU 0/i })).not.toBeInTheDocument();
        first.unmount();

        // Two local CUDA GPUs: switching to an unsupported policy falls back to single-GPU picker.
        server.use(
            http.get('/api/system/devices/training', () =>
                HttpResponse.json({
                    mode: 'local',
                    remote_available: true,
                    devices: [
                        getMockedDeviceInfo({ type: 'cuda', index: 0, name: 'RTX 3090', memory: 24_000_000_000 }),
                        getMockedDeviceInfo({ type: 'cuda', index: 1, name: 'RTX 3090', memory: 24_000_000_000 }),
                    ],
                })
            )
        );
        const second = renderDialog();
        await user.click(await screen.findByRole('checkbox', { name: /CUDA 1 — RTX 3090/i }));
        await user.click(screen.getByLabelText('Select Pi0.5 policy'));
        expect(screen.queryByRole('checkbox', { name: /CUDA 0/i })).not.toBeInTheDocument();
        await user.click(await screen.findByRole('button', { name: /CUDA 0 — RTX 3090/i }));
        expect(await screen.findByRole('option', { name: /CUDA 1 — RTX 3090/i })).toBeInTheDocument();
        second.unmount();

        // Retraining uses the single-GPU picker locally even with 2 CUDA GPUs and ACT.
        renderDialog({ baseModel });
        expect(screen.queryByRole('checkbox', { name: /CUDA 0/i })).not.toBeInTheDocument();
        await user.click(await screen.findByRole('button', { name: /CUDA 0 — RTX 3090/i }));
        expect(await screen.findByRole('option', { name: /CUDA 1 — RTX 3090/i })).toBeInTheDocument();
    });

    // Picks the dataset and the remote trainer, the setup every GPU test starts from.
    const selectRemoteTrainer = async (user: ReturnType<typeof userEvent.setup>) => {
        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
        await user.click(screen.getByRole('button', { name: /this machine \(local\)/i }));
        await user.click(await screen.findByRole('option', { name: remoteTrainer.name }));
    };

    const mockRemoteHealth = (health: Record<string, unknown>) =>
        server.use(
            http.get('/api/remote-trainers/{remote_trainer_id}/health', () =>
                HttpResponse.json({ ...healthyRemoteTrainer, ...health })
            )
        );

    const captureSubmission = () => {
        const submitted: { body?: { device?: unknown; auto_scale_batch_size?: boolean; compile_model?: boolean } } = {};
        server.use(
            http.post('/api/jobs:train', async ({ request }) => {
                submitted.body = (await request.json()) as typeof submitted.body;
                return HttpResponse.json({}, { status: 201 });
            })
        );
        return submitted;
    };

    const runningRemoteJob = (device: {
        type: 'cuda';
        index: number | null;
        all_devices: boolean;
        indices?: number[];
    }) =>
        server.use(
            http.get('/api/jobs', () =>
                HttpResponse.json([
                    getMockedTrainJob({
                        payload: getMockedTrainJobPayload({
                            training_target: 'remote',
                            remote_trainer_id: remoteTrainerId,
                            device,
                        }),
                    }),
                ])
            )
        );

    const twoEpisodes = () =>
        server.use(
            http.get('/api/dataset/{dataset_id}/episodes', () =>
                HttpResponse.json([
                    getMockedEpisode({ episode_index: 0, tasks: ['Test task'], length: 100 }),
                    getMockedEpisode({ episode_index: 1, tasks: ['Test task'], length: 100 }),
                ])
            )
        );

    const fourCudaGpus = [0, 1, 2, 3].map((index) => ({
        type: 'cuda' as const,
        index,
        name: 'RTX 3090',
        memory: 24_000_000_000,
    }));

    it('lets users tick a remote GPU and sends its index with the job', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        mockRemoteHealth({
            devices: [
                { type: 'cuda', index: 0, name: 'Small GPU', memory: 8_000_000_000 },
                { type: 'cuda', index: 1, name: 'Large GPU', memory: 24_000_000_000 },
            ],
        });
        const submitted = captureSubmission();

        renderDialog();
        await selectRemoteTrainer(user);
        // The first free GPU is ticked by default.
        expect(await screen.findByRole('checkbox', { name: /CUDA 0 — Small GPU/i })).toBeChecked();
        await user.click(screen.getByRole('checkbox', { name: /CUDA 0 — Small GPU/i }));
        await user.click(screen.getByRole('checkbox', { name: /CUDA 1 — Large GPU/i }));
        await goToLastStep(user);
        await user.click(screen.getByRole('button', { name: 'Train' }));
        await waitFor(() => expect(submitted.body?.device).toEqual({ type: 'cuda', index: 1, all_devices: false }));
    });

    it('blocks several GPUs on a trainer image that can only train on one', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        // An image that predates multi-GPU training reports no capabilities.
        mockRemoteHealth({ devices: fourCudaGpus.slice(0, 2) });

        renderDialog();
        await selectRemoteTrainer(user);
        await user.click(await screen.findByRole('checkbox', { name: /CUDA 1 — RTX 3090/i }));

        expect(await screen.findByText(/can only train on one GPU at a time/)).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled();
        expect(screen.queryByRole('checkbox', { name: /Auto-select/i })).not.toBeInTheDocument();
    });

    it('trains on every GPU when all of them are ticked', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        twoEpisodes();
        mockRemoteHealth({ capabilities: ['all_devices'], devices: fourCudaGpus.slice(0, 2) });
        const submitted = captureSubmission();

        renderDialog();
        await selectRemoteTrainer(user);
        // Opt-in: only the first free GPU is ticked by default.
        expect(await screen.findByRole('checkbox', { name: /CUDA 0 — RTX 3090/i })).toBeChecked();
        expect(screen.getByRole('checkbox', { name: /CUDA 1 — RTX 3090/i })).not.toBeChecked();
        // Auto-select can land on any set of GPUs, which this image can't train on.
        expect(screen.queryByRole('checkbox', { name: /Auto-select/i })).not.toBeInTheDocument();
        await user.click(screen.getByRole('checkbox', { name: /CUDA 1 — RTX 3090/i }));
        expect(await screen.findByText(/2 × RTX 3090, .* VRAM each/)).toBeInTheDocument();

        await user.click(screen.getByRole('button', { name: 'Next' }));
        // Batch size is per GPU, so each step covers twice the samples: half the steps.
        expect(await screen.findByText('Estimated training steps: 30')).toBeInTheDocument();
        expect(screen.getByRole('slider', { name: 'Batch Size (per GPU)' })).toBeInTheDocument();
        expect(screen.getByText('8 (16 total)')).toBeInTheDocument();
        const autoSwitch = screen.getByRole('switch', { name: 'Auto' });
        expect(autoSwitch).toBeDisabled();
        const autoHelpButton = autoSwitch.closest('div')?.querySelector('button');
        expect(autoHelpButton).toBeInstanceOf(HTMLElement);
        if (autoHelpButton) {
            await user.click(autoHelpButton);
        }
        expect(await screen.findByText(/Unavailable on XPU and multi-GPU runs\./)).toBeInTheDocument();
        // Close the contextual help popover before navigating on.
        await user.keyboard('{Escape}');
        // Compilation is not verified under DDP.
        expect(screen.getByRole('checkbox', { name: 'Compile model' })).toBeDisabled();

        await goToLastStep(user);
        await user.click(screen.getByRole('button', { name: 'Train' }));
        await waitFor(() => expect(submitted.body?.device).toEqual({ type: 'cuda', index: null, all_devices: true }));
        expect(submitted.body?.auto_scale_batch_size).toBe(false);
        expect(submitted.body?.compile_model).toBe(false);
    });

    it('describes a mixed set of GPUs by its smallest selected one', async () => {
        // Every GPU holds a full copy of the model, so the smallest selected one decides what fits.
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        mockRemoteHealth({
            capabilities: ['all_devices', 'device_indices'],
            devices: [
                { type: 'cuda', index: 0, name: 'RTX 3090', memory: 24_000_000_000 },
                { type: 'cuda', index: 1, name: 'RTX 3060', memory: 12_000_000_000 },
                { type: 'cuda', index: 2, name: 'RTX 3090', memory: 24_000_000_000 },
            ],
        });

        renderDialog();
        await selectRemoteTrainer(user);
        // Selecting two identical GPUs on a mixed trainer describes them as alike.
        await user.click(await screen.findByRole('checkbox', { name: /CUDA 2 — RTX 3090/i }));
        expect(await screen.findByText(/2 × RTX 3090, .* VRAM each/)).toBeInTheDocument();

        // Switching to a mixed subset uses the smallest selected GPU.
        await user.click(screen.getByRole('checkbox', { name: /CUDA 2 — RTX 3090/i }));
        await user.click(screen.getByRole('checkbox', { name: /CUDA 1 — RTX 3060/i }));
        expect(await screen.findByText(/2 mixed GPUs, smallest .* VRAM/)).toBeInTheDocument();
        expect(screen.queryByText(/VRAM each/)).not.toBeInTheDocument();

        await user.click(screen.getByRole('button', { name: 'Next' }));
        expect(
            await screen.findByText(new RegExp(`${remoteTrainer.name} — GPUs 0, 1 \\(mixed, smallest .* VRAM\\)`))
        ).toBeInTheDocument();
        expect(screen.queryByText(/each\)/)).not.toBeInTheDocument();

        // Ticking all GPUs of a mixed trainer also uses mixed wording.
        await user.click(screen.getByRole('button', { name: 'Back' }));
        await user.click(await screen.findByRole('checkbox', { name: /CUDA 2 — RTX 3090/i }));
        await user.click(screen.getByRole('button', { name: 'Next' }));
        expect(
            await screen.findByText(new RegExp(`${remoteTrainer.name} — 3 mixed GPUs \\(smallest .* VRAM\\)`))
        ).toBeInTheDocument();
    });

    it('only allows multi-GPU training for policies verified under DDP', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        mockRemoteHealth({ capabilities: ['all_devices', 'device_indices'], devices: fourCudaGpus });

        renderDialog();
        await selectRemoteTrainer(user);
        await user.click(await screen.findByRole('checkbox', { name: /CUDA 1 — RTX 3090/i }));
        expect(screen.getByRole('checkbox', { name: 'Auto-select all free GPUs' })).toBeInTheDocument();

        // Switching to a policy without multi-GPU support falls back to a single GPU and hides Auto-select.
        await user.click(screen.getByLabelText('Select Pi0.5 policy'));
        expect(screen.queryByRole('checkbox', { name: /Auto-select/i })).not.toBeInTheDocument();
        expect(screen.getByRole('checkbox', { name: /CUDA 0 — RTX 3090/i })).toBeChecked();
        expect(screen.getByRole('checkbox', { name: /CUDA 1 — RTX 3090/i })).not.toBeChecked();

        // Explicitly ticking a second GPU for an unsupported policy is blocked with an explanation.
        await user.click(screen.getByRole('checkbox', { name: /CUDA 1 — RTX 3090/i }));
        expect(await screen.findByText(/isn't available for this policy/)).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled();
    });

    it('blocks several GPUs that are not CUDA GPUs', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        mockRemoteHealth({
            capabilities: ['all_devices', 'device_indices'],
            devices: [
                { type: 'xpu', index: 0, name: 'Arc A', memory: 16_000_000_000 },
                { type: 'xpu', index: 1, name: 'Arc B', memory: 16_000_000_000 },
            ],
        });

        renderDialog();
        await selectRemoteTrainer(user);
        await user.click(await screen.findByRole('checkbox', { name: /XPU 1 — Arc B/i }));

        expect(await screen.findByText('Only CUDA GPUs can train one job together.')).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled();
        expect(screen.queryByRole('checkbox', { name: /Auto-select/i })).not.toBeInTheDocument();
    });

    it('trains on the ticked GPUs and needs at least one', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        twoEpisodes();
        mockRemoteHealth({ capabilities: ['all_devices', 'device_indices'], devices: fourCudaGpus });
        const submitted = captureSubmission();

        renderDialog();
        await selectRemoteTrainer(user);
        const next = screen.getByRole('button', { name: 'Next' });
        await user.click(await screen.findByRole('checkbox', { name: /CUDA 0 — RTX 3090/i }));
        expect(await screen.findByText('Choose at least one GPU.')).toBeInTheDocument();
        expect(next).toBeDisabled();

        await user.click(screen.getByRole('checkbox', { name: /CUDA 3 — RTX 3090/i }));
        await user.click(screen.getByRole('checkbox', { name: /CUDA 1 — RTX 3090/i }));
        expect(next).toBeEnabled();
        expect(
            screen.getByText('Each GPU holds a full copy of the model (faster training, slightly more VRAM per GPU).')
        ).toBeInTheDocument();
        expect(await screen.findByText(/2 × RTX 3090, .* VRAM each/)).toBeInTheDocument();

        await user.click(next);
        expect(await screen.findByRole('slider', { name: 'Batch Size (per GPU)' })).toBeInTheDocument();
        expect(screen.getByText('8 (16 total)')).toBeInTheDocument();
        expect(screen.getByRole('switch', { name: 'Auto' })).toBeDisabled();
        expect(screen.getByRole('checkbox', { name: 'Compile model' })).toBeDisabled();

        await goToLastStep(user);
        await user.click(screen.getByRole('button', { name: 'Train' }));
        await waitFor(() =>
            expect(submitted.body?.device).toEqual({ type: 'cuda', index: null, all_devices: false, indices: [1, 3] })
        );
        expect(submitted.body?.auto_scale_batch_size).toBe(false);
        expect(submitted.body?.compile_model).toBe(false);
    });

    it('blocks some of the GPUs on a trainer image that can only train on one or all', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        mockRemoteHealth({ capabilities: ['all_devices'], devices: fourCudaGpus });

        renderDialog();
        await selectRemoteTrainer(user);
        await user.click(await screen.findByRole('checkbox', { name: /CUDA 1 — RTX 3090/i }));

        expect(await screen.findByText(/can train on one GPU or on all of them/)).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled();
    });

    it('auto-selects every free GPU and keeps them when auto-select is unticked', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        runningRemoteJob({ type: 'cuda', index: null, all_devices: false, indices: [0, 1] });
        mockRemoteHealth({ capabilities: ['all_devices', 'device_indices'], devices: fourCudaGpus });
        const submitted = captureSubmission();

        renderDialog();
        await selectRemoteTrainer(user);
        await user.click(await screen.findByRole('checkbox', { name: 'Auto-select all free GPUs' }));

        const gpu = (index: number) => screen.getByRole('checkbox', { name: new RegExp(`CUDA ${index} — RTX 3090`) });
        expect(gpu(0)).not.toBeChecked();
        expect(gpu(0)).toHaveAccessibleName(/· busy/);
        expect(gpu(1)).not.toBeChecked();
        expect(gpu(2)).toBeChecked();
        expect(gpu(3)).toBeChecked();
        expect(gpu(2)).toBeDisabled();

        await user.click(screen.getByRole('checkbox', { name: 'Auto-select all free GPUs' }));
        expect(gpu(2)).toBeEnabled();
        expect(gpu(2)).toBeChecked();
        expect(gpu(3)).toBeChecked();

        await user.click(screen.getByRole('checkbox', { name: 'Auto-select all free GPUs' }));
        await goToLastStep(user);
        await user.click(screen.getByRole('button', { name: 'Train' }));
        await waitFor(() =>
            expect(submitted.body?.device).toEqual({ type: 'cuda', index: null, all_devices: false, indices: [2, 3] })
        );
    });

    it('auto-selects all GPUs as an all-GPU job when every one is free', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        mockRemoteHealth({ capabilities: ['all_devices', 'device_indices'], devices: fourCudaGpus });
        const submitted = captureSubmission();

        renderDialog();
        await selectRemoteTrainer(user);
        await user.click(await screen.findByRole('checkbox', { name: 'Auto-select all free GPUs' }));
        await goToLastStep(user);
        await user.click(screen.getByRole('button', { name: 'Train' }));
        await waitFor(() => expect(submitted.body?.device).toEqual({ type: 'cuda', index: null, all_devices: true }));
    });

    it('re-picks the free GPUs at the final health check when auto-selecting', async () => {
        const user = userEvent.setup();
        let finalCheck = false;
        mockProjectWithRemoteTrainer();
        runningRemoteJob({ type: 'cuda', index: null, all_devices: false, indices: [0, 1] });
        server.use(
            http.get('/api/remote-trainers/{remote_trainer_id}/health', () =>
                HttpResponse.json({
                    ...healthyRemoteTrainer,
                    capabilities: ['all_devices', 'device_indices'],
                    devices: fourCudaGpus.map((device) => ({ ...device, busy: finalCheck && device.index === 3 })),
                })
            )
        );
        const submitted = captureSubmission();

        renderDialog();
        await selectRemoteTrainer(user);
        await user.click(await screen.findByRole('checkbox', { name: 'Auto-select all free GPUs' }));
        await goToLastStep(user);
        finalCheck = true;
        await user.click(screen.getByRole('button', { name: 'Train' }));
        await waitFor(() => expect(submitted.body?.device).toEqual({ type: 'cuda', index: 2, all_devices: false }));
    });

    it('blocks auto-select while every GPU is busy', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        mockRemoteHealth({
            capabilities: ['all_devices', 'device_indices'],
            devices: fourCudaGpus.slice(0, 2).map((device) => ({ ...device, busy: true })),
        });

        renderDialog();
        await selectRemoteTrainer(user);
        await user.click(await screen.findByRole('checkbox', { name: 'Auto-select all free GPUs' }));

        expect(await screen.findByText(/Every GPU is busy right now/)).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled();
    });

    it('treats only the GPUs of a running chosen-GPU job as busy', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        runningRemoteJob({ type: 'cuda', index: null, all_devices: false, indices: [0, 1] });
        mockRemoteHealth({ capabilities: ['all_devices', 'device_indices'], devices: fourCudaGpus });
        const submitted = captureSubmission();

        renderDialog();
        await selectRemoteTrainer(user);
        expect(await screen.findByRole('checkbox', { name: /CUDA 2 — RTX 3090/i })).toBeChecked();
        await goToLastStep(user);
        await user.click(screen.getByRole('button', { name: 'Train' }));
        await waitFor(() => expect(submitted.body?.device).toEqual({ type: 'cuda', index: 2, all_devices: false }));
    });

    it('submits the first free remote GPU without an explicit GPU choice', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        runningRemoteJob({ type: 'cuda', index: 0, all_devices: false });
        mockRemoteHealth({
            devices: [
                { type: 'cuda', index: 0, name: 'GPU zero', memory: 8_000_000_000 },
                { type: 'cuda', index: 1, name: 'GPU one', memory: 24_000_000_000 },
            ],
        });
        const submitted = captureSubmission();

        renderDialog();
        await selectRemoteTrainer(user);
        expect(await screen.findByRole('checkbox', { name: /CUDA 1 — GPU one/i })).toBeChecked();
        await goToLastStep(user);
        await user.click(screen.getByRole('button', { name: 'Train' }));
        await waitFor(() => expect(submitted.body?.device).toEqual({ type: 'cuda', index: 1, all_devices: false }));
    });

    it('refreshes the automatic GPU choice after the final health check', async () => {
        const user = userEvent.setup();
        let finalCheck = false;
        mockProjectWithRemoteTrainer();
        runningRemoteJob({ type: 'cuda', index: 1, all_devices: false });
        server.use(
            http.get('/api/remote-trainers/{remote_trainer_id}/health', () =>
                HttpResponse.json({
                    ...healthyRemoteTrainer,
                    devices: [
                        { type: 'cuda', index: 0, name: 'GPU zero', memory: 8_000_000_000, busy: finalCheck },
                        { type: 'cuda', index: 1, name: 'GPU one', memory: 8_000_000_000 },
                        { type: 'cuda', index: 2, name: 'GPU two', memory: 8_000_000_000 },
                    ],
                })
            )
        );
        const submitted = captureSubmission();

        renderDialog();
        await selectRemoteTrainer(user);
        expect(await screen.findByRole('checkbox', { name: /CUDA 0 — GPU zero/i })).toBeChecked();
        await goToLastStep(user);
        finalCheck = true;
        await user.click(screen.getByRole('button', { name: 'Train' }));
        await waitFor(() => expect(submitted.body?.device).toEqual({ type: 'cuda', index: 2, all_devices: false }));
    });

    it('marks a GPU used by another trainer busy without any Studio jobs', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        mockRemoteHealth({
            devices: [
                { type: 'cuda', index: 0, name: 'GPU zero', memory: 8_000_000_000, busy: true },
                { type: 'cuda', index: 1, name: 'GPU one', memory: 8_000_000_000, busy: false },
            ],
        });
        renderDialog();
        await user.click(await screen.findByRole('button', { name: /this machine \(local\)/i }));
        const trainerOption = await screen.findByRole('option', { name: new RegExp(remoteTrainer.name) });
        await waitFor(() => expect(within(trainerOption).getByText('1/2 GPUs free')).toBeInTheDocument());
        await user.click(trainerOption);
        expect(await screen.findByRole('checkbox', { name: /CUDA 1 — GPU one/i })).toBeChecked();
        expect(screen.getByRole('checkbox', { name: /CUDA 0 — GPU zero/i })).toHaveAccessibleName(/· busy/);
    });

    it.each([undefined, 0])(
        'marks a running job’s GPU busy (device index %s) but keeps the other GPUs selectable',
        async (index) => {
            const user = userEvent.setup();
            mockProjectWithRemoteTrainer();
            server.use(
                http.get('/api/jobs', () =>
                    HttpResponse.json([
                        getMockedTrainJob({
                            payload: getMockedTrainJobPayload({
                                training_target: 'remote',
                                remote_trainer_id: remoteTrainerId,
                                ...(index === undefined
                                    ? {}
                                    : { device: { type: 'cuda' as const, index, all_devices: false } }),
                            }),
                        }),
                    ])
                )
            );
            mockRemoteHealth({
                devices: [
                    { type: 'cuda', index: 0, name: 'GPU zero', memory: 8_000_000_000 },
                    { type: 'cuda', index: 1, name: 'GPU one', memory: 24_000_000_000 },
                    { type: 'cuda', index: 2, name: 'GPU two', memory: 24_000_000_000 },
                ],
            });

            renderDialog();
            await user.click(await screen.findByRole('button', { name: /this machine \(local\)/i }));
            const trainerOption = await screen.findByRole('option', { name: new RegExp(remoteTrainer.name) });
            await waitFor(() => expect(within(trainerOption).getByText('2/3 GPUs free')).toBeInTheDocument());
            expect(trainerOption.querySelectorAll('[class*="StatusLight--"]')).toHaveLength(1);
            expect(trainerOption.querySelector('[class*="StatusLight--"]')?.className).toContain(
                'StatusLight--positive'
            );
            await user.click(trainerOption);
            expect(
                screen
                    .getByRole('button', { name: new RegExp(remoteTrainer.name) })
                    .querySelector('[class*="StatusLight--"]')?.className
            ).toContain('StatusLight--positive');
            expect(screen.getByText(/GPU one, .*VRAM/)).toBeInTheDocument();
            const busyGpu = screen.getByRole('checkbox', { name: /CUDA 0 — GPU zero/i });
            const freeGpu = screen.getByRole('checkbox', { name: /CUDA 1 — GPU one/i });
            expect(busyGpu).toHaveAccessibleName(/· busy/);
            expect(freeGpu).not.toHaveAccessibleName(/· busy/);
            expect(freeGpu).toBeChecked();
            // A busy GPU can still be ticked: the job then waits for it.
            await user.click(freeGpu);
            await user.click(busyGpu);
            expect(screen.getByText(/GPU zero, .*VRAM/)).toBeInTheDocument();
        }
    );

    it.each([
        { indices: [], status: '2/2 GPUs free', color: 'positive' },
        { indices: [0, 1], status: '0/2 GPUs free', color: 'yellow' },
    ])('shows an ordinary run-on indicator with busy GPU indices $indices', async ({ indices, status, color }) => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        server.use(
            http.get('/api/jobs', () =>
                HttpResponse.json(
                    indices.map((index) =>
                        getMockedTrainJob({
                            id: `job-${index}`,
                            payload: getMockedTrainJobPayload({
                                training_target: 'remote',
                                remote_trainer_id: remoteTrainerId,
                                device: { type: 'cuda', index, all_devices: false },
                            }),
                        })
                    )
                )
            ),
            http.get('/api/remote-trainers/{remote_trainer_id}/health', () =>
                HttpResponse.json({
                    ...healthyRemoteTrainer,
                    devices: [
                        { type: 'cuda', index: 0, name: 'GPU zero', memory: 8_000_000_000 },
                        { type: 'cuda', index: 1, name: 'GPU one', memory: 24_000_000_000 },
                    ],
                })
            )
        );

        renderDialog();
        await user.click(await screen.findByRole('button', { name: /this machine \(local\)/i }));
        const trainerOption = await screen.findByRole('option', { name: new RegExp(remoteTrainer.name) });
        await waitFor(() => expect(within(trainerOption).getByText(status)).toBeInTheDocument());
        expect(trainerOption.querySelectorAll('[class*="StatusLight--"]')).toHaveLength(1);
        expect(trainerOption.querySelector('[class*="StatusLight--"]')?.className).toContain(`StatusLight--${color}`);
        if (indices.length === 2) {
            await user.click(trainerOption);
            expect(screen.getByRole('checkbox', { name: /CUDA 0 — GPU zero/i })).toBeChecked();
        }
    });

    it.each([
        { busy: false, label: 'Healthy', color: 'positive' },
        { busy: true, label: 'Training in progress', color: 'yellow' },
    ])('keeps the ordinary status label for a single GPU (busy: $busy)', async ({ busy, label, color }) => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        server.use(
            http.get('/api/jobs', () =>
                HttpResponse.json(
                    busy
                        ? [
                              getMockedTrainJob({
                                  payload: getMockedTrainJobPayload({
                                      training_target: 'remote',
                                      remote_trainer_id: remoteTrainerId,
                                      device: { type: 'cuda', index: 0, all_devices: false },
                                  }),
                              }),
                          ]
                        : []
                )
            ),
            http.get('/api/remote-trainers/{remote_trainer_id}/health', () =>
                HttpResponse.json({
                    ...healthyRemoteTrainer,
                    devices: [{ type: 'cuda', index: 0, name: 'Only GPU', memory: 24_000_000_000 }],
                })
            )
        );

        renderDialog();
        await user.click(await screen.findByRole('button', { name: /this machine \(local\)/i }));
        const trainerOption = await screen.findByRole('option', { name: new RegExp(remoteTrainer.name) });
        await waitFor(() => expect(within(trainerOption).getByText(label)).toBeInTheDocument());
        expect(trainerOption).not.toHaveTextContent('/1 GPUs free');
        expect(trainerOption.querySelector('[class*="StatusLight--"]')?.className).toContain(`StatusLight--${color}`);
    });

    it('submits only one job when Train is double-clicked before the request resolves', async () => {
        // The dialog stays open for a moment after the request settles (the parent
        // closes it once `close()` runs), so a fast double-click could previously
        // fire `save()` twice before the button became disabled, submitting two
        // identical jobs.
        const user = userEvent.setup();
        let submitCount = 0;

        mockProjectWithRemoteTrainer();
        server.use(
            http.post('/api/jobs:train', async () => {
                submitCount += 1;
                // Simulate real network/server latency so both clicks land while the
                // first request is still in flight.
                await new Promise((resolve) => setTimeout(resolve, 50));
                return HttpResponse.json({}, { status: 201 });
            })
        );

        renderDialog();
        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
        await goToLastStep(user);

        const trainButton = screen.getByRole('button', { name: 'Train' });

        // Fire both clicks back-to-back, the way a real double-click would,
        // instead of awaiting user-event's full interaction between them.
        void user.click(trainButton);
        void user.click(trainButton);

        await waitFor(() => expect(trainButton).toBeDisabled());
        await new Promise((resolve) => setTimeout(resolve, 100));

        expect(submitCount).toBe(1);
    });

    it('maps the dataset cameras onto the SmolVLA camera slots in dataset order', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();

        renderDialog();
        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
        await user.click(screen.getByLabelText('Select SmolVLA policy'));
        await user.click(screen.getByRole('button', { name: 'Next' }));

        // The dataset's two cameras fill the first two slots; the third stays empty.
        expect(await screen.findByLabelText(/Overview/i, { selector: 'button' })).toHaveTextContent('top');
        expect(screen.getByLabelText(/Gripper/i, { selector: 'button' })).toHaveTextContent('wrist');
        expect(screen.getByLabelText(/Extra/i, { selector: 'button' })).toHaveTextContent('Empty');
        expect(screen.getByRole('button', { name: 'Next' })).toBeEnabled();
    });

    it('blocks the mapping step while a dataset camera fills no slot', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();

        renderDialog();
        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
        await user.click(screen.getByLabelText('Select SmolVLA policy'));
        await user.click(screen.getByRole('button', { name: 'Next' }));

        // Emptying the Gripper slot leaves 'wrist' mapped to nothing at all.
        await user.click(await screen.findByLabelText(/Gripper/i, { selector: 'button' }));
        await user.click(await screen.findByRole('option', { name: 'Empty' }));

        expect(await screen.findByText(/wrist is not mapped yet/i)).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled();
    });

    it('offers only the export formats the policy supports', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();

        renderDialog();
        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
        await user.click(screen.getByLabelText('Select SmolVLA policy'));
        await goToLastStep(user);

        // SmolVLA traces to Torch and OpenVINO only.
        expect(await screen.findByRole('checkbox', { name: /PyTorch/i })).toBeInTheDocument();
        expect(screen.getByRole('checkbox', { name: /OpenVINO/i })).toBeInTheDocument();
        expect(screen.queryByRole('checkbox', { name: /ONNX/i })).not.toBeInTheDocument();
    });

    it('waits for export formats before enabling Train', async () => {
        const user = userEvent.setup();
        let releaseFormats!: () => void;
        const formatsReady = new Promise<void>((resolve) => {
            releaseFormats = resolve;
        });
        mockProjectWithRemoteTrainer();
        server.use(
            http.get('/api/policies/backends', async () => {
                await formatsReady;
                return HttpResponse.json({ act: ['torch'] });
            })
        );

        try {
            renderDialog();
            await user.click(await screen.findByRole('button', { name: /select…/i }));
            await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
            await goToLastStep(user);

            expect(await screen.findByLabelText('Loading export formats')).toBeInTheDocument();
            expect(screen.getByRole('button', { name: 'Train' })).toBeDisabled();
            releaseFormats();
            expect(await screen.findByRole('checkbox', { name: /PyTorch/i })).toBeInTheDocument();
            expect(screen.getByRole('button', { name: 'Train' })).toBeEnabled();
        } finally {
            releaseFormats();
        }
    });

    it('shows a policy export lookup failure instead of claiming the policy has no formats', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        server.use(http.get('/api/policies/backends', () => HttpResponse.json({}, { status: 500 })));

        renderDialog();
        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
        await goToLastStep(user);

        expect(await screen.findByText('Cannot verify export formats on this training target.')).toBeInTheDocument();
        expect(screen.queryByText(/has no export formats/i)).not.toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Train' })).toBeDisabled();
    });

    it('blocks training when no export format is picked', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();

        renderDialog();
        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
        await goToLastStep(user);

        for (const format of [/PyTorch/i, /OpenVINO/i, /ONNX/i, /ExecuTorch/i]) {
            await user.click(await screen.findByRole('checkbox', { name: format }));
        }

        expect(await screen.findByText(/at least one export format/i)).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Train' })).toBeDisabled();
    });

    it('submits the camera mapping and the picked export formats', async () => {
        const user = userEvent.setup();
        let submitted: Record<string, unknown> | null = null;

        mockProjectWithRemoteTrainer();
        server.use(
            http.post('/api/jobs:train', async ({ request }) => {
                submitted = (await request.json()) as Record<string, unknown>;
                return HttpResponse.json({}, { status: 201 });
            })
        );

        renderDialog();
        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
        await user.click(screen.getByLabelText('Select SmolVLA policy'));
        await goToLastStep(user);
        await user.click(await screen.findByRole('checkbox', { name: /PyTorch/i }));
        await user.click(screen.getByRole('button', { name: 'Train' }));

        await waitFor(() => expect(submitted).not.toBeNull());
        expect(submitted).toMatchObject({
            // Keyed by camera name: the policy reads its images as `images.<name>`,
            // so the dataset's `observation.images.` prefix must not ride along.
            image_key_reorder_map: { top: 0, wrist: 1 },
            // Unfilled slots are skipped rather than trained on masked empty images.
            num_cameras: 0,
            export_backends: ['openvino'],
        });
    });

    it('sends no camera mapping for a policy without a fixed camera order', async () => {
        const user = userEvent.setup();
        let submitted: Record<string, unknown> | null = null;

        mockProjectWithRemoteTrainer();
        server.use(
            http.post('/api/jobs:train', async ({ request }) => {
                submitted = (await request.json()) as Record<string, unknown>;
                return HttpResponse.json({}, { status: 201 });
            })
        );

        renderDialog();
        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
        await goToLastStep(user);
        await user.click(screen.getByRole('button', { name: 'Train' }));

        await waitFor(() => expect(submitted).not.toBeNull());
        expect(submitted).toMatchObject({ image_key_reorder_map: {}, num_cameras: 0 });
        expect(submitted).toHaveProperty('export_backends', ['torch', 'openvino', 'onnx', 'executorch']);
    });

    it('skips the camera mapping when retraining, since the checkpoint keeps its own', async () => {
        const user = userEvent.setup();
        let submitted: Record<string, unknown> | null = null;

        mockProjectWithRemoteTrainer();
        server.use(
            http.post('/api/jobs:train', async ({ request }) => {
                submitted = (await request.json()) as Record<string, unknown>;
                return HttpResponse.json({}, { status: 201 });
            })
        );

        renderDialog({ baseModel: { ...baseModel, policy: 'smolvla' } });
        // The dataset is preselected from the base model, but Next stays disabled
        // until the project has loaded it.
        await waitFor(() => expect(screen.getByRole('button', { name: 'Next' })).toBeEnabled());
        await user.click(screen.getByRole('button', { name: 'Next' }));

        expect(await screen.findByRole('slider', { name: /batch size/i })).toBeInTheDocument();

        await goToLastStep(user);
        await user.click(screen.getByRole('button', { name: 'Train' }));

        await waitFor(() => expect(submitted).not.toBeNull());
        expect(submitted).toMatchObject({ image_key_reorder_map: {}, num_cameras: 0 });
    });

    it('offers only policies available in the backend and blocks an unavailable default', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        server.use(
            http.get('/api/policies/available', () =>
                HttpResponse.json([
                    { id: 'smolvla', name: 'SmolVLA', description: 'SmolVLA policy', min_vram: 3 * 1024 ** 3 },
                ])
            )
        );

        renderDialog();
        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));

        expect(await screen.findByLabelText('Select SmolVLA policy')).toBeInTheDocument();
        expect(screen.queryByLabelText('Select ACT policy')).not.toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled();
        await user.click(screen.getByLabelText('Select SmolVLA policy'));
        expect(screen.getByRole('button', { name: 'Next' })).toBeEnabled();
    });

    it('shows policies installed on the selected remote trainer even if absent locally', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        server.use(
            http.get('/api/policies/available', ({ request }) =>
                HttpResponse.json(
                    new URL(request.url).searchParams.get('remote_trainer_id') === remoteTrainerId
                        ? [{ id: 'pi05', name: 'Pi0.5', description: 'remote', min_vram: null }]
                        : [{ id: 'act', name: 'ACT', description: 'local', min_vram: null }]
                )
            )
        );
        renderDialog();
        expect(await screen.findByLabelText('Select ACT policy')).toBeInTheDocument();
        expect(screen.queryByLabelText('Select Pi0.5 policy')).not.toBeInTheDocument();
        await user.click(screen.getByRole('button', { name: /this machine \(local\)/i }));
        await user.click(await screen.findByRole('option', { name: remoteTrainer.name }));
        expect(await screen.findByLabelText('Select Pi0.5 policy')).toBeInTheDocument();
        expect(screen.queryByLabelText('Select ACT policy')).not.toBeInTheDocument();
    });

    it('blocks training when policy availability cannot be loaded', async () => {
        mockProjectWithRemoteTrainer();
        server.use(http.get('/api/policies/available', () => HttpResponse.json([], { status: 500 })));

        renderDialog();
        expect(
            await screen.findByText('Cannot verify policies on this training target. Check its connection.')
        ).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Next' })).toBeDisabled();
    });

    it.each([
        ['aws_batch', 'cpu', null],
        ['modal', 'cpu', null],
        ['modal', 'xpu', 'H100'],
        ['modal', 'cpu', 'A100-80GB'],
        ['modal', 'cpu', 'A10G'],
        ['modal', 'cpu', 'L4'],
        ['modal', 'cpu', 'A100-40GB'],
        ['modal', 'cpu', 'L40S'],
        ['modal', 'cpu', 'H200'],
    ] as const)(
        'submits %s training from a %s host with %s GPU override and no physical device selection',
        async (mode, localDeviceType, gpu) => {
            const user = userEvent.setup();
            mockProjectWithRemoteTrainer();
            const batchTrainer =
                mode === 'modal'
                    ? getMockedRemoteTrainer({
                          id: remoteTrainerId,
                          name: 'Modal Provider',
                          connection_mode: 'modal',
                          url: null,
                          connection: {
                              connection_mode: 'modal',
                              app_name: 'physicalai-trainer',
                              function_name: 'train',
                              volume_name: 'physicalai-training',
                              environment_name: 'main',
                          },
                      })
                    : getMockedRemoteTrainer({
                          id: remoteTrainerId,
                          name: 'AWS Provider',
                          connection_mode: 'aws_batch',
                          url: null,
                          connection: {
                              connection_mode: 'aws_batch',
                              schema_version: 1,
                              profile_name: 'studio',
                              region: 'us-east-1',
                              studio_role_arn: 'arn:aws:iam::123:role/studio',
                              bucket: 'jobs-bucket',
                              targets: {
                                  'g4dn.2xlarge': { queue: 'small', job_definition: 'small' },
                                  'g6e.2xlarge': { queue: 'medium', job_definition: 'medium' },
                              },
                          },
                      });
            let submitted: Record<string, unknown> | null = null;
            server.use(
                http.get('/api/system/devices/training', () =>
                    HttpResponse.json({
                        mode: 'local',
                        remote_available: true,
                        devices: [{ type: localDeviceType, index: 0, name: 'Local device' }],
                    })
                ),
                http.get('/api/remote-trainers', () => HttpResponse.json([batchTrainer])),
                http.get('/api/remote-trainers/providers/modal/schema', () =>
                    gpu === null
                        ? HttpResponse.error()
                        : HttpResponse.json({ gpu_choices: [{ value: gpu, label: `${gpu} from Studio` }] })
                ),
                http.get('/api/remote-trainers/{remote_trainer_id}/health', () =>
                    HttpResponse.json({
                        ...healthyRemoteTrainer,
                        devices: [
                            { type: 'cuda', name: 'g4dn.2xlarge', index: 0 },
                            { type: 'cuda', name: 'g6e.2xlarge', index: 1 },
                        ],
                    })
                ),
                http.post('/api/jobs:train', async ({ request }) => {
                    submitted = (await request.json()) as Record<string, unknown>;
                    return HttpResponse.json({}, { status: 201 });
                })
            );
            renderDialog();
            await user.click(await screen.findByRole('button', { name: /select…/i }));
            await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
            await user.click(screen.getByRole('button', { name: /this machine \(local\)/i }));
            await user.click(await screen.findByRole('option', { name: batchTrainer.name }));
            expect(screen.queryByText(/Applies to this training job only/)).not.toBeInTheDocument();
            if (mode === 'modal') {
                const gpuPicker = screen.getByRole('button', { name: /GPU$/ });
                expect(gpuPicker).toHaveTextContent('Deployment default');
                if (gpu !== null) {
                    await waitFor(() => expect(gpuPicker).toBeEnabled());
                    await user.click(gpuPicker);
                    expect(
                        screen.getByRole('option', { name: 'Deployment default', selected: true })
                    ).toBeInTheDocument();
                    await user.click(await screen.findByRole('option', { name: `${gpu} from Studio` }));
                } else {
                    expect(await screen.findByText(/could not load Modal GPU overrides/i)).toBeInTheDocument();
                }
            } else {
                expect(screen.queryByRole('button', { name: /GPU$/ })).not.toBeInTheDocument();
            }
            await user.click(screen.getByRole('button', { name: 'Next' }));
            const autoScaleBatchSize = screen.getByRole('switch', { name: 'Auto' });
            if (mode === 'modal') {
                expect(autoScaleBatchSize).toBeEnabled();
                expect(screen.getByText('BF16 Mixed recommended for CUDA')).toBeInTheDocument();
            } else {
                expect(autoScaleBatchSize).toBeDisabled();
            }
            await goToLastStep(user);
            await user.click(screen.getByRole('button', { name: 'Train' }));
            await waitFor(() => expect(submitted).not.toBeNull());
            expect(submitted).toMatchObject({
                training_target: 'remote',
                remote_trainer_id: remoteTrainerId,
                policy: 'act',
                precision: mode === 'modal' ? 'bf16-mixed' : '32-true',
            });
            expect(submitted).not.toHaveProperty('device');
            expect(submitted).not.toHaveProperty('instance_type');
            if (mode === 'modal') {
                if (gpu === null) {
                    expect(submitted).not.toHaveProperty('backend_options');
                } else {
                    expect(submitted).toHaveProperty('backend_options', { type: 'modal', gpu });
                }
            } else {
                expect(submitted).not.toHaveProperty('backend_options');
            }
        }
    );

    it('walks through the wizard steps and back', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();

        renderDialog();
        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));

        // ACT has no fixed camera order, so Next lands on the training parameters
        // rather than on a feature-mapping step.
        await user.click(screen.getByRole('button', { name: 'Next' }));
        expect(await screen.findByRole('slider', { name: 'Batch Size' })).toBeInTheDocument();
        expect(screen.getByRole('status')).toHaveTextContent('8');
        expect(screen.queryByText(/total\)/)).not.toBeInTheDocument();

        // Every step past the first recaps what the setup step settled.
        expect(screen.getByText('Test dataset')).toBeInTheDocument();
        expect(screen.getByText('ACT')).toBeInTheDocument();

        await user.click(screen.getByRole('button', { name: 'Next' }));
        // ACT exports to all four formats, and all of them are picked by default.
        expect(await screen.findByRole('checkbox', { name: /PyTorch/i })).toBeChecked();
        expect(screen.getByRole('checkbox', { name: /ExecuTorch/i })).toBeChecked();
        expect(screen.getByRole('button', { name: 'Train' })).toBeEnabled();

        await user.click(screen.getByRole('button', { name: 'Back' }));
        expect(await screen.findByRole('slider', { name: /batch size/i })).toBeInTheDocument();
    });

    describe('image augmentation', () => {
        const submitAndCapturePayload = async (toggle: boolean) => {
            const user = userEvent.setup();
            let body: Record<string, unknown> | undefined;

            mockProjectWithRemoteTrainer();
            server.use(
                http.post('/api/jobs:train', async ({ request }) => {
                    body = (await request.json()) as Record<string, unknown>;
                    return HttpResponse.json({}, { status: 201 });
                })
            );

            renderDialog();

            await user.click(await screen.findByRole('button', { name: /select…/i }));
            await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
            if (toggle) {
                // The checkbox lives on the training parameters step, one Next away for ACT.
                await user.click(screen.getByRole('button', { name: 'Next' }));
                await user.click(await screen.findByRole('checkbox', { name: /augment images/i }));
            }
            await goToLastStep(user);
            await user.click(screen.getByRole('button', { name: 'Train' }));

            await waitFor(() => expect(body).toBeDefined());
            return body;
        };

        it('is off unless the user opts in', async () => {
            expect(await submitAndCapturePayload(false)).toMatchObject({ augment_images: false });
        });

        it('is submitted when the checkbox is ticked', async () => {
            expect(await submitAndCapturePayload(true)).toMatchObject({ augment_images: true });
        });
    });

    it('hides LoRA fine-tuning controls for a policy without PEFT support', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();

        renderDialog();
        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));

        // ACT has no PEFT support, so its training parameters step offers no LoRA.
        await user.click(screen.getByRole('button', { name: 'Next' }));
        expect(await screen.findByRole('slider', { name: /batch size/i })).toBeInTheDocument();

        expect(screen.queryByText('LoRA fine-tuning')).not.toBeInTheDocument();
    });

    it('shows LoRA fine-tuning controls for Pi0.5', async () => {
        const user = userEvent.setup();
        mockProjectWithRemoteTrainer();
        // Pi0.5 is gated behind a Hugging Face token by default, which blocks Next;
        // this test is about the LoRA controls, not the gate.
        server.use(
            http.get('/api/policies/{policy}/training-backend/{backend}/huggingface-access', () =>
                HttpResponse.json({ requirements: [] })
            )
        );

        renderDialog();
        await user.click(await screen.findByRole('button', { name: /select…/i }));
        await user.click(await screen.findByRole('option', { name: 'Test dataset' }));
        await user.click(screen.getByLabelText('Select Pi0.5 policy'));

        // Pi0.5 reads no fixed camera order, so one Next lands on the training parameters.
        await waitFor(() => expect(screen.getByRole('button', { name: 'Next' })).toBeEnabled());
        await user.click(screen.getByRole('button', { name: 'Next' }));

        expect(await screen.findByText('LoRA fine-tuning')).toBeInTheDocument();

        // Rank/alpha/dropout/DoRA are hidden until LoRA itself is enabled.
        expect(screen.queryByText('LoRA rank')).not.toBeInTheDocument();
        await user.click(screen.getByRole('checkbox', { name: 'LoRA fine-tuning' }));
        expect(await screen.findByText('LoRA rank')).toBeInTheDocument();
    });
});
