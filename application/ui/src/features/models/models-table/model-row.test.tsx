import { rs } from '@rstest/core';
import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { SchemaModel, SchemaTrainJob } from '../../../api/openapi-spec';
import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { getMockedDataset } from '../../../test-utils/mocks/mock-dataset';
import { getMockedEnvironment } from '../../../test-utils/mocks/mock-environment';
import { getMockedRecordingEnvironment } from '../../../test-utils/mocks/mock-recording-environment';
import { getMockedTrainJobPayload } from '../../../test-utils/mocks/mock-train-job-payload';
import { render } from '../../../test-utils/render';
import { durationBetween } from '../shared/duration';
import { ModelRow } from './model-row';

/**
 * jsdom does not implement `EventSource`, and MSW does not intercept it (no
 * EventSource interceptor exists in `@mswjs/interceptors`). `MetricsContent`
 * calls the real browser `EventSource` via `fetchSSE`, so it must be stubbed
 * here or the panel would throw `ReferenceError: EventSource is not defined`.
 * The stub resolves the stream immediately so the async iterator in
 * `fetchSSE` terminates without hanging the test.
 */
class ImmediatelyClosingEventSource extends EventTarget {
    onmessage: ((event: { data: string }) => void) | null = null;
    onerror: (() => void) | null = null;

    constructor() {
        super();
        queueMicrotask(() => this.onmessage?.({ data: 'DONE' }));
    }

    close() {}
}

const model: SchemaModel = {
    id: 'model-1',
    name: 'pick-and-place',
    path: '/models/pick-and-place',
    policy: 'act',
    properties: {},
    project_id: 'project-1',
    dataset_id: null,
    snapshot_id: null,
    train_job_id: 'job-1',
    parent_model_id: null,
    version: 1,
    created_at: '2026-07-14T12:00:00Z',
    available_backends: [],
    lora_enabled: false,
    lora_use_dora: false,
    snapflow_enabled: false,
};

const trainingJob: SchemaTrainJob = {
    issues: [],
    id: 'job-1',
    project_id: 'project-1',
    progress: 100,
    status: 'completed',
    message: 'Job created',
    start_time: '2026-07-14T10:00:00Z',
    end_time: '2026-07-14T10:30:00Z',
    created_at: '2026-07-14T09:00:00Z',
    type: 'training',
    payload: getMockedTrainJobPayload(),
};

const modelDetailResponse = {
    model,
    exports: [],
    training_summary: null,
    hparams: null,
};

const dataset = getMockedDataset();

const environment = getMockedEnvironment();

const renderModelRow = ({
    modelOverride,
    trainingJobOverride,
    onDelete = rs.fn(),
    onViewLogs = rs.fn(),
}: {
    modelOverride?: Partial<SchemaModel>;
    trainingJobOverride?: SchemaTrainJob;
    onDelete?: () => void;
    onViewLogs?: () => void;
} = {}) => {
    return render(
        <ModelRow
            model={{ ...model, ...modelOverride }}
            trainingJob={trainingJobOverride}
            onDelete={onDelete}
            onViewLogs={onViewLogs}
        />
    );
};

describe('ModelRow', () => {
    beforeAll(() => {
        rs.stubGlobal('EventSource', ImmediatelyClosingEventSource);
    });

    afterAll(() => {
        rs.unstubAllGlobals();
    });

    beforeEach(() => {
        server.use(
            http.get('/api/models/{model_id}', () => HttpResponse.json(modelDetailResponse)),
            http.get('/api/policies/backends', () => HttpResponse.json({})),
            http.get('/api/dataset/{dataset_id}', () => HttpResponse.json(dataset)),
            http.get('/api/dataset/{dataset_id}/recording-environments', () => HttpResponse.json([])),
            http.get('/api/projects/{project_id}/environments/{environment_id}', () => HttpResponse.json(environment))
        );
    });

    it('renders the model name, formatted created date, duration, and uppercased architecture', () => {
        renderModelRow({ trainingJobOverride: trainingJob });

        const expectedDuration = durationBetween(trainingJob.start_time as string, trainingJob.end_time as string);

        expect(screen.getByText('pick-and-place')).toBeInTheDocument();
        expect(screen.getByText(new Date(model.created_at as string).toLocaleString())).toBeInTheDocument();
        expect(screen.getByText(expectedDuration)).toBeInTheDocument();
        expect(screen.getByText('ACT')).toBeInTheDocument();
    });

    it('falls back to the — placeholder when the training job has no start/end time', () => {
        renderModelRow({ trainingJobOverride: { ...trainingJob, start_time: null, end_time: null } });

        expect(screen.getByText('—')).toBeInTheDocument();
    });

    it('falls back to the — placeholder when there is no training job at all', () => {
        renderModelRow();

        expect(screen.getByText('—')).toBeInTheDocument();
    });

    it('does not render a LoRA badge when lora_enabled is false', () => {
        renderModelRow();

        expect(screen.queryByText('LoRA')).not.toBeInTheDocument();
        expect(screen.queryByText('DoRA')).not.toBeInTheDocument();
    });

    it('renders a LoRA badge when lora_enabled is true', () => {
        renderModelRow({ modelOverride: { lora_enabled: true, lora_use_dora: false } });

        expect(screen.getByText('LoRA')).toBeInTheDocument();
    });

    it('renders a DoRA badge when lora_use_dora is true', () => {
        renderModelRow({ modelOverride: { lora_enabled: true, lora_use_dora: true } });

        expect(screen.getByText('DoRA')).toBeInTheDocument();
    });

    it('renders the v{n} suffix only when version > 1', () => {
        renderModelRow({ modelOverride: { version: 1 } });

        expect(screen.queryByText(/^v\d+$/)).not.toBeInTheDocument();

        renderModelRow({ modelOverride: { version: 2 } });

        expect(screen.getByText('v2')).toBeInTheDocument();
    });

    it('renders the Dataset name and an Environment placeholder when no recording association exists', async () => {
        const environmentHandler = rs.fn();
        server.use(
            http.get('/api/projects/{project_id}/environments/{environment_id}', () => {
                environmentHandler();
                return HttpResponse.json(environment);
            })
        );

        renderModelRow({ modelOverride: { dataset_id: 'dataset-1' } });

        await waitFor(() => expect(screen.getByTestId('dataset-cell')).toHaveTextContent(dataset.name));
        expect(screen.getByTestId('environment-cell')).toHaveTextContent('-');
        expect(environmentHandler).not.toHaveBeenCalled();
    });

    it('resolves the Environment through the dataset recording association', async () => {
        const associatedEnvironment = getMockedEnvironment({ id: 'environment-2', name: 'Recorded environment' });
        server.use(
            http.get('/api/dataset/{dataset_id}/recording-environments', () =>
                HttpResponse.json([getMockedRecordingEnvironment({ environment_id: associatedEnvironment.id })])
            ),
            http.get('/api/projects/{project_id}/environments/{environment_id}', ({ params }) => {
                expect(params.environment_id).toBe(associatedEnvironment.id);
                return HttpResponse.json(associatedEnvironment);
            })
        );

        renderModelRow({ modelOverride: { dataset_id: dataset.id } });

        await waitFor(() =>
            expect(screen.getByTestId('environment-cell')).toHaveTextContent(associatedEnvironment.name)
        );
    });

    it('shows "-" in the Dataset and Environment cells and makes no dataset request when dataset_id is null', async () => {
        const datasetHandler = rs.fn(() => HttpResponse.error());
        server.use(http.get('/api/dataset/{dataset_id}', datasetHandler));

        renderModelRow({ modelOverride: { dataset_id: null }, trainingJobOverride: trainingJob });

        expect(await screen.findByTestId('dataset-cell')).toHaveTextContent('-');
        expect(screen.getByTestId('environment-cell')).toHaveTextContent('-');
        expect(datasetHandler).not.toHaveBeenCalled();
    });

    it('shows the remote_trainer_name in the Trainer column when set', () => {
        renderModelRow({
            trainingJobOverride: {
                ...trainingJob,
                payload: {
                    ...trainingJob.payload,
                    training_target: 'remote',
                    remote_trainer_id: 'remote-trainer-1',
                    remote_trainer_name: 'managed-trainer',
                },
            },
        });

        expect(screen.getByTestId('trainer-cell')).toHaveTextContent('managed-trainer');
    });

    it('shows Local in the Trainer column for a local job', () => {
        renderModelRow({ trainingJobOverride: trainingJob });

        expect(screen.getByTestId('trainer-cell')).toHaveTextContent('Local');
    });

    it('shows "-" in the Trainer column when there is no trainingJob at all', () => {
        renderModelRow();

        expect(screen.getByTestId('trainer-cell')).toHaveTextContent('-');
    });

    it('badges a model whose checkpoint was distilled with SnapFlow', () => {
        renderModelRow({ modelOverride: { snapflow_enabled: true } });

        expect(screen.getByText('SnapFlow')).toBeInTheDocument();
    });

    it('leaves an ordinary flow-matching model unbadged', () => {
        renderModelRow({ modelOverride: { snapflow_enabled: false } });

        expect(screen.queryByText('SnapFlow')).not.toBeInTheDocument();
    });

    it('does not render the detail panel initially', () => {
        renderModelRow();

        expect(screen.queryByRole('tab', { name: 'Model formats' })).not.toBeInTheDocument();
    });

    it('reveals the panel tabs when the row is clicked', async () => {
        const user = userEvent.setup();
        renderModelRow();

        await user.click(screen.getByText('pick-and-place'));

        expect(await screen.findByRole('tab', { name: 'Model formats' })).toBeInTheDocument();
        expect(screen.getByRole('tab', { name: 'Model Metrics' })).toBeInTheDocument();
        // TODO: Remove the comment once training datasets are supported
        /*expect(screen.getByRole('tab', { name: 'Training Datasets' })).toBeInTheDocument();*/
        expect(screen.getByRole('tab', { name: 'Training Details' })).toBeInTheDocument();
    });

    it('does not collapse the row when a tab inside the panel is clicked', async () => {
        const user = userEvent.setup();
        renderModelRow();

        await user.click(screen.getByText('pick-and-place'));
        expect(await screen.findByRole('tab', { name: 'Model formats' })).toBeInTheDocument();

        await user.click(screen.getByRole('tab', { name: 'Model Metrics' }));

        expect(screen.getByRole('tab', { name: 'Model formats' })).toBeInTheDocument();
    });

    it('links to the W&B run under the trainer without expanding the row', async () => {
        const url = 'https://wandb.ai/team/physical-ai-studio/runs/123';
        renderModelRow({ trainingJobOverride: { ...trainingJob, extra_info: { wandb_run_url: url } } });

        const link = within(screen.getByTestId('trainer-cell')).getByRole('link', { name: /w&b run/i });
        expect(link).toHaveAttribute('href', url);

        await userEvent.setup().click(link);
        expect(screen.queryByRole('tab', { name: 'Model formats' })).not.toBeInTheDocument();
    });

    it('collapses an expanded row when it is clicked again', async () => {
        const user = userEvent.setup();
        renderModelRow();

        await user.click(screen.getByText('pick-and-place'));
        expect(await screen.findByRole('tab', { name: 'Model formats' })).toBeInTheDocument();

        await user.click(screen.getByText('pick-and-place'));

        expect(screen.queryByRole('tab', { name: 'Model formats' })).not.toBeInTheDocument();
    });

    it('omits Retrain from the overflow menu and disables Logs when train_job_id is absent', async () => {
        const user = userEvent.setup();
        renderModelRow({ modelOverride: { train_job_id: null } });

        await user.click(screen.getByRole('button', { name: 'options' }));

        expect(screen.getByRole('menuitem', { name: 'Logs' })).toBeInTheDocument();
        expect(screen.getByRole('menuitem', { name: 'Download' })).toBeInTheDocument();
        expect(screen.queryByRole('menuitem', { name: 'Retrain' })).not.toBeInTheDocument();
        expect(screen.getByRole('menuitem', { name: 'Rename' })).toBeInTheDocument();
        expect(screen.getByRole('menuitem', { name: 'Delete' })).toBeInTheDocument();
        expect(screen.getByRole('menuitem', { name: 'Logs' }).closest('[aria-disabled]')).toHaveAttribute(
            'aria-disabled',
            'true'
        );
    });

    it('opens the rename dialog from the overflow menu and closes it on cancel', async () => {
        const user = userEvent.setup();
        renderModelRow();

        await user.click(screen.getByRole('button', { name: 'options' }));
        await user.click(screen.getByRole('menuitem', { name: 'Rename' }));

        expect(await screen.findByRole('dialog', { name: 'Rename model' })).toBeInTheDocument();
        expect(screen.getByRole('textbox', { name: /Model name/ })).toHaveValue(model.name);
        await user.click(screen.getByRole('button', { name: 'Cancel' }));
        await waitFor(() => expect(screen.queryByRole('dialog', { name: 'Rename model' })).not.toBeInTheDocument());
    });

    it('renders the Run model button', () => {
        renderModelRow();

        expect(screen.getByRole('button', { name: 'Run model' })).toBeInTheDocument();
    });

    it('keeps missing-policy models visible and downloadable', async () => {
        const user = userEvent.setup();
        renderModelRow({
            modelOverride: {
                policy: 'removed_policy',
            },
        });
        expect(screen.getByText('REMOVED_POLICY')).toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Run model' })).toBeEnabled();
        await user.click(screen.getByRole('button', { name: 'options' }));
        expect(screen.getByRole('menuitem', { name: 'Download' })).not.toHaveAttribute('aria-disabled', 'true');
    });

    it('two rows can be expanded simultaneously', async () => {
        const user = userEvent.setup();
        const secondModel: SchemaModel = { ...model, id: 'model-2', name: 'stack-blocks' };

        render(
            <>
                <ModelRow model={model} trainingJob={undefined} onDelete={rs.fn()} onViewLogs={rs.fn()} />
                <ModelRow model={secondModel} trainingJob={undefined} onDelete={rs.fn()} onViewLogs={rs.fn()} />
            </>
        );

        await user.click(screen.getByText('pick-and-place'));
        await user.click(screen.getByText('stack-blocks'));

        expect(await screen.findAllByRole('tab', { name: 'Model formats' })).toHaveLength(2);
    });

    it('names the disclosure button "Show details for {model.name}" and exposes aria-expanded', async () => {
        const user = userEvent.setup();
        renderModelRow();

        const disclosureButton = screen.getByRole('button', { name: 'Show details for pick-and-place' });
        expect(disclosureButton).toHaveAttribute('aria-expanded', 'false');

        await user.click(disclosureButton);

        expect(await screen.findByRole('tab', { name: 'Model formats' })).toBeInTheDocument();
        expect(disclosureButton).toHaveAttribute('aria-expanded', 'true');
    });

    it('is expandable via the keyboard', async () => {
        const user = userEvent.setup();
        renderModelRow();

        await user.tab();
        expect(screen.getByRole('button', { name: 'Show details for pick-and-place' })).toHaveFocus();

        await user.keyboard('{Enter}');

        expect(await screen.findByRole('tab', { name: 'Model formats' })).toBeInTheDocument();
    });
});
