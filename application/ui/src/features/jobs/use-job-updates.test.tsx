// Copyright (C) 2025-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { toast } from '@geti-ui/ui';
import { rs } from '@rstest/core';
import { act, waitFor } from '@testing-library/react';

import { issueToasts } from '../../components/notification/issue-toasts';
import { createQueryClient } from '../../query-client/query-client';
import { getMockedDatasetImportJob } from '../../test-utils/mocks/mock-dataset-import-job';
import { getMockedModelExportJob } from '../../test-utils/mocks/mock-model-export-job';
import { getMockedOperationalIssue } from '../../test-utils/mocks/mock-operational-issue';
import { getMockedTrainJob } from '../../test-utils/mocks/mock-train-job';
import { getMockedTrainJobPayload } from '../../test-utils/mocks/mock-train-job-payload';
import { renderHook } from '../../test-utils/render';
import { JOBS_QUERY_KEY, SchemaJob } from './use-job-cache';
import { useJobUpdates } from './use-job-updates';

const notify = rs.fn();
rs.mock('../../components/notification/notification.component', () => ({
    notify: (...args: unknown[]) => notify(...args),
}));

let capturedOnMessage: ((event: { data: string }) => void) | undefined;
let capturedOnOpen: (() => void) | undefined;

rs.mock('react-use-websocket', () => ({
    default: (_url: unknown, options: { onMessage?: (event: { data: string }) => void; onOpen?: () => void }) => {
        capturedOnMessage = options.onMessage;
        capturedOnOpen = options.onOpen;
        return { readyState: 1 };
    },
}));

const deliver = (job: SchemaJob) => {
    act(() => {
        capturedOnMessage?.({ data: JSON.stringify({ event: 'JOB_UPDATE', data: job }) });
    });
};

const PROJECT_ID = 'project-1';
const OTHER_PROJECT_ID = 'project-2';

const modelsQueryKey = (project_id: string) =>
    ['get', '/api/projects/{project_id}/models', { params: { path: { project_id } } }] as const;

describe('useJobUpdates', () => {
    it('notifies on global pages and clears authentication warnings after recovery', async () => {
        const close = rs.fn();
        const negative = rs.spyOn(toast, 'negative').mockReturnValue(close);
        const queryClient = createQueryClient();
        const job = getMockedTrainJob({ status: 'running' });
        const issue = getMockedOperationalIssue();
        const waiting = {
            ...job,
            issues: [issue],
            payload: {
                ...job.payload,
                training_target: 'remote' as const,
                remote_trainer_id: 'trainer',
            },
        };
        queryClient.setQueryData(JOBS_QUERY_KEY, [waiting]);
        renderHook(() => useJobUpdates(), { queryClient });
        await waitFor(() => expect(negative).toHaveBeenCalledWith(issue.detail, expect.any(Object)));
        deliver({ ...waiting, issues: [] });
        await waitFor(() => expect(close).toHaveBeenCalled());
        issueToasts.removeSource('jobs');
        negative.mockRestore();
    });
    beforeEach(() => {
        notify.mockClear();
        capturedOnMessage = undefined;
        capturedOnOpen = undefined;
    });

    it('makes a previously unseen job visible in the shared cache', () => {
        const queryClient = createQueryClient();
        queryClient.setQueryData<SchemaJob[]>(JOBS_QUERY_KEY, []);

        renderHook(() => useJobUpdates(PROJECT_ID), { queryClient });

        const job = getMockedTrainJob({ id: 'job-new', project_id: PROJECT_ID });
        deliver(job);

        expect(queryClient.getQueryData<SchemaJob[]>(JOBS_QUERY_KEY)).toEqual([job]);
    });

    it('is idempotent by job id: an update for an already-cached job never duplicates it', () => {
        const queryClient = createQueryClient();
        const job = getMockedTrainJob({ id: 'job-1', project_id: PROJECT_ID, status: 'running', progress: 10 });
        queryClient.setQueryData<SchemaJob[]>(JOBS_QUERY_KEY, [job]);

        renderHook(() => useJobUpdates(PROJECT_ID), { queryClient });

        deliver({ ...job, progress: 55 });

        const jobs = queryClient.getQueryData<SchemaJob[]>(JOBS_QUERY_KEY);
        expect(jobs).toHaveLength(1);
        expect(jobs?.[0].progress).toBe(55);
    });

    it('does not let an event arriving before the initial fetch seed a partial cache', () => {
        const queryClient = createQueryClient();

        renderHook(() => useJobUpdates(PROJECT_ID), { queryClient });

        deliver(getMockedTrainJob({ id: 'job-1', project_id: PROJECT_ID }));

        expect(queryClient.getQueryData<SchemaJob[]>(JOBS_QUERY_KEY)).toBeUndefined();
    });

    it('keeps dataset-import entries intact in the shared cache', () => {
        const queryClient = createQueryClient();
        const importJob = getMockedDatasetImportJob({ id: 'import-1', project_id: PROJECT_ID });
        queryClient.setQueryData<SchemaJob[]>(JOBS_QUERY_KEY, [importJob]);

        renderHook(() => useJobUpdates(PROJECT_ID), { queryClient });

        const updatedImportJob = { ...importJob, progress: 80 };
        deliver(updatedImportJob);

        expect(queryClient.getQueryData<SchemaJob[]>(JOBS_QUERY_KEY)).toEqual([updatedImportJob]);
        expect(notify).not.toHaveBeenCalled();
    });

    it('notifies for a running job in the current project', () => {
        const queryClient = createQueryClient();
        const job = getMockedTrainJob({ id: 'job-1', project_id: PROJECT_ID });
        queryClient.setQueryData<SchemaJob[]>(JOBS_QUERY_KEY, [job]);

        renderHook(() => useJobUpdates(PROJECT_ID), { queryClient });

        deliver({ ...job, status: 'running', message: 'Training started' });

        expect(notify).toHaveBeenCalledWith('info', 'Training started');
    });

    it('does not notify about another project on a project-scoped page', () => {
        const queryClient = createQueryClient();
        const job = getMockedTrainJob({ id: 'job-1', project_id: OTHER_PROJECT_ID });
        queryClient.setQueryData<SchemaJob[]>(JOBS_QUERY_KEY, [job]);

        renderHook(() => useJobUpdates(PROJECT_ID), { queryClient });

        deliver({ ...job, status: 'running', message: 'Training started' });

        expect(notify).not.toHaveBeenCalled();
    });

    it('does not notify on a global (non-project) page', () => {
        const queryClient = createQueryClient();
        const job = getMockedTrainJob({ id: 'job-1', project_id: PROJECT_ID });
        queryClient.setQueryData<SchemaJob[]>(JOBS_QUERY_KEY, [job]);

        renderHook(() => useJobUpdates(undefined), { queryClient });

        deliver({ ...job, status: 'running', message: 'Training started' });

        expect(notify).not.toHaveBeenCalled();
    });

    it("invalidates the completed job's own project models query, not other projects'", () => {
        const queryClient = createQueryClient();
        const job = getMockedTrainJob({ id: 'job-1', project_id: OTHER_PROJECT_ID, status: 'running' });
        queryClient.setQueryData<SchemaJob[]>(JOBS_QUERY_KEY, [job]);

        const otherProjectModels = modelsQueryKey(OTHER_PROJECT_ID);
        const currentProjectModels = modelsQueryKey(PROJECT_ID);
        queryClient.setQueryData(otherProjectModels, []);
        queryClient.setQueryData(currentProjectModels, []);

        renderHook(() => useJobUpdates(PROJECT_ID), { queryClient });

        deliver({ ...job, status: 'completed' });

        expect(queryClient.getQueryState(otherProjectModels)?.isInvalidated).toBe(true);
        expect(queryClient.getQueryState(currentProjectModels)?.isInvalidated).toBe(false);
    });

    it('refreshes the original model after a derived checkpoint is published', () => {
        const queryClient = createQueryClient();
        const key = ['get', '/api/models/{model_id}', { params: { path: { model_id: 'model-1' } } }];
        queryClient.setQueryData(key, {});
        renderHook(() => useJobUpdates(PROJECT_ID), { queryClient });
        deliver(
            getMockedTrainJob({
                status: 'completed',
                payload: getMockedTrainJobPayload({ distillation: { model_id: 'model-1', checkpoint_id: 'step-150' } }),
            })
        );
        expect(queryClient.getQueryState(key)?.isInvalidated).toBe(true);
    });

    it('refreshes jobs, model details and all project model lists whenever the socket (re)connects', () => {
        const queryClient = createQueryClient();
        queryClient.setQueryData<SchemaJob[]>(JOBS_QUERY_KEY, []);
        const modelKey = ['get', '/api/models/{model_id}', { params: { path: { model_id: 'model-1' } } }];
        queryClient.setQueryData(modelKey, {});
        queryClient.setQueryData(modelsQueryKey(PROJECT_ID), []);
        queryClient.setQueryData(modelsQueryKey(OTHER_PROJECT_ID), []);

        renderHook(() => useJobUpdates(PROJECT_ID), { queryClient });

        act(() => {
            capturedOnOpen?.();
        });

        expect(queryClient.getQueryState(JOBS_QUERY_KEY)?.isInvalidated).toBe(true);
        expect(queryClient.getQueryState(modelKey)?.isInvalidated).toBe(true);
        expect(queryClient.getQueryState(modelsQueryKey(PROJECT_ID))?.isInvalidated).toBe(true);
        expect(queryClient.getQueryState(modelsQueryKey(OTHER_PROJECT_ID))?.isInvalidated).toBe(true);
    });

    it.each(['int8_sym', 'export'] as const)('refreshes model details and available backends after %s', (operation) => {
        const queryClient = createQueryClient();
        queryClient.setQueryData(JOBS_QUERY_KEY, []);
        const key = (model_id: string) => ['get', '/api/models/{model_id}', { params: { path: { model_id } } }];
        queryClient.setQueryData(key('model-1'), {});
        queryClient.setQueryData(key('other-model'), {});
        queryClient.setQueryData(modelsQueryKey(PROJECT_ID), []);
        renderHook(() => useJobUpdates(PROJECT_ID), { queryClient });
        deliver(
            getMockedModelExportJob({
                status: 'completed',
                payload: {
                    model_id: 'model-1',
                    cancellation_requested: false,
                    operation,
                    backend: operation === 'export' ? 'torch' : 'openvino',
                },
            })
        );
        expect(queryClient.getQueryState(key('model-1'))?.isInvalidated).toBe(true);
        expect(queryClient.getQueryState(key('other-model'))?.isInvalidated).toBe(false);
        expect(queryClient.getQueryState(modelsQueryKey(PROJECT_ID))?.isInvalidated).toBe(true);
    });
});
