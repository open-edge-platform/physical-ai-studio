import { Suspense, useState } from 'react';

import {
    Button,
    ButtonGroup,
    Content,
    Dialog,
    DialogContainer,
    Divider,
    Flex,
    Grid,
    Heading,
    Item,
    Loading,
    Picker,
    Text,
} from '@geti-ui/ui';
import { Add } from '@geti-ui/ui/icons';
import { Button as AriaButton } from 'react-aria-components';

import { $api } from '../../../api/client';
import { getApiErrorMessage } from '../../../api/errors';
import type {
    SchemaExportVariantDetail,
    SchemaModel,
    SchemaModelCheckpointDetail,
    SchemaModelExportAction,
    SchemaModelExportJob,
} from '../../../api/openapi-spec';
import { JOBS_QUERY_KEY, useJobCache } from '../../jobs/use-job-cache';
import { INFERENCE_BACKENDS, isExportBackend } from '../inference-backends';
import { AddModelFormatDialog } from './add-model-format-dialog';
import { BackendCard } from './backend-card';
import { CheckpointDistillation } from './checkpoint-distillation';
import { ExportJobControls } from './export-job-controls';

import classes from './model-formats.module.css';

interface ModelExportsProps {
    model: SchemaModel;
}

const cardGridColumns = 'repeat(auto-fill, minmax(min(100%, var(--spectrum-global-dimension-size-4600)), 1fr))';
const backendOrder = ['torch', 'openvino', 'onnx', 'executorch'];

const formatFileSize = (sizeBytes: number): string => {
    const megabytes = sizeBytes / 1024 ** 2;
    return megabytes >= 1024 ? `${(megabytes / 1024).toFixed(1)} GB` : `${megabytes.toFixed(1)} MB`;
};

interface ModelFormatTarget {
    backend: SchemaModelExportAction['backend'];
    variant: SchemaExportVariantDetail['id'];
}

const actionTarget = (action: SchemaModelExportAction): ModelFormatTarget => ({
    backend: action.backend,
    variant: action.operation === 'int8_sym' ? 'int8' : 'original',
});

const targetKey = ({ backend, variant }: ModelFormatTarget) => `${backend}/${variant}`;

const ModelFormatsContents = ({ model }: { model: SchemaModel }) => {
    const [creation, setCreation] = useState<{
        actions: SchemaModelExportAction[];
    } | null>(null);
    const [requestedAction, setRequestedAction] = useState<SchemaModelExportAction | null>(null);
    const [selectedCheckpointId, setSelectedCheckpointId] = useState<string | null>(null);
    const [checkpointToDelete, setCheckpointToDelete] = useState<SchemaModelCheckpointDetail | null>(null);
    const [deleteCheckpointError, setDeleteCheckpointError] = useState<string | null>(null);
    const { data: modelDetail } = $api.useSuspenseQuery('get', '/api/models/{model_id}', {
        params: { path: { model_id: model.id! } },
    });
    const checkpoints = modelDetail.checkpoints ?? [];
    const defaultCheckpointId =
        modelDetail.default_checkpoint_id ?? checkpoints.find((checkpoint) => checkpoint.is_default)?.id;
    const activeCheckpoint =
        checkpoints.find((checkpoint) => checkpoint.id === selectedCheckpointId) ??
        checkpoints.find((checkpoint) => checkpoint.id === defaultCheckpointId) ??
        checkpoints.at(-1);
    const activeCheckpointId = activeCheckpoint?.id;
    const activeExports = activeCheckpoint?.exports ?? modelDetail.exports;
    const activeAvailableActions = activeCheckpoint?.available_actions ?? modelDetail.available_actions ?? [];

    const jobs = $api.useQuery('get', '/api/jobs');
    const { addJob } = useJobCache();
    const exportModel = $api.useMutation('post', '/api/models/{model_id}/exports/{backend}', {
        meta: { invalidates: [[...JOBS_QUERY_KEY]] },
        onSuccess: addJob,
    });
    const optimizeModel = $api.useMutation('post', '/api/models/{model_id}/optimize', {
        meta: { invalidates: [[...JOBS_QUERY_KEY]] },
        onSuccess: addJob,
    });
    const deleteCheckpoint = $api.useMutation('delete', '/api/models/{model_id}/checkpoints/{checkpoint_id}', {
        meta: {
            invalidates: [['get', '/api/models/{model_id}', { params: { path: { model_id: model.id! } } }]],
        },
        onSuccess: () => {
            setDeleteCheckpointError(null);
            setCheckpointToDelete(null);
            setSelectedCheckpointId(null);
        },
        onError: (error) => {
            setDeleteCheckpointError(getApiErrorMessage(error) ?? 'Could not delete checkpoint.');
        },
    });
    const submission = requestedAction?.operation === 'int8_sym' ? optimizeModel : exportModel;
    const allModelJobs = (jobs.data ?? [])
        .filter((job): job is SchemaModelExportJob => job.type === 'model_export' && job.payload.model_id === model.id)
        .toSorted((a, b) => (b.created_at ?? '').localeCompare(a.created_at ?? ''));
    const modelJobs =
        activeCheckpointId === undefined
            ? allModelJobs
            : allModelJobs.filter((job) => (job.payload.checkpoint_id ?? defaultCheckpointId) === activeCheckpointId);
    const isDistilling = jobs.data?.some(
        ({ type, payload, status }) =>
            type === 'training' &&
            payload.training_target === 'local' &&
            payload.distillation?.model_id === model.id &&
            (status === 'pending' || status === 'running')
    );
    const isBusy =
        isDistilling ||
        submission.isPending ||
        allModelJobs.some(({ status }) => status === 'pending' || status === 'running');
    // Job history does not prove an artifact still exists: exports can be removed independently.
    const incompleteJobs = modelJobs.filter(
        (job, index) =>
            job.status !== 'completed' &&
            job.status !== 'canceled' &&
            modelJobs.findIndex(
                ({ payload }) => targetKey(actionTarget(payload)) === targetKey(actionTarget(job.payload))
            ) === index
    );
    const candidates: ModelFormatTarget[] = [
        ...activeExports.flatMap(({ type, variants = [], file_count }) => {
            if (!isExportBackend(type)) return [];
            const targets: ModelFormatTarget[] = variants.map(({ id }) => ({ backend: type, variant: id }));
            // Incomplete originals remain visible without making variant-only backends look incomplete.
            if (variants.length === 0 || (file_count > 0 && !variants.some(({ id }) => id === 'original'))) {
                targets.push({ backend: type, variant: 'original' });
            }
            return targets;
        }),
        ...incompleteJobs.map(({ payload }) => actionTarget(payload)),
        ...(requestedAction && (submission.isPending || submission.isError) ? [actionTarget(requestedAction)] : []),
    ];
    const cards = candidates
        .filter(
            (target, index) => candidates.findIndex((candidate) => targetKey(candidate) === targetKey(target)) === index
        )
        .toSorted(
            (a, b) =>
                backendOrder.indexOf(a.backend) - backendOrder.indexOf(b.backend) ||
                Number(a.variant !== 'original') - Number(b.variant !== 'original')
        );
    const actions = activeAvailableActions
        .filter((action) => !cards.some((target) => targetKey(target) === targetKey(actionTarget(action))))
        .toSorted((a, b) => backendOrder.indexOf(a.backend) - backendOrder.indexOf(b.backend));
    const isExportDisabled = jobs.isPending || jobs.isError || isBusy;
    const checkpointQuery = activeCheckpointId ? { checkpoint_id: activeCheckpointId } : undefined;
    const startExport = (action: SchemaModelExportAction, onSuccess?: () => void) => {
        setRequestedAction(action);
        if (action.operation === 'int8_sym') {
            optimizeModel.mutate({ params: { path: { model_id: model.id! }, query: checkpointQuery } }, { onSuccess });
        } else {
            exportModel.mutate(
                { params: { path: { model_id: model.id!, backend: action.backend }, query: checkpointQuery } },
                { onSuccess }
            );
        }
    };

    return (
        <Flex direction='column' gap='size-200' marginTop='size-400'>
            {activeCheckpoint &&
                (checkpoints.length > 1 || activeCheckpoint.can_distill || activeCheckpoint.distillation_job_id) && (
                    <Flex direction='column' gap='size-100'>
                        <Flex direction='row' alignItems='end' gap='size-150' wrap>
                            <Picker
                                label='Checkpoint'
                                minWidth='size-3600'
                                items={checkpoints}
                                selectedKey={activeCheckpoint.id}
                                onSelectionChange={(key) => {
                                    setDeleteCheckpointError(null);
                                    setRequestedAction(null);
                                    setSelectedCheckpointId(key === null ? null : String(key));
                                }}
                            >
                                {(checkpoint) => {
                                    const exportCount = checkpoint.exports?.length ?? 0;
                                    const exportSummary =
                                        exportCount === 0
                                            ? 'No exports'
                                            : `${exportCount} ${exportCount === 1 ? 'export' : 'exports'}`;
                                    return (
                                        <Item key={checkpoint.id} textValue={checkpoint.label}>
                                            <Text>{checkpoint.label}</Text>
                                            <Text slot='description'>
                                                {checkpoint.parent_checkpoint_id &&
                                                    `SnapFlow from ${checkpoint.parent_checkpoint_id} · `}
                                                {`${formatFileSize(checkpoint.size_bytes)} · ${exportSummary}`}
                                            </Text>
                                        </Item>
                                    );
                                }}
                            </Picker>
                            <CheckpointDistillation
                                modelId={model.id!}
                                checkpoint={activeCheckpoint}
                                isDisabled={isExportDisabled}
                            />
                            {!activeCheckpoint.is_default && (
                                <Button
                                    variant='negative'
                                    style='outline'
                                    isDisabled={isBusy || deleteCheckpoint.isPending}
                                    onPress={() => {
                                        setDeleteCheckpointError(null);
                                        setCheckpointToDelete(activeCheckpoint);
                                    }}
                                >
                                    Delete checkpoint
                                </Button>
                            )}
                        </Flex>
                    </Flex>
                )}
            {isDistilling && (
                <div role='status'>SnapFlow distillation queued or running. Track progress in training jobs.</div>
            )}
            {jobs.isError && (
                <Flex gap='size-100' alignItems='center'>
                    <Text>Unable to load export status.</Text>
                    <Button variant='secondary' onPress={() => jobs.refetch()}>
                        Retry job status
                    </Button>
                </Flex>
            )}
            {jobs.isPending && <div role='status'>Loading export status…</div>}
            {cards.length === 0 && (
                <Text>
                    {actions.length > 0
                        ? 'No model formats yet. Add a model format to export the stored checkpoint.'
                        : 'No exported model formats are available for this model.'}
                </Text>
            )}
            <Grid
                gap='size-200'
                UNSAFE_style={{
                    gridTemplateColumns: cardGridColumns,
                }}
            >
                {cards.map((target) => {
                    const backendType = target.backend;
                    const variant = activeExports
                        .find(({ type }) => type === backendType)
                        ?.variants?.find(({ id }) => id === target.variant);
                    const matchingJobs = modelJobs.filter(
                        ({ payload }) => targetKey(actionTarget(payload)) === targetKey(target)
                    );
                    const job =
                        matchingJobs.find(({ status }) => status === 'pending' || status === 'running') ??
                        matchingJobs[0];
                    const isRequested =
                        requestedAction !== null && targetKey(actionTarget(requestedAction)) === targetKey(target);
                    const isSubmitting = submission.isPending && isRequested;
                    const isExportInProgress =
                        !variant && (isSubmitting || job?.status === 'pending' || job?.status === 'running');
                    const error = isRequested ? submission.error : undefined;
                    const retryAction = activeAvailableActions.find(
                        (action) => targetKey(actionTarget(action)) === targetKey(target)
                    );
                    const optimizeAction =
                        target.variant === 'original'
                            ? actions.find(
                                  (action) => action.backend === backendType && action.operation === 'int8_sym'
                              )
                            : undefined;
                    const statusLabel =
                        INFERENCE_BACKENDS[backendType].label + (target.variant === 'int8' ? ' INT8' : '');
                    return (
                        <BackendCard
                            key={targetKey(target)}
                            backendType={backendType}
                            model={model}
                            checkpointId={activeCheckpointId}
                            variant={variant}
                            variantId={target.variant}
                            isExporting={isExportInProgress}
                            action={optimizeAction}
                            isCreateDisabled={isExportDisabled}
                            onCreate={(action) => setCreation({ actions: [action] })}
                        >
                            {!variant && (
                                <ExportJobControls
                                    key={job?.id}
                                    label={statusLabel}
                                    job={error ? undefined : job}
                                    isSubmitting={isSubmitting}
                                    error={error}
                                    onRetry={retryAction ? () => startExport(retryAction) : undefined}
                                    isRetryDisabled={isExportDisabled}
                                />
                            )}
                        </BackendCard>
                    );
                })}
                {actions.length > 0 && (
                    <AriaButton
                        aria-label='Add model format'
                        className={classes.addCard}
                        isDisabled={isExportDisabled}
                        onPress={() => setCreation({ actions })}
                    >
                        <span className={classes.addTitle}>
                            <Add aria-hidden='true' />
                            <span>Add model format</span>
                        </span>
                        <span>Export to another inference backend</span>
                    </AriaButton>
                )}
            </Grid>
            <DialogContainer
                isKeyboardDismissDisabled={submission.isPending}
                onDismiss={() => {
                    if (!submission.isPending) setCreation(null);
                }}
            >
                {creation !== null && (
                    <AddModelFormatDialog
                        actions={creation.actions}
                        isSubmitting={submission.isPending}
                        isExportDisabled={isExportDisabled}
                        error={submission.error}
                        onExport={(action) => startExport(action, () => setCreation(null))}
                        close={() => setCreation(null)}
                    />
                )}
            </DialogContainer>
            <DialogContainer
                isKeyboardDismissDisabled={deleteCheckpoint.isPending}
                onDismiss={() => {
                    if (!deleteCheckpoint.isPending) {
                        setDeleteCheckpointError(null);
                        setCheckpointToDelete(null);
                    }
                }}
            >
                {checkpointToDelete !== null && (
                    <Dialog>
                        <Heading>Delete checkpoint</Heading>
                        <Divider />
                        <Content>
                            <Flex direction='column' gap='size-200'>
                                <Text>
                                    Permanently delete checkpoint {checkpointToDelete.label} (
                                    {formatFileSize(checkpointToDelete.size_bytes)}) and all of its exports? This cannot
                                    be undone.
                                </Text>
                                {deleteCheckpointError !== null && <div role='alert'>{deleteCheckpointError}</div>}
                            </Flex>
                        </Content>
                        <ButtonGroup>
                            <Button
                                variant='secondary'
                                isDisabled={deleteCheckpoint.isPending}
                                onPress={() => {
                                    setDeleteCheckpointError(null);
                                    setCheckpointToDelete(null);
                                }}
                            >
                                Cancel
                            </Button>
                            <Button
                                variant='negative'
                                isPending={deleteCheckpoint.isPending}
                                onPress={() => {
                                    deleteCheckpoint.mutate({
                                        params: {
                                            path: { model_id: model.id!, checkpoint_id: checkpointToDelete.id },
                                        },
                                    });
                                }}
                            >
                                Delete
                            </Button>
                        </ButtonGroup>
                    </Dialog>
                )}
            </DialogContainer>
        </Flex>
    );
};

export const ModelFormats = ({ model }: ModelExportsProps) => {
    return (
        <Suspense fallback={<Loading mode='inline' size='M' marginY='size-400' />}>
            <ModelFormatsContents model={model} />
        </Suspense>
    );
};
