import { ActionButton, AlertDialog, Button, DialogTrigger, Flex, ProgressBar, Text, toast, View } from '@geti-ui/ui';
import { Delete } from '@geti-ui/ui/icons';
import { useNavigate } from 'react-router';

import { $api } from '../../../api/client';
import { SchemaDatasetEvaluationRun, SchemaModel } from '../../../api/openapi-spec';
import { paths } from '../../../paths';
import { StartDatasetEvaluationDialog } from './start-dataset-evaluation-dialog';

function formatBytes(bytes: number): string {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function isRunning(status: SchemaDatasetEvaluationRun['status']): boolean {
    return status === 'pending' || status === 'running';
}

export const ModelEvaluationsTab = ({ model }: { model: SchemaModel }) => {
    const navigate = useNavigate();
    const { data: runs = [] } = $api.useQuery(
        'get',
        '/api/models/{model_id}/evaluations',
        { params: { path: { model_id: model.id! } } },
        {
            refetchInterval: (query) => {
                const list = query.state.data ?? [];
                return list.some((r) => isRunning(r.status)) ? 2000 : false;
            },
        }
    );

    const deleteRun = $api.useMutation('delete', '/api/models/{model_id}/evaluations/{run_id}', {
        meta: {
            invalidates: [['get', '/api/models/{model_id}/evaluations', { params: { path: { model_id: model.id! } } }]],
        },
        onError: () => {
            toast.negative('Could not delete dataset inspection run.');
        },
    });

    const cancelRun = $api.useMutation('post', '/api/models/{model_id}/evaluations/{run_id}/cancel', {
        meta: {
            invalidates: [['get', '/api/models/{model_id}/evaluations', { params: { path: { model_id: model.id! } } }]],
        },
        onError: () => {
            toast.negative('Could not cancel dataset inspection run.');
        },
    });

    return (
        <Flex direction='column' gap='size-200'>
            <Flex justifyContent='space-between' alignItems='center'>
                <Text>
                    Inspect this model offline on selected dataset episodes to compare predicted vs. recorded actions
                    and per-frame attention.
                </Text>
                <DialogTrigger>
                    <Button variant='accent'>Dataset inspection</Button>
                    {(close) => <StartDatasetEvaluationDialog close={close} model={model} />}
                </DialogTrigger>
            </Flex>

            {runs.length === 0 ? (
                <View padding='size-300' backgroundColor='gray-100' borderRadius='regular'>
                    <Text>No dataset inspections yet. Click &ldquo;Dataset inspection&rdquo; to select episodes.</Text>
                </View>
            ) : (
                <Flex direction='column' gap='size-150'>
                    {runs.map((run) => {
                        const active = isRunning(run.status);
                        const episodes = run.episodes ?? [];
                        const avgMae =
                            episodes.length > 0
                                ? episodes.reduce((acc, ep) => acc + ep.mae, 0) / episodes.length
                                : null;
                        const variantLabel =
                            run.variant && run.variant !== 'original' ? ` ${run.variant.toUpperCase()}` : '';
                        return (
                            <View
                                key={run.id}
                                padding='size-200'
                                backgroundColor='gray-100'
                                borderRadius='regular'
                                borderWidth='thin'
                                borderColor='gray-300'
                            >
                                <Flex justifyContent='space-between' alignItems='center' gap='size-200' wrap>
                                    <Flex direction='column' gap='size-50'>
                                        <Flex alignItems='center' gap='size-100'>
                                            <Text UNSAFE_style={{ fontWeight: 600 }}>{run.dataset_name}</Text>
                                            <Text UNSAFE_style={{ opacity: 0.75, fontSize: 12 }}>
                                                {run.episode_indices.length} ep
                                                {run.episode_indices.length === 1 ? '' : 's'} • stride{' '}
                                                {run.frame_stride} • {run.backend.toUpperCase()}
                                                {variantLabel} ({run.device}) • {formatBytes(run.size_bytes)}
                                            </Text>
                                        </Flex>
                                        <Text UNSAFE_style={{ opacity: 0.75, fontSize: 12 }}>
                                            {new Date(run.created_at).toLocaleString()} • Status: {run.status}
                                            {avgMae !== null ? ` • Mean MAE: ${avgMae.toFixed(3)}` : ''}
                                            {run.error ? ` • ${run.error}` : ''}
                                        </Text>
                                        {active && (
                                            <ProgressBar
                                                label={
                                                    run.frames_total > 0
                                                        ? `Inspecting frame ${run.frames_done} / ${run.frames_total}`
                                                        : 'Loading model…'
                                                }
                                                value={Math.round(run.progress * 100)}
                                                isIndeterminate={run.frames_total === 0}
                                                width='size-3600'
                                            />
                                        )}
                                    </Flex>

                                    <Flex alignItems='center' gap='size-100'>
                                        {active ? (
                                            <Button
                                                variant='secondary'
                                                onPress={() =>
                                                    cancelRun.mutate({
                                                        params: { path: { model_id: model.id!, run_id: run.id } },
                                                    })
                                                }
                                            >
                                                Cancel
                                            </Button>
                                        ) : null}
                                        {(episodes.length > 0 || active) && (
                                            <Button
                                                variant='secondary'
                                                onPress={() =>
                                                    navigate(
                                                        paths.project.models.evaluation({
                                                            project_id: model.project_id,
                                                            model_id: model.id!,
                                                            run_id: run.id,
                                                        })
                                                    )
                                                }
                                            >
                                                Open inspector
                                            </Button>
                                        )}
                                        <DialogTrigger>
                                            <ActionButton isQuiet aria-label='Delete inspection run'>
                                                <Delete />
                                            </ActionButton>
                                            <AlertDialog
                                                title='Delete dataset inspection?'
                                                variant='destructive'
                                                primaryActionLabel='Delete'
                                                cancelLabel='Cancel'
                                                onPrimaryAction={() =>
                                                    deleteRun.mutate({
                                                        params: { path: { model_id: model.id!, run_id: run.id } },
                                                    })
                                                }
                                            >
                                                This removes cached predictions and attention maps for{' '}
                                                {run.dataset_name} ({formatBytes(run.size_bytes)}).
                                            </AlertDialog>
                                        </DialogTrigger>
                                    </Flex>
                                </Flex>
                            </View>
                        );
                    })}
                </Flex>
            )}
        </Flex>
    );
};
