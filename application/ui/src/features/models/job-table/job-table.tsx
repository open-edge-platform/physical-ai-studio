import { useState } from 'react';

import {
    ActionButton,
    AlertDialog,
    Button,
    Checkbox,
    DialogTrigger,
    Flex,
    Item,
    Key,
    Menu,
    MenuTrigger,
    ProgressBar,
    Text,
    Tooltip,
    TooltipTrigger,
    View,
} from '@geti-ui/ui';
import { InfoOutline, MoreMenu } from '@geti-ui/ui/icons';
import { useQueryClient } from '@tanstack/react-query';

import { $api } from '../../../api/client';
import { SchemaRemoteTrainer } from '../../../api/openapi-spec';
import { ReactComponent as AwsIcon } from '../../../assets/icons/aws-icon.svg';
import { ReactComponent as ModalIcon } from '../../../assets/icons/modal-icon.svg';
import { ElapsedDuration } from '../../../components/elapsed-duration.component';
import { showIssueError } from '../../../components/notification/issue-toasts';
import { notify } from '../../../components/notification/notification.component';
import { Table } from '../../../components/table/table';
import { useDatasetEnvironmentQuery } from '../../datasets/recording-environments/use-dataset-environment';
import { useRemoteTrainerHealth } from '../../training-targets/use-remote-trainer-health';
import { useDatasetQuery } from '../api/queries';
import { durationBetween } from '../shared/duration';
import { PeftBadge } from '../shared/peft-badge';
import { SnapflowBadge } from '../shared/snapflow-badge';
import { SingleBadge, SplitBadge } from '../shared/split-badge';
import { getTrainerLabel } from '../shared/trainer';
import { WandbRunLink } from '../shared/wandb-run-link';
import { SchemaTrainJob } from '../train-model-dialog/train-model-dialog';
import { JobRowContent } from './job-row-content';

import classes from './job-table.module.css';

const getTrainerProvider = (payload: SchemaTrainJob['payload'], remoteTrainer?: SchemaRemoteTrainer) => {
    if (payload.training_target !== 'remote') return undefined;
    if (payload.remote_trainer_url?.startsWith('aws-batch://')) return 'aws_batch';
    if (payload.remote_trainer_url?.startsWith('modal://')) return 'modal';
    return remoteTrainer?.connection_mode;
};

const TrainerCell = ({ job }: { job: SchemaTrainJob }) => {
    const { payload } = job;
    const batch = job.extra_info?.aws_batch;
    const image =
        typeof batch === 'object' && batch !== null && 'image' in batch && typeof batch.image === 'string'
            ? batch.image
            : undefined;
    const remoteId = payload.training_target === 'remote' ? payload.remote_trainer_id : null;
    const { health } = useRemoteTrainerHealth(remoteId);
    const { data: remoteTrainers = [] } = $api.useQuery(
        'get',
        '/api/remote-trainers',
        {},
        { enabled: remoteId !== null }
    );
    const remoteTrainer = remoteTrainers.find((trainer) => trainer.id === remoteId);
    const trainer =
        payload.training_target === 'remote'
            ? (payload.remote_trainer_name ?? remoteTrainer?.name ?? payload.remote_trainer_url ?? 'Remote')
            : getTrainerLabel(payload);
    const provider = getTrainerProvider(payload, remoteTrainer);
    const ProviderIcon = provider === 'aws_batch' ? AwsIcon : provider === 'modal' ? ModalIcon : undefined;
    const devices = health?.devices ?? [];
    const selected = payload.device;
    const options = payload.training_target === 'remote' ? payload.backend_options : undefined;
    const modalGpu = options?.type === 'modal' ? options.gpu : undefined;
    const gpu = devices.find(
        (device) => device.index === (selected?.index ?? 0) && (!selected || device.type === selected.type)
    );
    const device = selected ?? (devices.length > 1 ? gpu : undefined);
    const showDevice = remoteId && device && (devices.length > 1 || !gpu);

    return (
        <Flex direction='column' data-testid='trainer-cell'>
            <Flex alignItems='center' gap='size-75'>
                {ProviderIcon && (
                    <ProviderIcon
                        width={24}
                        height={16}
                        role='img'
                        aria-label={provider === 'aws_batch' ? 'AWS' : 'Modal'}
                    />
                )}
                <Text>{trainer || '-'}</Text>
            </Flex>
            {modalGpu ? (
                <Text>GPU · {modalGpu}</Text>
            ) : (
                showDevice && (
                    <Text>{`${device.type.toUpperCase()} ${device.index}${gpu ? ` · ${gpu.name}` : ''}`}</Text>
                )
            )}
            {image && <Text UNSAFE_className={classes.rowInfo}>Trainer image: {image}</Text>}
            <WandbRunLink url={job.extra_info?.wandb_run_url} />
        </Flex>
    );
};

const TrainJobStatus = ({ job }: { job: SchemaTrainJob }) => {
    const issue = job.issues[0];
    const disconnected =
        job.payload.training_target === 'remote' && job.message === 'Trainer unreachable; waiting to reconnect';
    const stoppingWithWeights = Boolean(job.payload.keep_checkpoints_requested);
    // AWS Batch wraps trainer messages as "AWS Batch RUNNING: <phase> · <elapsed> · ..."; keep only the phase.
    const progressPhase = (job.message ?? '').replace(/^AWS Batch [A-Z]+: /, '').split(' · ')[0];
    const stoppingDetail = /^(?:exporting|downloading|archiving)\b/i.test(progressPhase)
        ? progressPhase
        : 'Saving weights';
    const isBatch =
        job.payload.training_target === 'remote' && job.payload.remote_trainer_url?.startsWith('aws-batch://');
    const batchLabels: Record<string, string> = {
        SUBMITTED: 'Submitted',
        PENDING: 'Pending',
        RUNNABLE: 'Waiting for compute',
        STARTING: 'Starting',
        RUNNING: 'Training',
        SUCCEEDED: 'Finishing',
        FAILED: 'Failed',
    };
    const batchState = job.message?.match(/^AWS Batch ([A-Z]+):/)?.[1];
    if (job.status === 'running') {
        return (
            <Flex direction={'column'} gap={'size-50'}>
                <Flex gap={'size-100'} alignItems={'center'} wrap>
                    <Text UNSAFE_style={{ fontWeight: 500 }}>{job.payload.model_name}</Text>
                    {issue ? (
                        <SingleBadge color='var(--spectrum-global-color-orange-600)' text={issue.title} />
                    ) : disconnected ? (
                        <SingleBadge color='var(--spectrum-global-color-orange-600)' text='Connection lost' />
                    ) : stoppingWithWeights ? (
                        <SplitBadge first='Stopping' second={stoppingDetail} />
                    ) : isBatch && batchState ? (
                        <span title={job.message}>
                            <SplitBadge first='AWS Batch' second={batchLabels[batchState] ?? 'Running'} />
                        </span>
                    ) : (
                        <SplitBadge first={job.status} second={job.message} />
                    )}
                    <PeftBadge isEnabled={job.payload.lora_enabled} isDora={job.payload.lora_use_dora} />
                    <SnapflowBadge isEnabled={job.payload.snapflow_enabled} />
                </Flex>
                {job.start_time ? (
                    <Text UNSAFE_className={classes.rowInfo}>
                        Started: {new Date(job.start_time).toLocaleString()}
                        {!disconnected && (
                            <>
                                {' | Elapsed: '}
                                <ElapsedDuration date={job.start_time} />
                            </>
                        )}
                    </Text>
                ) : (
                    <></>
                )}
            </Flex>
        );
    } else {
        const color = job.status === 'failed' ? 'var(--spectrum-negative-visual-color)' : 'var(--energy-blue)';
        return (
            <Flex direction={'column'} gap={'size-50'}>
                <Flex gap={'size-100'} alignItems={'center'} wrap>
                    <Text UNSAFE_style={{ fontWeight: 500 }}>{job.payload.model_name}</Text>
                    <SingleBadge color={color} text={job.status} />
                    <PeftBadge isEnabled={job.payload.lora_enabled} isDora={job.payload.lora_use_dora} />
                    <SnapflowBadge isEnabled={job.payload.snapflow_enabled} />
                </Flex>
                {job.start_time && job.end_time && (
                    <Text UNSAFE_className={classes.rowInfo}>
                        Elapsed: {durationBetween(job.start_time, job.end_time)}
                    </Text>
                )}
            </Flex>
        );
    }
};

const JobMenu = ({ trainJob, onViewLogs }: { trainJob: SchemaTrainJob; onViewLogs: () => void }) => {
    const queryClient = useQueryClient();
    const deleteJobMutation = $api.useMutation('delete', '/api/jobs/{job_id}', {
        meta: {
            invalidates: [['get', '/api/jobs']],
        },
        onSuccess: () => {
            // Remove the job from the cache immediately instead of waiting on the
            // fire-and-forget invalidation refetch, so the row disappears right away.
            queryClient.setQueryData<SchemaTrainJob[]>(['get', '/api/jobs'], (old = []) =>
                old.filter((job) => job.id !== trainJob.id)
            );
        },
        onError: () => {
            notify('error', `Failed to delete ${trainJob.payload.model_name}`);
        },
    });
    const onAction = (key: Key) => {
        const action = key.toString();
        if (action === 'logs') {
            onViewLogs();
        }
        if (action === 'issues') {
            trainJob.issues.forEach(showIssueError);
        }
        if (action === 'delete') {
            deleteJobMutation.mutate({
                params: { path: { job_id: trainJob.id! } },
            });
        }
    };

    const isDeletable = trainJob.status === 'failed' || trainJob.status === 'canceled';
    const disabledKeys = isDeletable ? [] : ['delete'];

    return (
        <MenuTrigger>
            <ActionButton isQuiet aria-label='Job options' isDisabled={deleteJobMutation.isPending}>
                <MoreMenu />
            </ActionButton>
            <Menu onAction={onAction} disabledKeys={disabledKeys}>
                <Item key='logs'>Logs</Item>
                {trainJob.issues.length > 0 ? <Item key='issues'>Issue details</Item> : null}
                <Item key='delete'>Delete</Item>
            </Menu>
        </MenuTrigger>
    );
};

export const TrainingRow = ({
    trainJob,
    onInterrupt,
    onViewLogs,
}: {
    trainJob: SchemaTrainJob;
    onInterrupt: (keepCheckpoints: boolean) => void;
    onViewLogs: () => void;
}) => {
    const [keepWeights, setKeepWeights] = useState(true);
    const isStoppingWithWeights = trainJob.status === 'running' && Boolean(trainJob.payload.keep_checkpoints_requested);
    const loss = trainJob.extra_info && (trainJob.extra_info['train/loss_step'] as number | undefined);

    const { data: dataset } = useDatasetQuery(trainJob.payload.dataset_id);
    const { data: environment } = useDatasetEnvironmentQuery(trainJob.payload.project_id, trainJob.payload.dataset_id);

    if (trainJob.status === 'failed') {
        return (
            <Table.Row id={trainJob.id}>
                <div />
                <TrainJobStatus job={trainJob} />
                <Text>{loss ? loss.toFixed(2) : '...'}</Text>
                <Text>{trainJob.payload.policy.toUpperCase()}</Text>
                <Text data-testid='dataset-cell'>{dataset?.name ?? '-'}</Text>
                <Text data-testid='environment-cell'>{environment?.name ?? '-'}</Text>
                <TrainerCell job={trainJob} />
                <div />
                <View>
                    <JobMenu trainJob={trainJob} onViewLogs={onViewLogs} />
                </View>
            </Table.Row>
        );
    }

    return (
        <Table.ExpandableRow
            id={trainJob.id}
            label={trainJob.payload.model_name}
            detail={<JobRowContent job={trainJob} />}
            after={
                trainJob.status === 'running' && (
                    <ProgressBar
                        aria-label={`Training progress for ${trainJob.payload.model_name}`}
                        size='S'
                        UNSAFE_className={classes.progressBar}
                        width={'100%'}
                        value={trainJob.progress}
                    />
                )
            }
        >
            <TrainJobStatus job={trainJob} />
            <Text>{loss ? loss.toFixed(2) : '...'}</Text>
            <Text>{trainJob.payload.policy.toUpperCase()}</Text>
            <Text data-testid='dataset-cell'>{dataset?.name ?? '-'}</Text>
            <Text data-testid='environment-cell'>{environment?.name ?? '-'}</Text>
            <TrainerCell job={trainJob} />
            <div onClick={(e) => e.stopPropagation()}>
                {(trainJob.status === 'running' || trainJob.status === 'pending') && (
                    <DialogTrigger onOpenChange={(isOpen) => isOpen && setKeepWeights(true)}>
                        <Button variant='secondary'>{isStoppingWithWeights ? 'Force stop' : 'Stop'}</Button>
                        <AlertDialog
                            onPrimaryAction={() =>
                                onInterrupt(!isStoppingWithWeights && trainJob.status === 'running' && keepWeights)
                            }
                            title={isStoppingWithWeights ? 'Force stop training?' : 'Stop training?'}
                            variant='destructive'
                            primaryActionLabel={isStoppingWithWeights ? 'Discard weights' : 'Stop'}
                            cancelLabel='Cancel'
                        >
                            {isStoppingWithWeights ? (
                                <Flex direction='column' gap='size-100'>
                                    <Text>
                                        Stopping {trainJob.payload.model_name} and saving model weights is already in
                                        progress. Stop now to discard the model weights instead?
                                    </Text>
                                    {trainJob.payload.training_target === 'remote' && (
                                        <Text>Unreachable remote work may continue until Studio can reconnect.</Text>
                                    )}
                                </Flex>
                            ) : (
                                <>
                                    Stop training for {trainJob.payload.model_name}?
                                    <br />
                                    <br />
                                    {trainJob.status === 'running' ? (
                                        <Flex direction='column' gap='size-100'>
                                            <Flex alignItems='center' gap='size-50'>
                                                <Checkbox isSelected={keepWeights} onChange={setKeepWeights}>
                                                    Keep model weights
                                                </Checkbox>
                                                <TooltipTrigger delay={300}>
                                                    <ActionButton isQuiet aria-label='About keeping model weights'>
                                                        <InfoOutline />
                                                    </ActionButton>
                                                    <Tooltip>
                                                        Keep the model and its training metrics, or uncheck to discard
                                                        the results.
                                                    </Tooltip>
                                                </TooltipTrigger>
                                            </Flex>
                                            {trainJob.payload.training_target === 'remote' && (
                                                <Text>
                                                    Unreachable remote work may continue until Studio can reconnect.
                                                </Text>
                                            )}
                                        </Flex>
                                    ) : trainJob.payload.training_target === 'remote' &&
                                      trainJob.payload.remote_job_id ? (
                                        'Studio will request cancellation; unreachable remote work may continue.'
                                    ) : (
                                        'This job will not start.'
                                    )}
                                </>
                            )}
                        </AlertDialog>
                    </DialogTrigger>
                )}
            </div>
            <View>
                <JobMenu trainJob={trainJob} onViewLogs={onViewLogs} />
            </View>
        </Table.ExpandableRow>
    );
};
