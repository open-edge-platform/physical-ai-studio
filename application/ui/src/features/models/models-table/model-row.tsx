import { useState } from 'react';

import {
    ActionButton,
    Button,
    DialogContainer,
    DialogTrigger,
    Flex,
    Item,
    Key,
    Menu,
    MenuTrigger,
    Text,
    View,
} from '@geti-ui/ui';
import { MoreMenu } from '@geti-ui/ui/icons';

import { SchemaModel, SchemaTrainJob } from '../../../api/openapi-spec';
import { Table } from '../../../components/table/table';
import { useDatasetQuery, useEnvironmentQuery } from '../api/queries';
import { StartDatasetEvaluationDialog } from '../dataset-evaluation/start-dataset-evaluation-dialog';
import { durationBetween } from '../shared/duration';
import { PeftBadge } from '../shared/peft-badge';
import { SnapflowBadge } from '../shared/snapflow-badge';
import { getTrainerLabel } from '../shared/trainer';
import { ModelDownloadDialog } from './model-download-dialog';
import { ModelRowContent } from './model-row-content';
import { RenameModelDialog } from './rename-model-dialog';
import { StartInferenceDialog } from './start-inference-dialog';

import classes from './model-table.module.css';

export const ModelRow = ({
    model,
    trainingJob,
    onDelete,
    onRetrain,
    onViewLogs,
}: {
    model: SchemaModel;
    trainingJob?: SchemaTrainJob;
    onDelete: () => void;
    onRetrain: () => void;
    onViewLogs?: () => void;
}) => {
    const [isDownloadDialogOpen, setDownloadDialogOpen] = useState(false);
    const [isRenameDialogOpen, setRenameDialogOpen] = useState(false);
    const [isInspectDialogOpen, setInspectDialogOpen] = useState(false);
    const { data: dataset } = useDatasetQuery(model.dataset_id);
    const { data: environment } = useEnvironmentQuery(model.project_id, dataset?.environment_id);

    const trainer = getTrainerLabel(trainingJob?.payload);

    const onAction = (key: Key) => {
        const action = key.toString();
        if (action === 'inspect') {
            setInspectDialogOpen(true);
        }
        if (action === 'delete') {
            onDelete();
        }
        if (action === 'retrain') {
            onRetrain();
        }
        if (action === 'logs') {
            onViewLogs?.();
        }
        if (action === 'download') {
            setDownloadDialogOpen(true);
        }
        if (action === 'rename') {
            setRenameDialogOpen(true);
        }
    };

    const duration =
        trainingJob?.start_time && trainingJob?.end_time
            ? durationBetween(trainingJob.start_time, trainingJob.end_time)
            : null;

    // Disable logs if we don't know the training job
    const disabledKeys = !model.train_job_id ? ['logs'] : [];

    const version = model.version ?? 1;

    return (
        <Table.ExpandableRow id={model.id} label={model.name} detail={<ModelRowContent model={model} />}>
            <Flex alignItems='center' gap='size-100'>
                <Text>{model.name}</Text>
                {version > 1 && <Text UNSAFE_className={classes.versionBadge}>v{version}</Text>}
                <PeftBadge isEnabled={model.lora_enabled} isDora={model.lora_use_dora} />
                <SnapflowBadge isEnabled={model.snapflow_enabled} />
            </Flex>
            <Text>{model.policy.toUpperCase()}</Text>
            <Text data-testid='dataset-cell'>{dataset?.name ?? '-'}</Text>
            <Text data-testid='environment-cell'>{environment?.name ?? '-'}</Text>
            <Text data-testid='trainer-cell'>{trainer || '-'}</Text>
            <Text>{new Date(model.created_at!).toLocaleString()}</Text>
            <Text UNSAFE_className={duration ? undefined : classes.rowInfo}>{duration ?? '—'}</Text>
            <div onClick={(e) => e.stopPropagation()}>
                <DialogTrigger>
                    <Button variant='secondary'>Run model</Button>
                    {(close) => <StartInferenceDialog close={close} model={model} />}
                </DialogTrigger>
            </div>
            <View>
                <MenuTrigger direction='left'>
                    <ActionButton isQuiet aria-label='options'>
                        <MoreMenu />
                    </ActionButton>
                    <Menu onAction={onAction} disabledKeys={disabledKeys}>
                        <Item key='inspect'>Dataset inspection</Item>
                        <Item key='logs'>Logs</Item>
                        <Item key='download'>Download</Item>
                        <Item key='retrain'>Retrain</Item>
                        <Item key='rename'>Rename</Item>
                        <Item key='delete'>Delete</Item>
                    </Menu>
                </MenuTrigger>
                <ModelDownloadDialog
                    modelId={model.id!}
                    isOpen={isDownloadDialogOpen}
                    onClose={() => setDownloadDialogOpen(false)}
                />
                <DialogContainer onDismiss={() => setInspectDialogOpen(false)}>
                    {isInspectDialogOpen && (
                        <StartDatasetEvaluationDialog model={model} close={() => setInspectDialogOpen(false)} />
                    )}
                </DialogContainer>
                <DialogContainer onDismiss={() => setRenameDialogOpen(false)}>
                    {isRenameDialogOpen && <RenameModelDialog model={model} close={() => setRenameDialogOpen(false)} />}
                </DialogContainer>
            </View>
        </Table.ExpandableRow>
    );
};
