// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useState } from 'react';

import {
    Button,
    ButtonGroup,
    Content,
    Dialog,
    DialogTrigger,
    Divider,
    Flex,
    Heading,
    NumberField,
    Text,
} from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { getApiErrorMessage } from '../../../api/errors';
import type { SchemaModelCheckpointDetail } from '../../../api/openapi-spec';
import { JOBS_QUERY_KEY, useJobCache } from '../../jobs/use-job-cache';
import { MetricsContent } from '../metrics/metrics';
import { DEFAULT_SNAPFLOW_DISTILL_EPOCHS } from '../shared/snapflow';

interface CheckpointProps {
    modelId: string;
    checkpoint: SchemaModelCheckpointDetail;
}

const DistillDialog = ({ modelId, checkpoint, close }: CheckpointProps & { close: () => void }) => {
    const [epochs, setEpochs] = useState(DEFAULT_SNAPFLOW_DISTILL_EPOCHS);
    const { addJob } = useJobCache();
    const distill = $api.useMutation('post', '/api/models/{model_id}/checkpoints/{checkpoint_id}/distill', {
        meta: { invalidates: [[...JOBS_QUERY_KEY]] },
        onSuccess: (job) => {
            addJob(job);
            close();
        },
    });

    return (
        <Dialog>
            <Heading>Distill with SnapFlow</Heading>
            <Divider />
            <Content>
                <Flex direction='column' gap='size-200'>
                    <Text>
                        Start a local training job from {checkpoint.label} using the original dataset snapshot. The new
                        checkpoint has its own metrics and exports. Your default checkpoint stays the same.
                    </Text>
                    <NumberField
                        label='Distillation epochs'
                        minValue={1}
                        maxValue={10000}
                        step={1}
                        value={epochs}
                        onChange={setEpochs}
                    />
                    {distill.error && (
                        <div role='alert'>{getApiErrorMessage(distill.error) ?? 'Could not start distillation.'}</div>
                    )}
                </Flex>
            </Content>
            <ButtonGroup>
                <Button variant='secondary' isDisabled={distill.isPending} onPress={close}>
                    Cancel
                </Button>
                <Button
                    variant='accent'
                    isDisabled={!Number.isInteger(epochs) || epochs < 1 || epochs > 10000}
                    isPending={distill.isPending}
                    onPress={() =>
                        distill.mutate({
                            params: { path: { model_id: modelId, checkpoint_id: checkpoint.id } },
                            body: { epochs },
                        })
                    }
                >
                    Start distillation
                </Button>
            </ButtonGroup>
        </Dialog>
    );
};

export const CheckpointDistillation = ({
    modelId,
    checkpoint,
    isDisabled,
}: CheckpointProps & { isDisabled: boolean }) => {
    if (checkpoint.distillation_job_id) {
        return (
            <DialogTrigger>
                <Button variant='secondary'>View distillation metrics</Button>
                {(close) => (
                    <Dialog size='L'>
                        <Heading>{checkpoint.label}</Heading>
                        <Divider />
                        <Content>
                            <MetricsContent modelId={modelId} checkpointId={checkpoint.id} />
                        </Content>
                        <ButtonGroup>
                            <Button variant='secondary' onPress={close}>
                                Close
                            </Button>
                        </ButtonGroup>
                    </Dialog>
                )}
            </DialogTrigger>
        );
    }
    if (!checkpoint.can_distill) return null;
    return (
        <DialogTrigger>
            <Button variant='secondary' isDisabled={isDisabled}>
                Distill with SnapFlow
            </Button>
            {(close) => <DistillDialog modelId={modelId} checkpoint={checkpoint} close={close} />}
        </DialogTrigger>
    );
};
