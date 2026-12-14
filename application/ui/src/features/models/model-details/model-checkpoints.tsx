// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useState } from 'react';

import { Button, Flex, Heading, Text, View } from '@geti-ui/ui';
import { toast } from 'sonner';

import { $api } from '../../../api/client';
import { getApiErrorMessage } from '../../../api/errors';
import type { SchemaModel, SchemaModelCheckpointInfo } from '../../../api/openapi-spec';
import { InlineAlert } from '../../robots/setup-wizard/shared/inline-alert';
import { Box } from '../shared/box';

const formatFileSize = (sizeBytes: number): string => {
    const megabytes = sizeBytes / 1024 ** 2;
    return megabytes >= 1024 ? `${(megabytes / 1024).toFixed(1)} GB` : `${megabytes.toFixed(1)} MB`;
};

interface ModelCheckpointsProps {
    model: SchemaModel;
    checkpoints: SchemaModelCheckpointInfo[];
}

export const ModelCheckpoints = ({ model, checkpoints }: ModelCheckpointsProps) => {
    const [activeFile, setActiveFile] = useState<string | null>(null);
    const [errorMessage, setErrorMessage] = useState<string | null>(null);

    const promoteMutation = $api.useMutation('post', '/api/models/{model_id}/checkpoints/{filename}/promote', {
        meta: {
            invalidates: [
                ['get', '/api/projects/{project_id}/models', { params: { path: { project_id: model.project_id } } }],
            ],
        },
        onSuccess: (created) => {
            setErrorMessage(null);
            toast.success(`Created model "${created.name}"`);
        },
        onError: (error) => {
            setErrorMessage(getApiErrorMessage(error) ?? 'Could not create model from checkpoint.');
        },
        onSettled: () => setActiveFile(null),
    });

    const deleteMutation = $api.useMutation('delete', '/api/models/{model_id}/checkpoints/{filename}', {
        meta: {
            invalidates: [['get', '/api/models/{model_id}', { params: { path: { model_id: model.id! } } }]],
        },
        onSuccess: () => {
            setErrorMessage(null);
        },
        onError: (error) => {
            setErrorMessage(getApiErrorMessage(error) ?? 'Could not delete checkpoint.');
        },
        onSettled: () => setActiveFile(null),
    });

    if (checkpoints.length === 0) {
        return null;
    }

    const isBusy = promoteMutation.isPending || deleteMutation.isPending;

    return (
        <Box
            title='Saved checkpoints'
            content={
                <View>
                    <Heading level={4} marginTop={0} marginBottom='size-100'>
                        Intermediate checkpoints
                    </Heading>
                    <Text UNSAFE_style={{ display: 'block', marginBottom: 12 }}>
                        Create a standalone model from any checkpoint to export or run it on your robot without changing
                        this model.
                    </Text>
                    {errorMessage !== null && (
                        <View marginBottom='size-150'>
                            <InlineAlert variant='error'>{errorMessage}</InlineAlert>
                        </View>
                    )}
                    <Flex direction='column' gap='size-100'>
                        {checkpoints.map((checkpoint) => {
                            const isRowBusy = isBusy && activeFile === checkpoint.filename;
                            return (
                                <Flex
                                    key={checkpoint.filename}
                                    direction='row'
                                    alignItems='center'
                                    justifyContent='space-between'
                                    gap='size-150'
                                    UNSAFE_style={{
                                        padding: '8px 12px',
                                        borderRadius: 4,
                                        backgroundColor: 'var(--spectrum-global-color-gray-100)',
                                    }}
                                >
                                    <Flex direction='column' gap='size-25'>
                                        <Text UNSAFE_style={{ fontWeight: 600 }}>{checkpoint.label}</Text>
                                        <Text
                                            UNSAFE_style={{
                                                fontSize: 'var(--spectrum-global-dimension-font-size-75)',
                                            }}
                                        >
                                            {formatFileSize(checkpoint.size_bytes)}
                                        </Text>
                                    </Flex>
                                    <Flex direction='row' gap='size-100'>
                                        <Button
                                            variant='secondary'
                                            isDisabled={isBusy}
                                            isPending={isRowBusy && promoteMutation.isPending}
                                            onPress={() => {
                                                setActiveFile(checkpoint.filename);
                                                promoteMutation.mutate({
                                                    params: {
                                                        path: {
                                                            model_id: model.id!,
                                                            filename: checkpoint.filename,
                                                        },
                                                    },
                                                });
                                            }}
                                        >
                                            Create model
                                        </Button>
                                        <Button
                                            variant='negative'
                                            style='outline'
                                            isDisabled={isBusy}
                                            isPending={isRowBusy && deleteMutation.isPending}
                                            onPress={() => {
                                                setActiveFile(checkpoint.filename);
                                                deleteMutation.mutate({
                                                    params: {
                                                        path: {
                                                            model_id: model.id!,
                                                            filename: checkpoint.filename,
                                                        },
                                                    },
                                                });
                                            }}
                                        >
                                            Delete
                                        </Button>
                                    </Flex>
                                </Flex>
                            );
                        })}
                    </Flex>
                </View>
            }
        />
    );
};
