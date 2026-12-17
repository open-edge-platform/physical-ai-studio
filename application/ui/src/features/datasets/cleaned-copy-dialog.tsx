import { useState } from 'react';

import { Button, ButtonGroup, Checkbox, Content, Dialog, Divider, Flex, Heading, Text } from '@geti-ui/ui';
import { useQueryClient } from '@tanstack/react-query';

import { $api } from '../../api/client';
import { getApiErrorMessage } from '../../api/errors';
import { SchemaDatasetOutput } from '../../api/openapi-spec';
import { getEpisodesQueryKey } from './episodes/episodes-query-key';
import { getReviewQueryKey } from './episodes/use-episode-review';

export const CleanedCopyDialog = ({
    dataset,
    onDone,
}: {
    dataset: SchemaDatasetOutput;
    onDone: (dataset?: SchemaDatasetOutput) => void;
}) => {
    const [replace, setReplace] = useState(false);
    const queryClient = useQueryClient();
    const copy = $api.useMutation('post', '/api/dataset/{dataset_id}/cleaned-copy', {
        meta: {
            awaits: [['get', '/api/projects/{project_id}', { params: { path: { project_id: dataset.project_id } } }]],
        },
    });

    const submit = () => {
        const datasetId = dataset.id!;
        copy.mutate(
            { params: { path: { dataset_id: datasetId }, query: { replace } } },
            {
                onSuccess: async (result) => {
                    if (replace) {
                        await Promise.all([
                            queryClient.invalidateQueries({ queryKey: getEpisodesQueryKey(datasetId) }),
                            queryClient.invalidateQueries({ queryKey: getReviewQueryKey(datasetId) }),
                            queryClient.invalidateQueries({
                                predicate: (query) =>
                                    query.queryKey[0] === 'get' &&
                                    query.queryKey[1] === '/api/dataset/{dataset_id}/episodes/{episode_index}' &&
                                    (query.queryKey[2] as { params?: { path?: { dataset_id?: string } } } | undefined)
                                        ?.params?.path?.dataset_id === datasetId,
                            }),
                        ]);
                        onDone();
                        return;
                    }
                    onDone(result);
                },
            }
        );
    };

    return (
        <Dialog>
            <Heading>{replace ? 'Replace dataset with trims' : 'Create cleaned copy'}</Heading>
            <Divider />
            <Content>
                <Flex direction='column' gap='size-150'>
                    <Text>
                        {replace
                            ? 'Overwrite this dataset with your approved trims and clear saved trim decisions. ' +
                              'Trimmed-off frames cannot be recovered. Unavailable while a training job is active ' +
                              'for this dataset.'
                            : 'Create a separate dataset for training or export using your approved trims. ' +
                              'Episodes without a trim are copied in full. The original recordings stay unchanged.'}
                    </Text>
                    <Checkbox isSelected={replace} isDisabled={copy.isPending} onChange={setReplace}>
                        Replace original dataset in place
                    </Checkbox>
                    {copy.isError && (
                        <p role='alert'>
                            {getApiErrorMessage(copy.error) ??
                                (replace ? 'Could not replace the dataset.' : 'Could not create the cleaned copy.')}
                        </p>
                    )}
                </Flex>
            </Content>
            <ButtonGroup>
                <Button variant='secondary' isDisabled={copy.isPending} onPress={() => onDone()}>
                    Cancel
                </Button>
                <Button variant={replace ? 'negative' : 'accent'} isPending={copy.isPending} onPress={submit}>
                    {replace ? 'Replace dataset' : 'Create copy'}
                </Button>
            </ButtonGroup>
        </Dialog>
    );
};
