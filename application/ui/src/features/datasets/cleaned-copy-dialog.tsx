import { Button, ButtonGroup, Content, Dialog, Divider, Heading, Text } from '@geti-ui/ui';

import { $api } from '../../api/client';
import { getApiErrorMessage } from '../../api/errors';
import { SchemaDatasetOutput } from '../../api/openapi-spec';

export const CleanedCopyDialog = ({
    dataset,
    onDone,
}: {
    dataset: SchemaDatasetOutput;
    onDone: (dataset?: SchemaDatasetOutput) => void;
}) => {
    const copy = $api.useMutation('post', '/api/dataset/{dataset_id}/cleaned-copy', {
        meta: {
            awaits: [['get', '/api/projects/{project_id}', { params: { path: { project_id: dataset.project_id } } }]],
        },
    });

    return (
        <Dialog>
            <Heading>Create cleaned copy</Heading>
            <Divider />
            <Content>
                <Text>
                    Create a separate dataset for training or export using your approved trims. Episodes without a trim
                    are copied in full. The original recordings stay unchanged.
                </Text>
                {copy.isError && (
                    <p role='alert'>{getApiErrorMessage(copy.error) ?? 'Could not create the cleaned copy.'}</p>
                )}
            </Content>
            <ButtonGroup>
                <Button variant='secondary' isDisabled={copy.isPending} onPress={() => onDone()}>
                    Cancel
                </Button>
                <Button
                    variant='accent'
                    isPending={copy.isPending}
                    onPress={() =>
                        copy.mutate({ params: { path: { dataset_id: dataset.id! } } }, { onSuccess: onDone })
                    }
                >
                    Create copy
                </Button>
            </ButtonGroup>
        </Dialog>
    );
};
