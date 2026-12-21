import { useState, type FormEvent } from 'react';

import { Button, ButtonGroup, Content, Dialog, Divider, Flex, Heading, TextField } from '@geti-ui/ui';

import { $api } from '../../api/client';
import { SchemaDatasetOutput } from '../../api/openapi-spec';

export const ChangeDatasetDialog = ({
    dataset,
    onDone,
}: {
    dataset: SchemaDatasetOutput;
    onDone: (dataset: SchemaDatasetOutput | undefined) => void;
}) => {
    const [name, setName] = useState(dataset.name);
    const [defaultTask, setDefaultTask] = useState(dataset.default_task);
    const updateMutation = $api.useMutation('put', '/api/dataset/{dataset_id}', {
        meta: {
            invalidates: [
                ['get', '/api/dataset/{dataset_id}', { params: { path: { dataset_id: dataset.id! } } }],
                ['get', '/api/projects/{project_id}', { params: { path: { project_id: dataset.project_id } } }],
                ['get', '/api/projects'],
            ],
        },
    });

    const trimmedName = name.trim();
    const trimmedTask = defaultTask.trim();
    const hasTaskChanged = trimmedTask !== dataset.default_task.trim();
    const isSaveDisabled = trimmedName === '' || (trimmedName === dataset.name.trim() && !hasTaskChanged);

    const onSubmit = async (e: FormEvent<HTMLFormElement>) => {
        e.preventDefault();

        if (isSaveDisabled || dataset.id === undefined || updateMutation.isPending) {
            return;
        }

        const updated = await updateMutation.mutateAsync({
            params: {
                path: {
                    dataset_id: dataset.id,
                },
            },
            body: {
                name: trimmedName,
                ...(hasTaskChanged ? { default_task: trimmedTask } : {}),
            },
        });

        onDone(updated);
    };

    return (
        <form onSubmit={onSubmit}>
            <Dialog width='size-6000'>
                <Heading>Edit dataset</Heading>
                <Divider />
                <Content>
                    <Flex direction='column' gap='size-200'>
                        <TextField
                            // eslint-disable-next-line jsx-a11y/no-autofocus
                            autoFocus
                            isRequired
                            width='100%'
                            label='Dataset name'
                            value={name}
                            onChange={setName}
                        />
                        <TextField
                            width='100%'
                            label='Default task'
                            description='Prefills the task for new recordings. Existing episodes are unchanged.'
                            value={defaultTask}
                            onChange={setDefaultTask}
                        />
                    </Flex>
                </Content>
                <ButtonGroup>
                    <Button variant='secondary' onPress={() => onDone(undefined)}>
                        Cancel
                    </Button>
                    <Button
                        variant='accent'
                        type='submit'
                        isDisabled={isSaveDisabled}
                        isPending={updateMutation.isPending}
                    >
                        Save
                    </Button>
                </ButtonGroup>
            </Dialog>
        </form>
    );
};
