import { ReactNode, useEffect, useRef, useState } from 'react';

import { Button, ButtonGroup, Content, Dialog, DialogContainer, Heading, Item, Picker, Text } from '@geti-ui/ui';
import { useQueryClient } from '@tanstack/react-query';

import { $api } from '../../../api/client';
import { SchemaRecordingEnvironment } from '../../../api/openapi-spec';
import { paths } from '../../../paths';

interface RecordingEnvironmentGateProps {
    project_id: string;
    dataset_id: string;
    onCancel: () => void;
    children: (environment: SchemaRecordingEnvironment) => ReactNode;
}

const useAssociateRecordingEnvironment = (dataset_id: string) => {
    const queryClient = useQueryClient();
    const queryKey = $api.queryOptions('get', '/api/dataset/{dataset_id}/recording-environments', {
        params: { path: { dataset_id } },
    }).queryKey;

    return $api.useMutation('post', '/api/dataset/{dataset_id}/recording-environments', {
        onError: () => queryClient.invalidateQueries({ queryKey }),
        onSuccess: (environment) => {
            // Make the association available before mounting the runtime session.
            queryClient.setQueryData<SchemaRecordingEnvironment[]>(queryKey, (previous = []) => [
                ...previous.filter(({ id }) => id !== environment.id),
                environment,
            ]);
        },
    });
};

interface SelectRecordingEnvironmentProps {
    project_id: string;
    dataset_id: string;
    onCancel: () => void;
    environments: { id: string; name: string }[];
    hasProjectEnvironments: boolean;
}

const SelectRecordingEnvironment = ({
    project_id,
    dataset_id,
    environments,
    hasProjectEnvironments,
    onCancel,
}: SelectRecordingEnvironmentProps) => {
    const soleEnvironmentId = environments.length === 1 ? environments[0].id : undefined;
    const [environmentId, setEnvironmentId] = useState(soleEnvironmentId);
    const association = useAssociateRecordingEnvironment(dataset_id);
    const { mutate: mutateAssociateEnvironment } = association;
    const hasAutoAssociated = useRef(false);

    useEffect(() => {
        if (soleEnvironmentId === undefined || hasAutoAssociated.current) {
            return;
        }

        hasAutoAssociated.current = true;
        mutateAssociateEnvironment({ params: { path: { dataset_id } }, body: { environment_id: soleEnvironmentId } });
    }, [mutateAssociateEnvironment, dataset_id, soleEnvironmentId]);

    // With a single environment there is nothing to choose; only prompt if associating it failed.
    if (soleEnvironmentId !== undefined && !association.isError) {
        return null;
    }

    return (
        <DialogContainer onDismiss={onCancel}>
            <Dialog size='S'>
                <Heading>
                    {environments.length === 0
                        ? 'No recording environment available'
                        : 'Select a recording environment'}
                </Heading>
                <Content>
                    {environments.length === 0 ? (
                        <Text>
                            {hasProjectEnvironments
                                ? 'Add a camera to an environment before recording episodes for this dataset.'
                                : 'Create an environment before recording episodes for this dataset.'}
                        </Text>
                    ) : (
                        <Picker
                            label='Environment'
                            items={environments}
                            selectedKey={environmentId ?? null}
                            onSelectionChange={(id) => setEnvironmentId(id?.toString())}
                            isDisabled={association.isPending}
                        >
                            {(environment) => <Item key={environment.id}>{environment.name}</Item>}
                        </Picker>
                    )}
                    {association.isError && <Text>Could not associate this environment. Please try again.</Text>}
                </Content>
                <ButtonGroup>
                    <Button variant='secondary' onPress={onCancel}>
                        Cancel
                    </Button>
                    {!hasProjectEnvironments && (
                        <Button variant='accent' href={paths.project.environments.new({ project_id })}>
                            Create environment
                        </Button>
                    )}
                    {environments.length > 0 && (
                        <Button
                            variant='accent'
                            isDisabled={environmentId === undefined}
                            isPending={association.isPending}
                            onPress={() => {
                                if (environmentId === undefined) return;
                                mutateAssociateEnvironment({
                                    params: { path: { dataset_id } },
                                    body: { environment_id: environmentId },
                                });
                            }}
                        >
                            Use environment
                        </Button>
                    )}
                </ButtonGroup>
            </Dialog>
        </DialogContainer>
    );
};

export const RecordingEnvironmentGate = ({
    project_id,
    dataset_id,
    onCancel,
    children,
}: RecordingEnvironmentGateProps) => {
    const { data: recordingEnvironments } = $api.useSuspenseQuery(
        'get',
        '/api/dataset/{dataset_id}/recording-environments',
        { params: { path: { dataset_id } } }
    );
    const { data: environments } = $api.useSuspenseQuery('get', '/api/projects/{project_id}/environments', {
        params: { path: { project_id } },
    });
    const recordableEnvironments = environments.filter(({ cameras }) => (cameras?.length ?? 0) > 0);
    const recordingEnvironment = recordingEnvironments.find(({ environment_id }) =>
        recordableEnvironments.some(({ id }) => id === environment_id)
    );

    if (recordingEnvironment !== undefined) return children(recordingEnvironment);

    return (
        <SelectRecordingEnvironment
            key={dataset_id}
            project_id={project_id}
            dataset_id={dataset_id}
            environments={recordableEnvironments}
            hasProjectEnvironments={environments.length > 0}
            onCancel={onCancel}
        />
    );
};
