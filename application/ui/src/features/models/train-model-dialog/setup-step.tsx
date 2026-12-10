import { Flex, Item, Key, Picker, StatusLight, Text } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { useProject } from '../../projects/use-project';
import { InlineAlert } from '../../robots/setup-wizard/shared/inline-alert';
import { formatBytes } from './policies';
import { PolicyAccessAlert } from './policy-access-alert';
import { PolicySelection } from './policy-selection';
import { useAvailablePolicies } from './use-available-policies';
import { DEFAULT_MODAL_GPU, TrainingTargetSelection } from './use-training-target';

const ModalGpuPicker = ({
    selectedKey,
    onSelectionChange,
}: {
    selectedKey?: Key | null;
    onSelectionChange?: (key: Key | null) => void;
}) => {
    const { data, isLoading, isError } = $api.useQuery('get', '/api/remote-trainers/providers/modal/schema');
    const choices = [{ value: DEFAULT_MODAL_GPU, label: 'Deployment default' }, ...(data?.gpu_choices ?? [])];

    return (
        <>
            <Picker
                label='GPU'
                selectedKey={selectedKey}
                onSelectionChange={onSelectionChange}
                width='100%'
                items={choices}
                isDisabled={isLoading}
            >
                {(choice) => <Item key={choice.value}>{choice.label}</Item>}
            </Picker>
            {isError && !data && (
                <InlineAlert variant='warning'>
                    Could not load Modal GPU overrides. You can still train with the deployment default.
                </InlineAlert>
            )}
        </>
    );
};

interface SetupStepProps {
    target: TrainingTargetSelection;
    dataset: {
        selected: Key | null;
        onChange: (value: Key | null) => void;
    };
    policy: {
        selected: string;
        onChange: (policy: string) => void;
    };
}

export const SetupStep = ({ target, dataset, policy }: SetupStepProps) => {
    const { datasets } = useProject();
    const { availablePolicies, isLoadingPolicies, policiesUnavailable } = useAvailablePolicies(target.remoteTrainerId);
    const busyGpuKeys = target.isRemoteTarget ? target.busyGpuKeys : undefined;

    return (
        <Flex direction='column' gap='size-200' width='100%'>
            {target.remoteUnavailable && (
                <InlineAlert variant='warning'>
                    Can&apos;t reach the remote trainer, so training can&apos;t start. Make sure it&apos;s running, then
                    try again.
                </InlineAlert>
            )}

            <Picker label='Dataset' selectedKey={dataset.selected} onSelectionChange={dataset.onChange} width='100%'>
                {datasets.map((item) => (
                    <Item key={item.id}>{item.name}</Item>
                ))}
            </Picker>

            <Picker
                label='Run on'
                selectedKey={target.targetId}
                onSelectionChange={target.onTargetIdChange}
                width='100%'
                items={target.trainingTargetOptions}
            >
                {(trainingTarget) => (
                    <Item key={trainingTarget.id} textValue={trainingTarget.label}>
                        <Text>{trainingTarget.label}</Text>
                        {/* `Item` only recognizes plain `Text` children for its label/description
                            slots (a `StatusLight` isn't one), so nest it inside the description
                            slot rather than passing it as a sibling — otherwise both children
                            collapse into the same "label" grid area and overlap. */}
                        <Text slot='description'>{trainingTarget.statusLabel}</Text>
                        <Text slot='icon'>
                            <StatusLight variant={trainingTarget.statusVariant} marginBottom={0} />
                        </Text>
                    </Item>
                )}
            </Picker>

            {target.isModalTarget && (
                <ModalGpuPicker selectedKey={target.modalGpu} onSelectionChange={target.onModalGpuChange} />
            )}

            {(target.trainingDevices.length > 1 || target.selectedGpuKey !== null) && (
                <Picker
                    label='GPU'
                    selectedKey={
                        target.selectedGpuKey ??
                        (target.activeDevice ? `${target.activeDevice.type}:${target.activeDevice.index}` : null)
                    }
                    onSelectionChange={target.onSelectedGpuKeyChange}
                    width='100%'
                    items={target.trainingDevices.map((device) => ({
                        key: `${device.type}:${device.index}`,
                        label: `${device.type.toUpperCase()} ${device.index} — ${device.name}${
                            device.memory ? ` (${formatBytes(device.memory)})` : ''
                        }`,
                        busy: busyGpuKeys?.has(`${device.type}:${device.index}`),
                    }))}
                >
                    {(device) => (
                        <Item key={device.key} textValue={device.label}>
                            <Text>{device.label}</Text>
                            {device.busy !== undefined && (
                                <Text slot='icon'>
                                    <StatusLight
                                        variant={device.busy ? 'yellow' : 'positive'}
                                        role='status'
                                        aria-label={device.busy ? 'GPU busy; new jobs will wait' : 'GPU free'}
                                        marginBottom={0}
                                    />
                                </Text>
                            )}
                        </Item>
                    )}
                </Picker>
            )}
            {target.selectedGpuUnavailable && (
                <InlineAlert variant='warning'>
                    The selected GPU is no longer available. Choose another GPU.
                </InlineAlert>
            )}

            <PolicySelection
                selectedPolicy={policy.selected}
                availablePolicies={availablePolicies}
                isLoadingPolicies={isLoadingPolicies}
                policiesUnavailable={policiesUnavailable}
                onSelectionChange={policy.onChange}
                trainingDevice={target.activeDevice}
            />
            <PolicyAccessAlert policy={policy.selected} backend={target.targetConnectionMode ?? 'local'} />
        </Flex>
    );
};
