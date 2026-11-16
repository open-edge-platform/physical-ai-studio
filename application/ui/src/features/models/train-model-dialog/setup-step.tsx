import { Flex, Item, Key, Picker, StatusLight, Text } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { SchemaAvailablePolicy, SchemaDeviceInfo, SchemaProjectInput } from '../../../api/openapi-spec';
import { InlineAlert } from '../../robots/setup-wizard/shared/inline-alert';
import { formatBytes } from './policies';
import { PolicyAccessAlert, PolicyAccessBackend } from './policy-access-alert';
import { PolicySelection } from './policy-selection';
import { ALL_GPUS_KEY, TrainingTargetOption } from './train-model-dialog';

export const DEFAULT_MODAL_GPU = 'deployment-default';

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
    datasets: SchemaProjectInput['datasets'];
    selectedDataset: Key | null;
    onSelectedDatasetChange: (value: Key | null) => void;
    trainingTargetOptions: TrainingTargetOption[];
    targetId: Key | null;
    onTargetIdChange: (value: Key | null) => void;
    trainingDevices: SchemaDeviceInfo[];
    busyGpuKeys?: Set<string>;
    /** Number of CUDA GPUs one job can train on together; 0 hides the option. */
    allGpusCount: number;
    selectedGpuKey: Key | null;
    onSelectedGpuKeyChange: (value: Key | null) => void;
    selectedGpuUnavailable: boolean;
    remoteUnavailable: boolean;
    selectedPolicy: string;
    availablePolicies: SchemaAvailablePolicy[];
    isLoadingPolicies: boolean;
    policiesUnavailable?: boolean;
    onSelectedPolicyChange: (policy: string) => void;
    isPolicyDisabled: boolean;
    isModalTarget?: boolean;
    policyAccessBackend: PolicyAccessBackend;
    modalGpu?: Key | null;
    onModalGpuChange?: (value: Key | null) => void;
    activeDevice: SchemaDeviceInfo | null;
}

export const SetupStep = ({
    datasets,
    selectedDataset,
    onSelectedDatasetChange,
    trainingTargetOptions,
    targetId,
    onTargetIdChange,
    trainingDevices,
    busyGpuKeys,
    allGpusCount,
    selectedGpuKey,
    onSelectedGpuKeyChange,
    selectedGpuUnavailable,
    remoteUnavailable,
    selectedPolicy,
    availablePolicies,
    isLoadingPolicies,
    policiesUnavailable,
    onSelectedPolicyChange,
    isPolicyDisabled,
    isModalTarget = false,
    policyAccessBackend,
    modalGpu,
    onModalGpuChange,
    activeDevice,
}: SetupStepProps) => (
    <Flex direction='column' gap='size-200' width='100%'>
        {remoteUnavailable && (
            <InlineAlert variant='warning'>
                Can&apos;t reach the remote trainer, so training can&apos;t start. Make sure it&apos;s running, then try
                again.
            </InlineAlert>
        )}

        <Picker label='Dataset' selectedKey={selectedDataset} onSelectionChange={onSelectedDatasetChange} width='100%'>
            {datasets.map((dataset) => (
                <Item key={dataset.id}>{dataset.name}</Item>
            ))}
        </Picker>

        <Picker
            label='Run on'
            selectedKey={targetId}
            onSelectionChange={onTargetIdChange}
            width='100%'
            items={trainingTargetOptions}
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

        {isModalTarget && <ModalGpuPicker selectedKey={modalGpu} onSelectionChange={onModalGpuChange} />}

        {(trainingDevices.length > 1 || selectedGpuKey !== null) && (
            <Picker
                label='GPU'
                selectedKey={selectedGpuKey ?? (activeDevice ? `${activeDevice.type}:${activeDevice.index}` : null)}
                onSelectionChange={onSelectedGpuKeyChange}
                width='100%'
                items={[
                    ...trainingDevices.map((device) => ({
                        key: `${device.type}:${device.index}`,
                        label: `${device.type.toUpperCase()} ${device.index} — ${device.name}${
                            device.memory ? ` (${formatBytes(device.memory)})` : ''
                        }`,
                        busy: busyGpuKeys?.has(`${device.type}:${device.index}`),
                    })),
                    ...(allGpusCount > 1
                        ? [
                              {
                                  key: ALL_GPUS_KEY,
                                  label: `All GPUs (${allGpusCount})`,
                                  busy: trainingDevices.some(
                                      (device) =>
                                          device.type === 'cuda' && busyGpuKeys?.has(`${device.type}:${device.index}`)
                                  ),
                              },
                          ]
                        : []),
                ]}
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
        {selectedGpuUnavailable && (
            <InlineAlert variant='warning'>The selected GPU is no longer available. Choose another GPU.</InlineAlert>
        )}

        <PolicySelection
            selectedPolicy={selectedPolicy}
            availablePolicies={availablePolicies}
            isLoadingPolicies={isLoadingPolicies}
            policiesUnavailable={policiesUnavailable}
            onSelectionChange={onSelectedPolicyChange}
            isDisabled={isPolicyDisabled}
            trainingDevice={activeDevice}
        />
        <PolicyAccessAlert policy={selectedPolicy} backend={policyAccessBackend} />
    </Flex>
);
