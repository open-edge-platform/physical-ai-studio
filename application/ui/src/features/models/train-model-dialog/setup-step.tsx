import { Checkbox, CheckboxGroup, Flex, Item, Key, Picker, StatusLight, Text } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { SchemaAvailablePolicy, SchemaDeviceInfo, SchemaProjectInput } from '../../../api/openapi-spec';
import { InlineAlert } from '../../robots/setup-wizard/shared/inline-alert';
import { gpuKey } from './gpu-selection';
import { formatBytes } from './policies';
import { PolicyAccessAlert, PolicyAccessBackend } from './policy-access-alert';
import { PolicySelection } from './policy-selection';
import { TrainingTargetOption } from './train-model-dialog';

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
    localTrainingDevices: SchemaDeviceInfo[];
    selectedLocalGpuKey: Key | null;
    onSelectedLocalGpuKeyChange: (value: Key | null) => void;
    selectedLocalGpuUnavailable: boolean;
    /** Devices shown in the multi-GPU checklist (remote trainer or local multi-CUDA host). */
    gpuChecklistDevices: SchemaDeviceInfo[];
    busyGpuKeys: Set<string>;
    /** Whether the GPU checklist is shown instead of the single-GPU picker. */
    showGpuChecklist: boolean;
    /** `type:index` keys of the ticked GPUs. */
    selectedGpuKeys: string[];
    onSelectedGpuKeysChange: (keys: string[]) => void;
    /** Whether "Auto-select all free GPUs" is offered (remote trainer and policy can train on a chosen set). */
    canAutoSelectGpus: boolean;
    autoSelectGpus: boolean;
    onAutoSelectGpusChange: (enabled: boolean) => void;
    /** Why the ticked GPUs can't train, if they can't. */
    gpuSelectionError: string | null;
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
    localTrainingDevices,
    selectedLocalGpuKey,
    onSelectedLocalGpuKeyChange,
    selectedLocalGpuUnavailable,
    gpuChecklistDevices,
    busyGpuKeys,
    showGpuChecklist,
    selectedGpuKeys,
    onSelectedGpuKeysChange,
    canAutoSelectGpus,
    autoSelectGpus,
    onAutoSelectGpusChange,
    gpuSelectionError,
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

        {!showGpuChecklist && (localTrainingDevices.length > 1 || selectedLocalGpuKey !== null) && (
            <Picker
                label='GPU'
                selectedKey={selectedLocalGpuKey ?? (activeDevice ? gpuKey(activeDevice) : null)}
                onSelectionChange={onSelectedLocalGpuKeyChange}
                width='100%'
                items={localTrainingDevices.map((device) => ({
                    key: gpuKey(device),
                    label: `${device.type.toUpperCase()} ${device.index} — ${device.name}${
                        device.memory ? ` (${formatBytes(device.memory)})` : ''
                    }`,
                }))}
            >
                {(device) => (
                    <Item key={device.key} textValue={device.label}>
                        <Text>{device.label}</Text>
                    </Item>
                )}
            </Picker>
        )}
        {selectedLocalGpuUnavailable && (
            <InlineAlert variant='warning'>The selected GPU is no longer available. Choose another GPU.</InlineAlert>
        )}

        {showGpuChecklist && (
            <Flex direction='column' gap='size-50' width='100%'>
                <CheckboxGroup
                    label='GPUs'
                    width='100%'
                    value={selectedGpuKeys}
                    onChange={onSelectedGpuKeysChange}
                    isDisabled={autoSelectGpus}
                    validationState={gpuSelectionError === null ? undefined : 'invalid'}
                    errorMessage={gpuSelectionError ?? undefined}
                    description={
                        selectedGpuKeys.length > 1 && gpuSelectionError === null
                            ? 'Each GPU holds a full copy of the model (faster training, slightly more VRAM per GPU).'
                            : undefined
                    }
                >
                    {gpuChecklistDevices.map((device) => (
                        <Checkbox key={gpuKey(device)} value={gpuKey(device)}>
                            {`${device.type.toUpperCase()} ${device.index} — ${device.name}${
                                device.memory ? ` (${formatBytes(device.memory)})` : ''
                            }${busyGpuKeys.has(gpuKey(device)) ? ' · busy' : ''}`}
                        </Checkbox>
                    ))}
                </CheckboxGroup>
                {canAutoSelectGpus && (
                    <Checkbox isSelected={autoSelectGpus} onChange={onAutoSelectGpusChange}>
                        Auto-select all free GPUs
                    </Checkbox>
                )}
            </Flex>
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
