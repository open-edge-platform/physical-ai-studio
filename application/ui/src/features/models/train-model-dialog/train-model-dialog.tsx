import { useEffect, useMemo, useState } from 'react';

import { Button, ButtonGroup, Content, Dialog, Divider, Flex, Heading, Key, Text, TextField, View } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { getApiErrorMessage } from '../../../api/errors';
import {
    SchemaDeviceInfo,
    SchemaTrainJob as SchemaJob,
    SchemaLocalTrainJobRequest,
    SchemaModalTrainingOptions,
    SchemaPolicyCameraSlot,
    SchemaRemoteTrainJobRequest,
} from '../../../api/openapi-spec';
import { isOperationalIssue, issueToasts, showIssueError } from '../../../components/notification/issue-toasts';
import { useProject } from '../../projects/use-project';
import { InlineAlert } from '../../robots/setup-wizard/shared/inline-alert';
import { getDisplayHealth, healthLabel, healthVariant } from '../../training-targets/remote-trainer-health-utils';
import { useRemoteTrainersHealth } from '../../training-targets/training-targets-table/use-remote-trainers-health';
import { useRemoteTrainerHealth } from '../../training-targets/use-remote-trainer-health';
import { supportsLora } from '../shared/peft';
import { supportsSnapflow } from '../shared/snapflow';
import { ExportStep } from './export-step';
import { FeatureMappingStep } from './feature-mapping-step';
import { formatBytes } from './policies';
import { DEFAULT_MODAL_GPU, SetupStep } from './setup-step';
import { TrainingDeviceInfo } from './training-device-info';
import { MIN_EPOCHS_FOR_SNAPFLOW, TrainingLimitUnit, TrainingParameters } from './training-parameters';
import { getEstimatedTrainingEpochs, getEstimatedTrainingSteps } from './training-steps';
import { TrainingSummaryNote } from './training-summary-note';
import { useExportBackends } from './use-export-backends';
import { useFeatureMapping } from './use-feature-mapping';
import { pickBestDevice, useTrainingDevices } from './use-training-devices';
import { getWizardSteps, WizardStep } from './wizard-steps';

export type SchemaTrainJob = Omit<SchemaJob, 'payload'> & {
    payload: SchemaJob['payload'];
};

interface TrainModelDialogProps {
    close: (job: SchemaJob | undefined) => void;
    defaultMaxEpochs?: number;
}

export type TrainingTargetKind = 'local' | 'trainer';

export type TrainingTargetStatusVariant = 'positive' | 'notice' | 'negative' | 'neutral' | 'yellow';

export type TrainingTargetOption = {
    id: string;
    label: string;
    /** `local` or `trainer:<remote_trainer_id>`. */
    kind: TrainingTargetKind;
    statusVariant: TrainingTargetStatusVariant;
    statusLabel: string;
};

const LOCAL_TARGET_ID = 'local';
const EMPTY_CAMERA_SLOTS: SchemaPolicyCameraSlot[] = [];

/** Mirrors `_DEFAULT_SNAPFLOW_DISTILL_EPOCHS` in the backend payload schema. */
const DEFAULT_SNAPFLOW_DISTILL_EPOCHS = 3;
const DEFAULT_MAX_STEPS = 20_000;
const DEFAULT_SNAPFLOW_DISTILL_STEPS = 5_000;

/** Strip the `trainer:` prefix off a training-target option id. */
const targetRawId = (id: string): string => id.split(':', 2)[1] ?? id;

const formatSummaryDevice = (target: string, device: SchemaDeviceInfo | null, modalGpu?: Key): string => {
    if (modalGpu === DEFAULT_MODAL_GPU) return `${target} — Deployment default GPU`;
    if (modalGpu !== undefined) return `${target} — NVIDIA ${modalGpu}`;
    if (!device) return target;
    const memory = device.memory ? `, ${formatBytes(device.memory)}` : '';
    return `${target} — ${device.type.toUpperCase()} ${device.index} — ${device.name}${memory}`;
};

export const TrainModelDialog = ({ close, defaultMaxEpochs }: TrainModelDialogProps) => {
    const { devices: localDevices } = useTrainingDevices();
    const bestDevice = pickBestDevice(localDevices);
    const { data: remoteTrainers = [] } = $api.useQuery('get', '/api/remote-trainers');
    const { data: jobs = [] } = $api.useQuery('get', '/api/jobs');
    const gpuKey = (device: SchemaDeviceInfo) => `${device.type}:${device.index}`;
    // Trainer memory telemetry also sees jobs from other Studio installations.
    const busyGpuKeysFor = (trainerId: string, devices: SchemaDeviceInfo[]) =>
        new Set([
            ...devices.filter((device) => device.busy).map(gpuKey),
            ...jobs.flatMap((job) =>
                job.type === 'training' &&
                job.status === 'running' &&
                job.payload.training_target === 'remote' &&
                job.payload.remote_trainer_id === trainerId
                    ? [`${job.payload.device?.type ?? devices[0]?.type}:${job.payload.device?.index ?? 0}`]
                    : []
            ),
        ]);
    const remoteTrainerHealthById = useRemoteTrainersHealth(remoteTrainers.map((t) => t.id));
    // One control lists every target type (local, direct-URL trainer - which
    // also covers an SSH-tunneled trainer) rather than a local/remote mode
    // toggle, so the derived `training_target` is always unambiguous. Each
    // option carries its own status variant/label so the "Run on" dropdown
    // shows, at a glance, which targets are currently working correctly.
    const trainingTargetOptions: TrainingTargetOption[] = [
        {
            id: LOCAL_TARGET_ID,
            label: 'This machine (local)',
            kind: 'local',
            statusVariant: 'positive',
            statusLabel: bestDevice ? bestDevice.type.toUpperCase() : 'CPU only',
        },
        ...remoteTrainers.map((remoteTrainer) => {
            const entry = remoteTrainerHealthById.get(remoteTrainer.id);
            const displayHealth = getDisplayHealth(remoteTrainer.id, entry?.health, entry?.hasError ?? false);
            const isChecking = entry?.isChecking ?? false;
            const devices = ['aws_batch', 'modal'].includes(remoteTrainer.connection_mode)
                ? []
                : (displayHealth?.devices ?? []);
            const busyKeys = busyGpuKeysFor(remoteTrainer.id, devices);
            const isTraining = busyKeys.size > 0;
            const freeCount = devices.filter((device) => !busyKeys.has(gpuKey(device))).length;
            const healthy = displayHealth?.status === 'healthy';
            return {
                id: `trainer:${remoteTrainer.id}`,
                label: remoteTrainer.name,
                kind: 'trainer' as const,
                statusVariant:
                    healthy && isTraining && freeCount === 0 ? 'yellow' : healthVariant(displayHealth, isChecking),
                statusLabel:
                    healthy && devices.length > 1
                        ? `${freeCount}/${devices.length} GPUs free`
                        : isTraining && healthy
                          ? 'Training in progress'
                          : healthLabel(displayHealth, isChecking),
            };
        }),
    ];

    const [currentStep, setCurrentStep] = useState<WizardStep>('setup');
    const [selectedPolicy, setSelectedPolicy] = useState('act');
    const [customName, setCustomName] = useState<string>();
    const [targetId, setTargetId] = useState<Key | null>(LOCAL_TARGET_ID);
    const remoteTrainerId =
        targetId === null || targetId === LOCAL_TARGET_ID ? undefined : targetRawId(String(targetId));
    const targetConnectionMode = remoteTrainers.find((trainer) => trainer.id === remoteTrainerId)?.connection_mode;
    const isModalTarget = targetConnectionMode === 'modal';
    const isOnDemandTarget = isModalTarget || targetConnectionMode === 'aws_batch';
    const {
        data: availablePolicies = [],
        isLoading: isLoadingPolicies,
        isError: policiesUnavailable,
    } = $api.useQuery(
        'get',
        '/api/policies/available',
        { params: { query: { remote_trainer_id: remoteTrainerId } } },
        { staleTime: remoteTrainerId ? 0 : undefined }
    );
    const { datasets, id: projectId } = useProject();

    const defaultDatasetId = datasets.length === 1 ? (datasets[0].id ?? null) : null;
    const [selectedDataset, setSelectedDataset] = useState<Key | null>(defaultDatasetId);
    const { data: selectedDatasetEpisodes } = $api.useQuery(
        'get',
        '/api/dataset/{dataset_id}/episodes',
        { params: { path: { dataset_id: selectedDataset?.toString() ?? '' } } },
        { enabled: selectedDataset !== null }
    );
    const [maxEpochs, setMaxEpochs] = useState<number>(defaultMaxEpochs ?? 5);
    const [maxSteps, setMaxSteps] = useState(DEFAULT_MAX_STEPS);
    const [limitUnit, setLimitUnit] = useState<TrainingLimitUnit>('epochs');
    const [batchSize, setBatchSize] = useState<number>(8);
    const [numWorkers, setNumWorkers] = useState<Key | null>('auto');
    const [autoScaleBatchSize, setAutoScaleBatchSize] = useState<boolean>(false);
    const [precision, setPrecision] = useState<Key | null>(bestDevice?.type === 'cuda' ? 'bf16-mixed' : '32-true');
    // Once the user picks a precision, changing the training device must not reset it.
    const [precisionTouched, setPrecisionTouched] = useState(false);
    const [compileModel, setCompileModel] = useState<boolean>(false);
    const [valSplit, setValSplit] = useState(0.1);
    const [enableWorldModel, setEnableWorldModel] = useState(true);
    const [loraEnabled, setLoraEnabled] = useState<boolean>(false);
    const [loraRank, setLoraRank] = useState<number>(32);
    const [loraAlpha, setLoraAlpha] = useState<number | null>(null);
    const [loraDropout, setLoraDropout] = useState<number>(0.05);
    const [loraUseDora, setLoraUseDora] = useState<boolean>(false);
    const [snapflowEnabled, setSnapflowEnabled] = useState<boolean>(false);
    const [snapflowDistillEpochs, setSnapflowDistillEpochs] = useState<number>(DEFAULT_SNAPFLOW_DISTILL_EPOCHS);
    const [snapflowDistillSteps, setSnapflowDistillSteps] = useState(DEFAULT_SNAPFLOW_DISTILL_STEPS);
    const [augmentImages, setAugmentImages] = useState<boolean>(false);
    const [appliedPolicy, setAppliedPolicy] = useState<string | null>(null);
    const [selectedGpuKey, setSelectedGpuKey] = useState<Key | null>(null);
    // A Modal health check does not allocate or report GPUs; select one for the job.
    const [selectedModalGpu, setSelectedModalGpu] = useState<Key | null>(null);
    const modalGpu = selectedModalGpu ?? DEFAULT_MODAL_GPU;
    const selectedTarget = trainingTargetOptions.find((option) => option.id === targetId) ?? null;
    const isRemoteTarget = selectedTarget?.kind === 'trainer';
    const isJepaSupported = selectedPolicy === 'vla_jepa' && baseModel === undefined;
    const isLoraSupported = supportsLora(selectedPolicy);
    const isLoraRequested = isLoraSupported && loraEnabled;
    const isSnapflowSupported = supportsSnapflow(selectedPolicy);
    const activeLimit = limitUnit === 'epochs' ? maxEpochs : maxSteps;
    const distillLimit = limitUnit === 'epochs' ? snapflowDistillEpochs : snapflowDistillSteps;
    const isSnapflowRequested =
        isSnapflowSupported && snapflowEnabled && (limitUnit === 'steps' || activeLimit >= MIN_EPOCHS_FOR_SNAPFLOW);
    const totalBudget = activeLimit + (isSnapflowRequested ? distillLimit : 0);
    const limitMaximum = limitUnit === 'epochs' ? 10_000 : 100_000;
    const isBudgetValid =
        Number.isInteger(activeLimit) &&
        activeLimit >= 1 &&
        activeLimit <= limitMaximum &&
        (!isSnapflowRequested || (Number.isInteger(distillLimit) && distillLimit >= 1 && distillLimit <= limitMaximum));
    const estimatedTrainingCount = useMemo(() => {
        if (selectedDatasetEpisodes === undefined) {
            return undefined;
        }
        const episodeLengths = selectedDatasetEpisodes.map(({ length }) => length);
        return limitUnit === 'steps'
            ? getEstimatedTrainingEpochs(episodeLengths, batchSize, totalBudget, valSplit)
            : getEstimatedTrainingSteps(episodeLengths, batchSize, totalBudget, valSplit);
    }, [limitUnit, totalBudget, selectedDatasetEpisodes, batchSize, valSplit]);
    const {
        health: remoteTrainerHealth,
        isChecking: isCheckingRemoteTrainer,
        checkHealth: checkRemoteTrainerHealth,
    } = useRemoteTrainerHealth(isRemoteTarget ? targetRawId(selectedTarget.id) : null);
    const remoteUnavailable =
        isRemoteTarget &&
        ((isOnDemandTarget && remoteTrainerHealth !== undefined && remoteTrainerHealth?.status !== 'healthy') ||
            remoteTrainerHealth?.status === 'unreachable' ||
            remoteTrainerHealth?.status === 'starting' ||
            remoteTrainerHealth?.reason_code === 'docker_unavailable' ||
            remoteTrainerHealth?.reason_code === 'accelerator_unavailable' ||
            remoteTrainerHealth?.reason_code === 'container_accelerator_unavailable');
    const {
        data: policyAccess,
        isLoading: isCheckingPolicyAccess,
        isError: policyAccessCheckFailed,
    } = $api.useQuery('get', '/api/policies/{policy}/training-backend/{backend}/huggingface-access', {
        params: { path: { policy: selectedPolicy, backend: targetConnectionMode ?? 'local' } },
    });
    // A denied Studio token also blocks Modal: it takes precedence over the deployed secret.
    // Don't require a Studio token for Modal, since the deployed function can supply its own.
    const hasRequiredHuggingFaceDependency =
        policyAccess?.requirements.some((requirement) => requirement.required) ?? true;
    const policyAccessBlocksTraining =
        isCheckingPolicyAccess ||
        (!isModalTarget && policyAccessCheckFailed && hasRequiredHuggingFaceDependency) ||
        policyAccess?.requirements.some(
            ({ required, status }) => required && (status === 'denied' || status === 'missing_token')
        ) === true;
    const remoteDevices = isOnDemandTarget ? [] : (remoteTrainerHealth?.devices ?? []);
    const busyGpuKeys = busyGpuKeysFor(targetRawId(selectedTarget?.id ?? ''), remoteDevices);
    const trainingDevices = isRemoteTarget
        ? remoteDevices
        : localDevices.filter((device) => device.type === 'cuda' || device.type === 'xpu');
    // Remote jobs default to the first free GPU; local jobs keep the highest-VRAM default.
    const defaultDevice = isRemoteTarget
        ? (remoteDevices.find((device) => !busyGpuKeys.has(gpuKey(device))) ?? remoteDevices[0] ?? null)
        : (bestDevice ?? trainingDevices[0] ?? null);
    const activeDevice =
        selectedGpuKey === null
            ? defaultDevice
            : (trainingDevices.find((device) => gpuKey(device) === selectedGpuKey) ?? null);
    const selectedGpuUnavailable = selectedGpuKey !== null && activeDevice === null;
    const selectedGpuBusy = isRemoteTarget && activeDevice !== null && busyGpuKeys.has(gpuKey(activeDevice));

    const deviceType = isModalTarget ? 'cuda' : activeDevice?.type;

    const {
        data: policyConfiguration,
        isError: configurationFailed,
        refetch: refetchConfiguration,
    } = $api.useQuery('get', '/api/policies/{policy}/default-training-config', {
        params: { path: { policy: selectedPolicy } },
    });
    const configurationReady = policyConfiguration !== undefined && appliedPolicy === selectedPolicy;

    useEffect(() => {
        // A cached refetch must not reset edits. Each policy selection starts a new draft.
        if (policyConfiguration === undefined || appliedPolicy === selectedPolicy) {
            return;
        }
        const defaults = policyConfiguration.defaults;
        setLimitUnit(defaultMaxEpochs !== undefined || defaults.max_epochs !== null ? 'epochs' : 'steps');
        setMaxEpochs(defaultMaxEpochs ?? defaults.max_epochs ?? 5);
        setMaxSteps(defaults.max_steps ?? DEFAULT_MAX_STEPS);
        setBatchSize(defaults.batch_size);
        setNumWorkers(String(defaults.num_workers));
        setAutoScaleBatchSize(defaults.auto_scale_batch_size);
        setPrecision(defaults.precision ?? (deviceType === 'cuda' ? 'bf16-mixed' : '32-true'));
        setPrecisionTouched(defaults.precision !== null);
        setCompileModel(defaults.compile_model);
        setAugmentImages(defaults.augment_images);
        setValSplit(defaults.validation.split);
        setLoraEnabled(defaults.lora !== null);
        setLoraRank(defaults.lora?.rank ?? 32);
        setLoraAlpha(defaults.lora?.alpha ?? null);
        setLoraDropout(defaults.lora?.dropout ?? 0.05);
        setLoraUseDora(defaults.lora?.use_dora ?? false);
        setSnapflowEnabled(defaults.snapflow !== null);
        setSnapflowDistillEpochs(defaults.snapflow?.distill_epochs ?? DEFAULT_SNAPFLOW_DISTILL_EPOCHS);
        setSnapflowDistillSteps(defaults.snapflow?.distill_steps ?? DEFAULT_SNAPFLOW_DISTILL_STEPS);
        setAppliedPolicy(selectedPolicy);
    }, [policyConfiguration, appliedPolicy, selectedPolicy, defaultMaxEpochs, deviceType]);

    useEffect(() => {
        if (precisionTouched) {
            return;
        }
        setPrecision(deviceType === 'cuda' ? 'bf16-mixed' : '32-true');
    }, [deviceType, precisionTouched]);

    // Cameras are mapped onto the policy's fixed camera slots; the mapping lives
    // here so the step can be left and re-entered without losing it.
    const cameraSlots = policyConfiguration?.camera_slots ?? EMPTY_CAMERA_SLOTS;
    const featureMapping = useFeatureMapping(cameraSlots, selectedDataset?.toString());

    // Which formats the trained model is exported to; the policy decides what is
    // on offer.
    const exportSelection = useExportBackends(selectedPolicy, remoteTrainerId);

    const trainMutation = $api.useMutation('post', '/api/jobs:train', {
        meta: {
            invalidates: [['get', '/api/jobs']],
        },
    });
    // `save` awaits health re-checks before it ever calls `mutateAsync`, so
    // `trainMutation.isPending` alone doesn't cover the whole submission window
    // — a double-click (or the dialog's slow close after success) can start a
    // second `save()` call while the first one is still awaiting those checks.
    // Track submission with its own flag so a second call is a no-op for the
    // entire duration, not just while the mutation itself is in flight.
    const [isSubmitting, setIsSubmitting] = useState(false);
    // Surfaced when the final remote-trainer health check or job submission fails.
    const [submitError, setSubmitError] = useState<string | null>(null);

    const selectedPolicyName = availablePolicies.find((policy) => policy.id === selectedPolicy)?.name ?? selectedPolicy;
    const name = customName ?? selectedPolicyName;

    // Setup selections must remain valid throughout the wizard.
    const isSetupIncomplete =
        !selectedDataset ||
        !configurationReady ||
        !selectedPolicy ||
        policiesUnavailable ||
        isLoadingPolicies ||
        !availablePolicies.some((policy) => policy.id === selectedPolicy) ||
        targetId === null ||
        remoteUnavailable ||
        selectedGpuUnavailable ||
        policyAccessBlocksTraining;

    // Policies without a fixed camera order skip the feature-mapping step.
    const hasCameraSlots = cameraSlots.length > 0;
    const steps = useMemo(() => getWizardSteps(hasCameraSlots), [hasCameraSlots]);
    const hasFeatureMapping = steps.includes('feature-mapping');
    // Switching to a policy that skips a step can leave `currentStep` behind, and
    // the setup step is the only one every policy has.
    const activeStep = steps.includes(currentStep) ? currentStep : 'setup';
    const currentStepIndex = steps.indexOf(activeStep);
    const isLastStep = currentStepIndex === steps.length - 1;

    const isStepBlocked =
        isSetupIncomplete ||
        ((activeStep === 'training-parameters' || activeStep === 'export') && (!name.trim() || !isBudgetValid)) ||
        // Checked on every step from the mapping on, not just its own: the dataset's
        // cameras can finish loading after Next was pressed and turn the mapping invalid.
        (hasFeatureMapping && activeStep !== 'setup' && featureMapping.error !== null) ||
        (activeStep === 'export' && (exportSelection.isLoading || exportSelection.error !== null));

    // What the later steps recap: the trainer that runs the job and the device it
    // trains on, plus the dataset and policy the run is about.
    const targetLabel = selectedTarget?.label ?? 'This machine (local)';
    const summaryDevice = formatSummaryDevice(targetLabel, activeDevice, isModalTarget ? modalGpu : undefined);
    const selectedDatasetName =
        datasets.find((dataset) => dataset.id === selectedDataset?.toString())?.name ?? 'No dataset';

    const goToStep = (offset: number) => {
        const nextStep = steps[currentStepIndex + offset];

        if (nextStep !== undefined) {
            setCurrentStep(nextStep);
        }
    };

    const save = async () => {
        if (isSubmitting) {
            return;
        }

        const dataset_id = selectedDataset?.toString();

        if (
            !name.trim() ||
            !dataset_id ||
            !selectedPolicy ||
            selectedTarget === null ||
            !configurationReady ||
            !isBudgetValid
        ) {
            return;
        }

        setIsSubmitting(true);
        setSubmitError(null);
        try {
            if (policiesUnavailable || !availablePolicies.some((policy) => policy.id === selectedPolicy)) {
                setSubmitError('This policy is not available on the selected training target.');
                return;
            }
            if (exportSelection.isLoading) {
                setSubmitError('Export formats are still loading. Try again in a moment.');
                return;
            }
            if (selectedGpuUnavailable) {
                setSubmitError('The selected GPU is no longer available. Choose another GPU.');
                return;
            }
            let submissionDevice = activeDevice;
            if (isRemoteTarget) {
                // Final guard: the remote trainer may have gone offline since the last
                // poll, so re-check availability right before submitting the job.
                const latestHealth = await checkRemoteTrainerHealth();
                if (latestHealth?.issues?.length) {
                    issueToasts.replaceSource(`trainer:${targetRawId(selectedTarget.id)}`, latestHealth.issues);
                    return;
                }
                if (
                    latestHealth === null ||
                    latestHealth.status === 'unreachable' ||
                    (isOnDemandTarget && latestHealth.status !== 'healthy')
                ) {
                    setSubmitError("Can't reach the remote trainer right now. Make sure it's running, then try again.");
                    return;
                }
                const latestDevices = isOnDemandTarget ? [] : (latestHealth.devices ?? []);
                const latestBusyGpuKeys = busyGpuKeysFor(targetRawId(selectedTarget.id), latestDevices);
                submissionDevice =
                    selectedGpuKey === null
                        ? (latestDevices.find((device) => !latestBusyGpuKeys.has(gpuKey(device))) ??
                          latestDevices[0] ??
                          null)
                        : (latestDevices.find((device) => gpuKey(device) === selectedGpuKey) ?? null);
                if (selectedGpuKey !== null && submissionDevice === null) {
                    setSubmitError('The selected GPU is no longer available on this trainer. Choose another GPU.');
                    return;
                }
            }

            const commonPayload = {
                dataset_id,
                project_id: projectId,
                model_name: name,
                policy: selectedPolicy,
                max_epochs: limitUnit === 'epochs' ? activeLimit : null,
                max_steps: limitUnit === 'steps' ? activeLimit : null,
                batch_size: batchSize,
                num_workers: numWorkers === 'auto' ? ('auto' as const) : Number(numWorkers),
                auto_scale_batch_size: autoScaleBatchSize,
                precision: (precision?.toString() ?? 'bf16-mixed') as SchemaJob['payload']['precision'],
                compile_model: compileModel,
                // Empty for policies without a fixed camera order,
                // which the training side reads as "keep the order it already has".
                image_key_reorder_map: hasFeatureMapping ? featureMapping.imageKeyReorderMap : {},
                // Not a camera count: it pads the slots with masked blank images, which only
                // cost memory and compute. 0 means no padding; the map above sets the order.
                num_cameras: 0,
                // With no formats on offer, there was nothing to choose from,
                // so fall back to exporting every supported
                // format rather than sending [] and exporting none.
                export_backends: exportSelection.backends.length > 0 ? exportSelection.selectedBackends : null,
                lora_enabled: isLoraRequested,
                lora_rank: loraRank,
                lora_alpha: loraAlpha,
                lora_dropout: loraDropout,
                lora_use_dora: isLoraRequested && loraUseDora,
                snapflow_enabled: isSnapflowRequested,
                snapflow_distill_epochs: limitUnit === 'epochs' ? distillLimit : null,
                snapflow_distill_steps: limitUnit === 'steps' && isSnapflowRequested ? distillLimit : null,
                augment_images: augmentImages,
                ...(isJepaSupported ? { enable_world_model: enableWorldModel } : {}),
                val_split: valSplit,
                ...(submissionDevice ? { device: { type: submissionDevice.type, index: submissionDevice.index } } : {}),
            } as const;

            // Built as an explicit per-branch literal (rather than a single object with
            // a computed `training_target`) so each branch narrows to the matching
            // member of the request discriminated union - a computed `training_target`
            // value can't be narrowed to one member by TypeScript.
            const payload: SchemaLocalTrainJobRequest | SchemaRemoteTrainJobRequest = isRemoteTarget
                ? {
                      ...commonPayload,
                      training_target: 'remote',
                      remote_trainer_id: targetRawId(selectedTarget.id),
                      ...(isModalTarget && modalGpu !== DEFAULT_MODAL_GPU
                          ? {
                                backend_options: {
                                    type: 'modal' as const,
                                    gpu: modalGpu as SchemaModalTrainingOptions['gpu'],
                                },
                            }
                          : {}),
                  }
                : { ...commonPayload, training_target: 'local' };

            const response = await trainMutation.mutateAsync({ body: payload });
            close(response as SchemaTrainJob | undefined);
        } catch (error) {
            if (isOperationalIssue(error)) {
                showIssueError(error);
                return;
            }
            setSubmitError(getApiErrorMessage(error) ?? 'The job could not be submitted. Try again.');
        } finally {
            setIsSubmitting(false);
        }
    };

    return (
        <Dialog size='L' UNSAFE_style={{ width: 'fit-content' }}>
            <Heading>
                <Flex justifyContent={'space-between'}>
                    <Text> Train model</Text>

                    <TrainingDeviceInfo
                        targetKind={selectedTarget?.kind ?? 'local'}
                        remoteHealth={remoteTrainerHealth ?? null}
                        localDevice={activeDevice}
                        remoteDevice={activeDevice}
                        isRemoteDeviceBusy={selectedGpuBusy}
                        isCheckingRemote={isCheckingRemoteTrainer}
                    />
                </Flex>
            </Heading>
            <Divider />
            <Content width={'700px'}>
                <Flex direction='column' gap='size-200' width='100%'>
                    {activeStep === 'training-parameters' && (
                        <TextField label='Name' value={name} onChange={setCustomName} isRequired width='100%' />
                    )}

                    {activeStep !== 'setup' && (
                        <TrainingSummaryNote
                            name={activeStep === 'export' ? name : undefined}
                            device={summaryDevice}
                            dataset={selectedDatasetName}
                            policy={selectedPolicyName}
                        />
                    )}

                    {submitError !== null && <InlineAlert variant='error'>{submitError}</InlineAlert>}
                    <View minHeight='size-3600'>
                        {activeStep === 'setup' && !configurationReady && configurationFailed && (
                            <InlineAlert variant='error'>
                                Could not load this policy&apos;s training defaults.{' '}
                                <Button variant='secondary' onPress={() => void refetchConfiguration()}>
                                    Retry
                                </Button>
                            </InlineAlert>
                        )}
                        {activeStep === 'setup' && (
                            <SetupStep
                                datasets={datasets}
                                selectedDataset={selectedDataset}
                                onSelectedDatasetChange={setSelectedDataset}
                                trainingTargetOptions={trainingTargetOptions}
                                targetId={targetId}
                                onTargetIdChange={(value) => {
                                    setTargetId(value);
                                    setSelectedGpuKey(null);
                                    setSelectedModalGpu(null);
                                }}
                                trainingDevices={trainingDevices}
                                busyGpuKeys={isRemoteTarget ? busyGpuKeys : undefined}
                                selectedGpuKey={selectedGpuKey}
                                onSelectedGpuKeyChange={setSelectedGpuKey}
                                selectedGpuUnavailable={selectedGpuUnavailable}
                                remoteUnavailable={remoteUnavailable}
                                selectedPolicy={selectedPolicy}
                                availablePolicies={availablePolicies}
                                policiesUnavailable={policiesUnavailable}
                                isLoadingPolicies={isLoadingPolicies}
                                onSelectedPolicyChange={(policy) => {
                                    if (policy !== selectedPolicy) {
                                        setAppliedPolicy(null);
                                        setSelectedPolicy(policy);
                                    }
                                }}
                                isModalTarget={isModalTarget}
                                policyAccessBackend={targetConnectionMode ?? 'local'}
                                modalGpu={modalGpu}
                                onModalGpuChange={setSelectedModalGpu}
                                activeDevice={activeDevice}
                            />
                        )}

                        {activeStep === 'feature-mapping' && (
                            <FeatureMappingStep policyName={selectedPolicyName} mapping={featureMapping} />
                        )}

                        {activeStep === 'training-parameters' && (
                            <TrainingParameters
                                help={policyConfiguration?.help}
                                budget={{ unit: limitUnit, teacherCount: activeLimit, distillCount: distillLimit }}
                                onLimitUnitChange={setLimitUnit}
                                onTeacherCountChange={limitUnit === 'epochs' ? setMaxEpochs : setMaxSteps}
                                onDistillCountChange={
                                    limitUnit === 'epochs' ? setSnapflowDistillEpochs : setSnapflowDistillSteps
                                }
                                batchSize={batchSize}
                                estimatedTrainingCount={estimatedTrainingCount}
                                onBatchSizeChange={setBatchSize}
                                numWorkers={numWorkers}
                                onNumWorkersChange={setNumWorkers}
                                autoScaleBatchSize={autoScaleBatchSize}
                                onAutoScaleBatchSizeChange={setAutoScaleBatchSize}
                                precision={precision}
                                onPrecisionChange={(value) => {
                                    setPrecisionTouched(true);
                                    setPrecision(value);
                                }}
                                compileModel={compileModel}
                                onCompileModelChange={setCompileModel}
                                augmentImages={augmentImages}
                                onAugmentImagesChange={setAugmentImages}
                                isAutoScaleBatchDisabled={deviceType !== 'cuda'}
                                deviceType={deviceType}
                                recommendedPrecision={policyConfiguration?.defaults.precision}
                                isJepaSupported={isJepaSupported}
                                enableWorldModel={enableWorldModel}
                                onEnableWorldModelChange={setEnableWorldModel}
                                isLoraSupported={isLoraSupported}
                                loraEnabled={loraEnabled}
                                onLoraEnabledChange={setLoraEnabled}
                                loraRank={loraRank}
                                onLoraRankChange={setLoraRank}
                                loraAlpha={loraAlpha}
                                onLoraAlphaChange={setLoraAlpha}
                                loraDropout={loraDropout}
                                onLoraDropoutChange={setLoraDropout}
                                loraUseDora={loraUseDora}
                                onLoraUseDoraChange={setLoraUseDora}
                                isSnapflowSupported={isSnapflowSupported}
                                snapflowEnabled={snapflowEnabled}
                                onSnapflowEnabledChange={setSnapflowEnabled}
                            />
                        )}

                        {activeStep === 'training-parameters' &&
                            baseModel !== undefined &&
                            selectedPolicy === 'vla_jepa' && (
                                <Text>
                                    Continuing training keeps the JEPA or action-only mode saved in the checkpoint.
                                </Text>
                            )}

                        {activeStep === 'export' && (
                            <ExportStep policyName={selectedPolicyName} selection={exportSelection} />
                        )}
                    </View>
                </Flex>
            </Content>
            <ButtonGroup>
                <Button variant='secondary' onPress={() => close(undefined)} isDisabled={isSubmitting}>
                    Cancel
                </Button>
                <Button
                    variant='secondary'
                    onPress={() => goToStep(-1)}
                    isDisabled={currentStepIndex === 0 || isSubmitting}
                >
                    Back
                </Button>
                {isLastStep ? (
                    <Button
                        variant='accent'
                        onPress={save}
                        isPending={isSubmitting}
                        isDisabled={isStepBlocked || isSubmitting}
                    >
                        Train
                    </Button>
                ) : (
                    <Button variant='accent' onPress={() => goToStep(1)} isDisabled={isStepBlocked}>
                        Next
                    </Button>
                )}
            </ButtonGroup>
        </Dialog>
    );
};
