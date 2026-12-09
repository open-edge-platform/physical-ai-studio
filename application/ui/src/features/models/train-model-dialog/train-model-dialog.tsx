import { useEffect, useMemo, useState } from 'react';

import { Button, ButtonGroup, Content, Dialog, Divider, Flex, Heading, Key, Text, TextField, View } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { getApiErrorMessage } from '../../../api/errors';
import {
    SchemaDeviceInfo,
    SchemaTrainJob as SchemaJob,
    SchemaModalTrainingOptions,
    SchemaModel,
} from '../../../api/openapi-spec';
import { isOperationalIssue, issueToasts, showIssueError } from '../../../components/notification/issue-toasts';
import { useProject } from '../../projects/use-project';
import { InlineAlert } from '../../robots/setup-wizard/shared/inline-alert';
import { getDisplayHealth, healthLabel, healthVariant } from '../../training-targets/remote-trainer-health-utils';
import { useRemoteTrainersHealth } from '../../training-targets/training-targets-table/use-remote-trainers-health';
import { useRemoteTrainerHealth } from '../../training-targets/use-remote-trainer-health';
import { supportsMultiGpu } from '../shared/multi-gpu';
import { supportsLora } from '../shared/peft';
import { supportsSnapflow } from '../shared/snapflow';
import { ExportStep } from './export-step';
import { FeatureMappingStep } from './feature-mapping-step';
import { gpuKey, GpuSelection, LOCAL_MULTI_GPU_CAPABILITIES, resolveGpuSelection } from './gpu-selection';
import { formatBytes } from './policies';
import { DEFAULT_MODAL_GPU, SetupStep } from './setup-step';
import { TrainingDeviceInfo } from './training-device-info';
import { MIN_EPOCHS_FOR_SNAPFLOW, TrainingParameters } from './training-parameters';
import { getEstimatedTrainingSteps, TRAINING_VAL_SPLIT } from './training-steps';
import { TrainingSummaryNote } from './training-summary-note';
import { useExportBackends } from './use-export-backends';
import { useFeatureMapping } from './use-feature-mapping';
import { pickBestDevice, useTrainingDevices } from './use-training-devices';
import { getWizardSteps, WizardStep } from './wizard-steps';

export type SchemaTrainJob = Omit<SchemaJob, 'payload'> & {
    payload: SchemaJob['payload'];
};

interface TrainModelDialogProps {
    baseModel?: SchemaModel;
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

/** Mirrors `_DEFAULT_SNAPFLOW_DISTILL_EPOCHS` in the backend payload schema. */
const DEFAULT_SNAPFLOW_DISTILL_EPOCHS = 3;

/** Strip the `trainer:` prefix off a training-target option id. */
const targetRawId = (id: string): string => id.split(':', 2)[1] ?? id;

const formatSummaryDevice = (target: string, device: SchemaDeviceInfo | null, modalGpu?: Key): string => {
    if (modalGpu === DEFAULT_MODAL_GPU) return `${target} — Deployment default GPU`;
    if (modalGpu !== undefined) return `${target} — NVIDIA ${modalGpu}`;
    if (!device) return target;
    const memory = device.memory ? `, ${formatBytes(device.memory)}` : '';
    return `${target} — ${device.type.toUpperCase()} ${device.index} — ${device.name}${memory}`;
};

const devicePayloadForSelection = (
    selection: GpuSelection | null
): { device: NonNullable<SchemaJob['payload']['device']> } | Record<string, never> => {
    if (selection?.kind === 'all') {
        return { device: { type: 'cuda' as const, index: null, all_devices: true } };
    }
    if (selection?.kind === 'indices') {
        return {
            device: {
                type: 'cuda' as const,
                index: null,
                all_devices: false,
                indices: selection.devices
                    .flatMap((device) => (typeof device.index === 'number' ? [device.index] : []))
                    .sort((a, b) => a - b),
            },
        };
    }
    if (selection?.kind === 'single') {
        return {
            device: {
                type: selection.devices[0].type,
                index: selection.devices[0].index,
                all_devices: false,
            },
        };
    }
    return {};
};
export const TrainModelDialog = ({ baseModel, close, defaultMaxEpochs = 5 }: TrainModelDialogProps) => {
    const { devices: localDevices } = useTrainingDevices();
    const bestDevice = pickBestDevice(localDevices);
    const { data: remoteTrainers = [] } = $api.useQuery('get', '/api/remote-trainers');
    const { data: jobs = [] } = $api.useQuery('get', '/api/jobs');
    // Trainer memory telemetry also sees jobs from other Studio installations.
    const busyGpuKeysFor = (trainerId: string, devices: SchemaDeviceInfo[]) =>
        new Set([
            ...devices.filter((device) => device.busy).map(gpuKey),
            ...jobs.flatMap((job) =>
                job.type === 'training' &&
                job.status === 'running' &&
                job.payload.training_target === 'remote' &&
                job.payload.remote_trainer_id === trainerId
                    ? job.payload.device?.all_devices
                        ? devices.map(gpuKey)
                        : job.payload.device?.indices
                          ? job.payload.device.indices.map((index) => `${job.payload.device?.type}:${index}`)
                          : [`${job.payload.device?.type ?? devices[0]?.type}:${job.payload.device?.index ?? 0}`]
                    : []
            ),
        ]);
    const isRetraining = baseModel !== undefined;
    // Continuing an existing model needs its checkpoint, which only this machine
    // has: the trainer protocol can receive a dataset but not a base checkpoint.
    // So a resumed run offers local training only.
    const canTrainRemotely = !isRetraining;
    const remoteTrainerHealthById = useRemoteTrainersHealth(canTrainRemotely ? remoteTrainers.map((t) => t.id) : []);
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
        ...(canTrainRemotely
            ? remoteTrainers.map((remoteTrainer) => {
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
                          healthy && isTraining && freeCount === 0
                              ? 'yellow'
                              : healthVariant(displayHealth, isChecking),
                      statusLabel:
                          healthy && devices.length > 1
                              ? `${freeCount}/${devices.length} GPUs free`
                              : isTraining && healthy
                                ? 'Training in progress'
                                : healthLabel(displayHealth, isChecking),
                  };
              })
            : []),
    ];

    const extraPayload = baseModel ? { base_model_id: baseModel.id! } : undefined;

    const [currentStep, setCurrentStep] = useState<WizardStep>('setup');
    const [selectedPolicy, setSelectedPolicy] = useState<string>(baseModel?.policy ?? 'act');
    const [customName, setCustomName] = useState<string | undefined>(baseModel?.name);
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

    const defaultDatasetId = baseModel?.dataset_id ?? (datasets.length === 1 ? datasets[0].id : null) ?? null;
    const [selectedDataset, setSelectedDataset] = useState<Key | null>(defaultDatasetId);
    const { data: selectedDatasetEpisodes } = $api.useQuery(
        'get',
        '/api/dataset/{dataset_id}/episodes',
        { params: { path: { dataset_id: selectedDataset?.toString() ?? '' } } },
        { enabled: selectedDataset !== null }
    );
    const [maxEpochs, setMaxEpochs] = useState<number>(defaultMaxEpochs);
    const [batchSize, setBatchSize] = useState<number>(8);
    const [numWorkers, setNumWorkers] = useState<Key | null>('auto');
    const [autoScaleBatchSize, setAutoScaleBatchSize] = useState<boolean>(false);
    const [precision, setPrecision] = useState<Key | null>(bestDevice?.type === 'cuda' ? 'bf16-mixed' : '32-true');
    const [compileModel, setCompileModel] = useState<boolean>(false);
    const [loraEnabled, setLoraEnabled] = useState<boolean>(false);
    const [loraRank, setLoraRank] = useState<number>(32);
    const [loraAlpha, setLoraAlpha] = useState<number | null>(null);
    const [loraDropout, setLoraDropout] = useState<number>(0.05);
    const [loraUseDora, setLoraUseDora] = useState<boolean>(false);
    const [snapflowEnabled, setSnapflowEnabled] = useState<boolean>(false);
    const [snapflowDistillEpochs, setSnapflowDistillEpochs] = useState<number>(DEFAULT_SNAPFLOW_DISTILL_EPOCHS);
    const [augmentImages, setAugmentImages] = useState<boolean>(false);
    const [selectedLocalGpuKey, setSelectedLocalGpuKey] = useState<Key | null>(null);
    /** The remote GPUs ticked by the user; `null` until they tick one, which means the first free GPU. */
    const [selectedGpuKeys, setSelectedGpuKeys] = useState<string[] | null>(null);
    /** Train on every CUDA GPU that is free when the job is submitted. */
    const [autoSelectGpus, setAutoSelectGpus] = useState<boolean>(false);
    // A Modal health check does not allocate or report GPUs; select one for the job.
    const [selectedModalGpu, setSelectedModalGpu] = useState<Key | null>(null);
    const modalGpu = selectedModalGpu ?? DEFAULT_MODAL_GPU;
    const selectedTarget = trainingTargetOptions.find((option) => option.id === targetId) ?? null;
    const isRemoteTarget = selectedTarget?.kind === 'trainer';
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
    const localTrainingDevices = localDevices.filter((device) => device.type === 'cuda' || device.type === 'xpu');
    const localCudaDevices = localTrainingDevices.filter((device) => device.type === 'cuda');
    const remoteCapabilities = remoteTrainerHealth?.capabilities ?? [];
    const remoteCudaDevices = remoteDevices.filter((device) => device.type === 'cuda');
    const canSelectRemoteGpus = isRemoteTarget && !isOnDemandTarget;
    const policySupportsMultiGpu = supportsMultiGpu(selectedPolicy);
    // Local multi-GPU training uses the same checklist on hosts with 2+ CUDA GPUs,
    // excluding retraining (until DDP resume is verified) and unverified policies.
    const canSelectLocalMultiGpu =
        !isRemoteTarget &&
        !isRetraining &&
        policySupportsMultiGpu &&
        (localCudaDevices.length > 1 || selectedGpuKeys !== null);
    const canSelectChecklistGpus = canSelectRemoteGpus || canSelectLocalMultiGpu;
    const checklistDevices = canSelectRemoteGpus ? remoteDevices : canSelectLocalMultiGpu ? localTrainingDevices : [];
    const checklistBusyGpuKeys = canSelectRemoteGpus ? busyGpuKeys : new Set<string>();
    const checklistCapabilities = canSelectRemoteGpus ? remoteCapabilities : LOCAL_MULTI_GPU_CAPABILITIES;
    // Picking "every free GPU" lands on an arbitrary set of them, so it needs a
    // policy verified under DDP and a trainer image that supports `device_indices`.
    const canAutoSelectGpus =
        canSelectRemoteGpus &&
        policySupportsMultiGpu &&
        remoteCapabilities.includes('device_indices') &&
        remoteCudaDevices.length > 1;
    const isAutoSelectingGpus = autoSelectGpus && canAutoSelectGpus;
    // The GPUs a checklist-backed job would train on. Training on several GPUs is
    // opt-in: remote jobs default to the first free GPU (or first GPU when all are
    // busy), while local jobs keep their highest-VRAM default.
    const gpuKeysFor = (devices: SchemaDeviceInfo[], busyKeys: Set<string>, preferBest = false): string[] => {
        if (isAutoSelectingGpus) {
            return devices.filter((device) => device.type === 'cuda' && !busyKeys.has(gpuKey(device))).map(gpuKey);
        }
        if (selectedGpuKeys !== null) {
            return selectedGpuKeys;
        }
        const preferred = preferBest
            ? (pickBestDevice(devices) ?? devices[0])
            : (devices.find((device) => !busyKeys.has(gpuKey(device))) ?? devices[0]);
        return preferred ? [gpuKey(preferred)] : [];
    };
    // `null` leaves the device to the trainer (it reports none, or the user hasn't chosen).
    const gpuSelectionFor = (
        devices: SchemaDeviceInfo[],
        busyKeys: Set<string>,
        capabilities: readonly string[],
        preferBest = false
    ): GpuSelection | null => {
        const keys = gpuKeysFor(devices, busyKeys, preferBest);
        if (isAutoSelectingGpus && keys.length === 0) {
            return {
                kind: 'invalid',
                devices: [],
                message: 'Every GPU is busy right now. Untick auto-select to queue the job on chosen GPUs.',
            };
        }
        if (keys.length === 0 && selectedGpuKeys === null) {
            return null;
        }
        return resolveGpuSelection(keys, devices, capabilities, policySupportsMultiGpu);
    };
    const shownGpuKeys = canSelectChecklistGpus
        ? gpuKeysFor(checklistDevices, checklistBusyGpuKeys, canSelectLocalMultiGpu)
        : [];
    const gpuSelection = canSelectChecklistGpus
        ? gpuSelectionFor(checklistDevices, checklistBusyGpuKeys, checklistCapabilities, canSelectLocalMultiGpu)
        : null;
    const gpuSelectionError = gpuSelection?.kind === 'invalid' ? gpuSelection.message : null;
    const isAllGpus = gpuSelection?.kind === 'all';
    const isChosenGpus = gpuSelection?.kind === 'indices';
    const isMultiGpu = isAllGpus || isChosenGpus;
    // Training on several GPUs (or auto-selecting all free GPUs, which may resolve to
    // several at submit time) is not verified with LoRA, SnapFlow or compilation, so
    // those options are withdrawn while it is selected (see `supportsMultiGpu`).
    const isDdpSelection = isMultiGpu || isAutoSelectingGpus;
    const isLoraSupported = supportsLora(selectedPolicy) && !isDdpSelection;
    const isLoraRequested = isLoraSupported && loraEnabled;
    const isSnapflowSupported = supportsSnapflow(selectedPolicy) && !isDdpSelection;
    const isCompileModelRequested = compileModel && !isDdpSelection;
    // snapflow_distill_epochs is additive on top of max_epochs (the teacher phase
    // always runs the full max_epochs before distillation extends the run), so it
    // needs no clamp against max_epochs.
    const isSnapflowRequested = isSnapflowSupported && snapflowEnabled && maxEpochs >= MIN_EPOCHS_FOR_SNAPFLOW;
    const trainingDeviceCount = isMultiGpu ? gpuSelection.devices.length : 1;
    const selectedChecklistDevices = gpuSelection?.devices ?? [];
    // With several GPUs selected, the one with the least memory stands in for "the
    // device" wherever a single one is described (precision, memory hints): every
    // GPU holds a full copy of the model, so the smallest one decides what fits.
    const smallestSelectedDevice = selectedChecklistDevices.reduce<SchemaDeviceInfo | null>(
        (smallest, device) =>
            smallest === null || (device.memory ?? Infinity) < (smallest.memory ?? Infinity) ? device : smallest,
        null
    );
    const areSelectedGpusAlike =
        new Set(selectedChecklistDevices.map((device) => `${device.name}|${device.memory}`)).size <= 1;
    const selectedChecklistDevice = isMultiGpu ? smallestSelectedDevice : (selectedChecklistDevices[0] ?? null);
    // Local jobs keep the highest-VRAM default.
    const defaultLocalDevice = bestDevice ?? localTrainingDevices[0] ?? null;
    const activeDevice = canSelectChecklistGpus
        ? selectedChecklistDevice
        : isRemoteTarget
          ? null
          : selectedLocalGpuKey === null
            ? defaultLocalDevice
            : (localTrainingDevices.find((device) => gpuKey(device) === selectedLocalGpuKey) ?? null);
    const selectedLocalGpuUnavailable =
        !isRemoteTarget && !canSelectLocalMultiGpu && selectedLocalGpuKey !== null && activeDevice === null;
    const selectedGpuBusy =
        isRemoteTarget && selectedChecklistDevices.some((device) => busyGpuKeys.has(gpuKey(device)));
    // Batch size applies per GPU, so each step covers one batch per training GPU.
    // Left to the React Compiler to memoize: the GPU selection it depends on is
    // derived from state through closures a manual dependency list can't vouch for.
    const trainingSteps =
        selectedDatasetEpisodes === undefined
            ? undefined
            : getEstimatedTrainingSteps(
                  selectedDatasetEpisodes.map(({ length }) => length),
                  batchSize * trainingDeviceCount,
                  maxEpochs + (isSnapflowRequested ? snapflowDistillEpochs : 0)
              );
    const deviceType = isModalTarget ? 'cuda' : activeDevice?.type;
    // Auto batch size is CUDA-only, and Lightning cannot tune the batch size of a distributed run.
    const isAutoScaleBatchDisabled = deviceType !== 'cuda' || isDdpSelection;
    const effectiveAutoScaleBatchSize = autoScaleBatchSize && !isAutoScaleBatchDisabled;

    useEffect(() => {
        setPrecision(deviceType === 'cuda' ? 'bf16-mixed' : '32-true');
    }, [deviceType]);

    // Cameras are mapped onto the policy's fixed camera slots; the mapping lives
    // here so the step can be left and re-entered without losing it.
    const featureMapping = useFeatureMapping(selectedPolicy, selectedDataset?.toString());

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
        !selectedPolicy ||
        policiesUnavailable ||
        isLoadingPolicies ||
        !availablePolicies.some((policy) => policy.id === selectedPolicy) ||
        targetId === null ||
        remoteUnavailable ||
        gpuSelectionError !== null ||
        selectedLocalGpuUnavailable ||
        policyAccessBlocksTraining;

    // A policy without a fixed camera order has no feature-mapping step at all,
    // and neither does retraining, so the steps -- and their numbering -- follow
    // the selected policy.
    const steps = useMemo(() => getWizardSteps(selectedPolicy, isRetraining), [selectedPolicy, isRetraining]);
    const hasFeatureMapping = steps.includes('feature-mapping');
    // Switching to a policy that skips a step can leave `currentStep` behind, and
    // the setup step is the only one every policy has.
    const activeStep = steps.includes(currentStep) ? currentStep : 'setup';
    const currentStepIndex = steps.indexOf(activeStep);
    const isLastStep = currentStepIndex === steps.length - 1;

    const isStepBlocked =
        isSetupIncomplete ||
        ((activeStep === 'training-parameters' || activeStep === 'export') && !name.trim()) ||
        // Checked on every step from the mapping on, not just its own: the dataset's
        // cameras can finish loading after Next was pressed and turn the mapping invalid.
        (hasFeatureMapping && activeStep !== 'setup' && featureMapping.error !== null) ||
        (activeStep === 'export' && (exportSelection.isLoading || exportSelection.error !== null));

    // What the later steps recap: the trainer that runs the job and the device it
    // trains on, plus the dataset and policy the run is about.
    const targetLabel = selectedTarget?.label ?? 'This machine (local)';
    const summaryDevice =
        isMultiGpu && activeDevice
            ? isAllGpus
                ? !areSelectedGpusAlike
                    ? `${targetLabel} — ${trainingDeviceCount} mixed GPUs${
                          activeDevice.memory ? ` (smallest ${formatBytes(activeDevice.memory)} VRAM)` : ''
                      }`
                    : `${targetLabel} — all ${trainingDeviceCount} GPUs (${activeDevice.name}${
                          activeDevice.memory ? `, ${formatBytes(activeDevice.memory)} each` : ''
                      })`
                : !areSelectedGpusAlike
                  ? `${targetLabel} — GPUs ${gpuSelection.devices.map((device) => device.index).join(', ')} (mixed${
                        activeDevice.memory ? `, smallest ${formatBytes(activeDevice.memory)} VRAM` : ''
                    })`
                  : `${targetLabel} — GPUs ${gpuSelection.devices.map((device) => device.index).join(', ')} (${
                        activeDevice.name
                    }${activeDevice.memory ? `, ${formatBytes(activeDevice.memory)} each` : ''})`
            : formatSummaryDevice(targetLabel, activeDevice, isModalTarget ? modalGpu : undefined);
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

        if (!name.trim() || !dataset_id || !selectedPolicy || selectedTarget === null) {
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
            if (selectedLocalGpuUnavailable) {
                setSubmitError('The selected GPU is no longer available. Choose another GPU.');
                return;
            }
            let submissionSelection = gpuSelection;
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
                // Re-resolve against fresh health: GPUs, their busy state and the image's
                // capabilities may all have changed since the dialog last polled.
                const latestDevices = isOnDemandTarget ? [] : (latestHealth.devices ?? []);
                submissionSelection = isOnDemandTarget
                    ? null
                    : gpuSelectionFor(
                          latestDevices,
                          busyGpuKeysFor(targetRawId(selectedTarget.id), latestDevices),
                          latestHealth.capabilities ?? []
                      );
                if (submissionSelection?.kind === 'invalid') {
                    setSubmitError(submissionSelection.message);
                    return;
                }
            } else if (submissionSelection?.kind === 'invalid') {
                setSubmitError(submissionSelection.message);
                return;
            }

            const commonPayload = {
                dataset_id,
                project_id: projectId,
                model_name: name,
                policy: selectedPolicy,
                max_epochs: maxEpochs,
                batch_size: batchSize,
                num_workers: numWorkers === 'auto' ? ('auto' as const) : Number(numWorkers),
                auto_scale_batch_size: effectiveAutoScaleBatchSize,
                precision: (precision?.toString() ?? 'bf16-mixed') as SchemaJob['payload']['precision'],
                compile_model: isCompileModelRequested,
                // Empty without a mapping step (no fixed camera order, or retraining),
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
                snapflow_distill_epochs: snapflowDistillEpochs,
                augment_images: augmentImages,
                val_split: TRAINING_VAL_SPLIT,
                ...extraPayload,
            } as const;

            // Built as an explicit per-branch literal (rather than a single object with
            // a computed `training_target`) so each branch narrows to the matching
            // member of the `SchemaJob['payload']` discriminated union - a computed
            // `training_target` value can't be narrowed to one member by TypeScript.
            const payload: SchemaJob['payload'] = isRemoteTarget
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
                      ...devicePayloadForSelection(submissionSelection),
                  }
                : {
                      ...commonPayload,
                      training_target: 'local',
                      ...(canSelectLocalMultiGpu
                          ? devicePayloadForSelection(submissionSelection)
                          : activeDevice
                            ? {
                                  device: {
                                      type: activeDevice.type,
                                      index: activeDevice.index,
                                      all_devices: false,
                                  },
                              }
                            : {}),
                  };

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
                        deviceCount={trainingDeviceCount}
                        areDevicesAlike={!isMultiGpu || areSelectedGpusAlike}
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
                        {activeStep === 'setup' && (
                            <SetupStep
                                datasets={datasets}
                                selectedDataset={selectedDataset}
                                onSelectedDatasetChange={setSelectedDataset}
                                trainingTargetOptions={trainingTargetOptions}
                                targetId={targetId}
                                onTargetIdChange={(value) => {
                                    setTargetId(value);
                                    setSelectedLocalGpuKey(null);
                                    setSelectedGpuKeys(null);
                                    setAutoSelectGpus(false);
                                    setSelectedModalGpu(null);
                                }}
                                localTrainingDevices={isRemoteTarget ? [] : localTrainingDevices}
                                selectedLocalGpuKey={selectedLocalGpuKey}
                                onSelectedLocalGpuKeyChange={setSelectedLocalGpuKey}
                                selectedLocalGpuUnavailable={selectedLocalGpuUnavailable}
                                gpuChecklistDevices={checklistDevices}
                                busyGpuKeys={checklistBusyGpuKeys}
                                showGpuChecklist={
                                    canSelectRemoteGpus
                                        ? remoteDevices.length > 1 || selectedGpuKeys !== null
                                        : canSelectLocalMultiGpu
                                }
                                selectedGpuKeys={shownGpuKeys}
                                onSelectedGpuKeysChange={setSelectedGpuKeys}
                                canAutoSelectGpus={canAutoSelectGpus}
                                autoSelectGpus={isAutoSelectingGpus}
                                onAutoSelectGpusChange={(enabled) => {
                                    // Unticking keeps the GPUs auto-select had picked, ready to adjust.
                                    if (!enabled) {
                                        setSelectedGpuKeys(shownGpuKeys);
                                    }
                                    setAutoSelectGpus(enabled);
                                }}
                                gpuSelectionError={gpuSelectionError}
                                remoteUnavailable={remoteUnavailable}
                                selectedPolicy={selectedPolicy}
                                availablePolicies={availablePolicies}
                                policiesUnavailable={policiesUnavailable}
                                isLoadingPolicies={isLoadingPolicies}
                                onSelectedPolicyChange={(policy) => {
                                    setSelectedPolicy(policy);
                                    // Multi-GPU training is not offered for every policy; fall back to a single GPU.
                                    if (!supportsMultiGpu(policy)) {
                                        setAutoSelectGpus(false);
                                        if (!isRemoteTarget) {
                                            setSelectedLocalGpuKey(
                                                selectedGpuKeys?.length === 1 ? selectedGpuKeys[0] : null
                                            );
                                            setSelectedGpuKeys(null);
                                        } else if ((selectedGpuKeys?.length ?? 0) > 1) {
                                            setSelectedGpuKeys(null);
                                        }
                                    } else if (
                                        !isRemoteTarget &&
                                        !isRetraining &&
                                        localCudaDevices.length > 1 &&
                                        selectedLocalGpuKey !== null
                                    ) {
                                        setSelectedGpuKeys([String(selectedLocalGpuKey)]);
                                        setSelectedLocalGpuKey(null);
                                    }
                                }}
                                isPolicyDisabled={baseModel !== undefined}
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
                                maxEpochs={maxEpochs}
                                onMaxEpochsChange={setMaxEpochs}
                                batchSize={batchSize}
                                trainingSteps={trainingSteps}
                                onBatchSizeChange={setBatchSize}
                                numWorkers={numWorkers}
                                onNumWorkersChange={setNumWorkers}
                                autoScaleBatchSize={effectiveAutoScaleBatchSize}
                                onAutoScaleBatchSizeChange={setAutoScaleBatchSize}
                                precision={precision}
                                onPrecisionChange={setPrecision}
                                compileModel={isCompileModelRequested}
                                onCompileModelChange={setCompileModel}
                                isCompileModelDisabled={isDdpSelection}
                                augmentImages={augmentImages}
                                onAugmentImagesChange={setAugmentImages}
                                isAutoScaleBatchDisabled={isAutoScaleBatchDisabled}
                                deviceType={deviceType}
                                deviceCount={trainingDeviceCount}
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
                                snapflowDistillEpochs={snapflowDistillEpochs}
                                onSnapflowDistillEpochsChange={setSnapflowDistillEpochs}
                            />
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
