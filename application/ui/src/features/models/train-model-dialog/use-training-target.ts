import { useState } from 'react';

import { Key } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import {
    paths,
    SchemaDeviceInfo,
    SchemaRemoteTrainerConnectionMode,
    SchemaRemoteTrainerHealth,
} from '../../../api/openapi-spec';
import { getDisplayHealth, healthLabel, healthVariant } from '../../training-targets/remote-trainer-health-utils';
import { useRemoteTrainersHealth } from '../../training-targets/training-targets-table/use-remote-trainers-health';
import { useRemoteTrainerHealth } from '../../training-targets/use-remote-trainer-health';
import { formatBytes } from './policies';
import { pickBestDevice, useTrainingDevices } from './use-training-devices';

type ApiJob = paths['/api/jobs']['get']['responses'][200]['content']['application/json'][number];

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

export const LOCAL_TARGET_ID = 'local';
export const DEFAULT_MODAL_GPU = 'deployment-default';

/** Strip the `trainer:` prefix off a training-target option id. */
export const targetRawId = (id: string): string => id.split(':', 2)[1] ?? id;

export const gpuKey = (device: SchemaDeviceInfo): string => `${device.type}:${device.index}`;

/**
 * Compute busy GPU keys for a remote trainer from both device telemetry
 * (which also sees jobs from other Studio installations) and Studio's own running jobs.
 */
export const getBusyGpuKeys = (trainerId: string, devices: SchemaDeviceInfo[], jobs: readonly ApiJob[]): Set<string> =>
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

/**
 * Resolve the active GPU for a target: an explicit selection must still exist,
 * otherwise remote jobs default to the first free GPU and local jobs keep the highest-VRAM default.
 */
export const resolveActiveDevice = ({
    selectedGpuKey,
    devices,
    defaultDevice,
}: {
    selectedGpuKey: Key | null;
    devices: SchemaDeviceInfo[];
    defaultDevice: SchemaDeviceInfo | null;
}): SchemaDeviceInfo | null =>
    selectedGpuKey === null ? defaultDevice : (devices.find((device) => gpuKey(device) === selectedGpuKey) ?? null);

export const formatSummaryDevice = (target: string, device: SchemaDeviceInfo | null, modalGpu?: Key): string => {
    if (modalGpu === DEFAULT_MODAL_GPU) return `${target} — Deployment default GPU`;
    if (modalGpu !== undefined) return `${target} — NVIDIA ${modalGpu}`;
    if (!device) return target;
    const memory = device.memory ? `, ${formatBytes(device.memory)}` : '';
    return `${target} — ${device.type.toUpperCase()} ${device.index} — ${device.name}${memory}`;
};

export interface TrainingTargetSelection {
    trainingTargetOptions: TrainingTargetOption[];
    targetId: Key | null;
    onTargetIdChange: (value: Key | null) => void;
    selectedTarget: TrainingTargetOption | null;
    remoteTrainerId: string | undefined;
    targetConnectionMode: SchemaRemoteTrainerConnectionMode | undefined;
    isRemoteTarget: boolean;
    isModalTarget: boolean;
    isOnDemandTarget: boolean;
    trainingDevices: SchemaDeviceInfo[];
    busyGpuKeys: Set<string>;
    selectedGpuKey: Key | null;
    onSelectedGpuKeyChange: (value: Key | null) => void;
    activeDevice: SchemaDeviceInfo | null;
    deviceType: string | undefined;
    selectedGpuUnavailable: boolean;
    selectedGpuBusy: boolean;
    modalGpu: Key;
    onModalGpuChange: (value: Key | null) => void;
    remoteTrainerHealth: SchemaRemoteTrainerHealth | undefined;
    isCheckingRemoteTrainer: boolean;
    remoteUnavailable: boolean;
    checkRemoteTrainerHealth: () => Promise<SchemaRemoteTrainerHealth | null>;
    resolveRemoteSubmissionDevice: (latestHealth: SchemaRemoteTrainerHealth) => SchemaDeviceInfo | null;
    summaryDevice: string;
}

export const useTrainingTarget = (): TrainingTargetSelection => {
    const { devices: localDevices } = useTrainingDevices();
    const bestDevice = pickBestDevice(localDevices);
    const { data: remoteTrainers = [] } = $api.useQuery('get', '/api/remote-trainers');
    const { data: jobs = [] } = $api.useQuery('get', '/api/jobs');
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
            const busyKeys = getBusyGpuKeys(remoteTrainer.id, devices, jobs);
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

    const [targetId, setTargetId] = useState<Key | null>(LOCAL_TARGET_ID);
    const [selectedGpuKey, setSelectedGpuKey] = useState<Key | null>(null);
    // A Modal health check does not allocate or report GPUs; select one for the job.
    const [selectedModalGpu, setSelectedModalGpu] = useState<Key | null>(null);

    const remoteTrainerId =
        targetId === null || targetId === LOCAL_TARGET_ID ? undefined : targetRawId(String(targetId));
    const targetConnectionMode = remoteTrainers.find((trainer) => trainer.id === remoteTrainerId)?.connection_mode;
    const isModalTarget = targetConnectionMode === 'modal';
    const isOnDemandTarget = isModalTarget || targetConnectionMode === 'aws_batch';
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

    const remoteDevices = isOnDemandTarget ? [] : (remoteTrainerHealth?.devices ?? []);
    const busyGpuKeys = getBusyGpuKeys(targetRawId(selectedTarget?.id ?? ''), remoteDevices, jobs);
    const trainingDevices = isRemoteTarget
        ? remoteDevices
        : localDevices.filter((device) => device.type === 'cuda' || device.type === 'xpu');

    const defaultDevice = isRemoteTarget
        ? (remoteDevices.find((device) => !busyGpuKeys.has(gpuKey(device))) ?? remoteDevices[0] ?? null)
        : (bestDevice ?? trainingDevices[0] ?? null);

    const activeDevice = resolveActiveDevice({ selectedGpuKey, devices: trainingDevices, defaultDevice });
    const selectedGpuUnavailable = selectedGpuKey !== null && activeDevice === null;
    const selectedGpuBusy = isRemoteTarget && activeDevice !== null && busyGpuKeys.has(gpuKey(activeDevice));
    const deviceType = isModalTarget ? 'cuda' : activeDevice?.type;

    const onTargetIdChange = (value: Key | null) => {
        setTargetId(value);
        setSelectedGpuKey(null);
        setSelectedModalGpu(null);
    };

    const resolveRemoteSubmissionDevice = (latestHealth: SchemaRemoteTrainerHealth): SchemaDeviceInfo | null => {
        const latestDevices = isOnDemandTarget ? [] : (latestHealth.devices ?? []);
        const latestBusyGpuKeys = getBusyGpuKeys(targetRawId(selectedTarget?.id ?? ''), latestDevices, jobs);
        const latestDefaultDevice =
            latestDevices.find((device) => !latestBusyGpuKeys.has(gpuKey(device))) ?? latestDevices[0] ?? null;

        return resolveActiveDevice({
            selectedGpuKey,
            devices: latestDevices,
            defaultDevice: latestDefaultDevice,
        });
    };

    const targetLabel = selectedTarget?.label ?? 'This machine (local)';
    const summaryDevice = formatSummaryDevice(targetLabel, activeDevice, isModalTarget ? modalGpu : undefined);

    return {
        trainingTargetOptions,
        targetId,
        onTargetIdChange,
        selectedTarget,
        remoteTrainerId,
        targetConnectionMode,
        isRemoteTarget,
        isModalTarget,
        isOnDemandTarget,
        trainingDevices,
        busyGpuKeys,
        selectedGpuKey,
        onSelectedGpuKeyChange: setSelectedGpuKey,
        activeDevice,
        deviceType,
        selectedGpuUnavailable,
        selectedGpuBusy,
        modalGpu,
        onModalGpuChange: setSelectedModalGpu,
        remoteTrainerHealth,
        isCheckingRemoteTrainer,
        remoteUnavailable,
        checkRemoteTrainerHealth,
        resolveRemoteSubmissionDevice,
        summaryDevice,
    };
};
