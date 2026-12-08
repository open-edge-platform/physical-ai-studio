import { Flex, StatusLight } from '@geti-ui/ui';

import { SchemaDeviceInfo, SchemaRemoteTrainerHealth } from '../../../api/openapi-spec';
import { formatBytes } from './policies';
import { TrainingTargetKind } from './train-model-dialog';

interface TrainingDeviceInfoProps {
    targetKind: TrainingTargetKind;
    remoteHealth: SchemaRemoteTrainerHealth | null;
    localDevice: SchemaDeviceInfo | null;
    remoteDevice: SchemaDeviceInfo | null;
    /** How many such devices the job trains on together (all or chosen GPUs). */
    deviceCount?: number;
    /** Whether those devices are all the same model; the device prop is then the one with the least memory. */
    areDevicesAlike?: boolean;
    isRemoteDeviceBusy: boolean;
    isCheckingRemote: boolean;
}

const formatDeviceLabel = (device: SchemaDeviceInfo, deviceCount: number, areDevicesAlike: boolean) => {
    if (deviceCount > 1 && !areDevicesAlike) {
        // A mixed set trains at the pace, and within the memory, of its weakest GPU.
        return `${deviceCount} mixed GPUs${device.memory ? `, smallest ${formatBytes(device.memory)} VRAM` : ''}`;
    }
    if (deviceCount > 1) {
        return `${deviceCount} × ${device.name}${device.memory ? `, ${formatBytes(device.memory)} VRAM each` : ''}`;
    }
    return `${device.type.toUpperCase()} ${device.index} — ${device.name}, ${formatBytes(device.memory!)} VRAM`;
};

export const TrainingDeviceInfo = ({
    targetKind,
    remoteHealth,
    localDevice,
    remoteDevice,
    deviceCount = 1,
    areDevicesAlike = true,
    isRemoteDeviceBusy,
    isCheckingRemote,
}: TrainingDeviceInfoProps) => {
    return (
        <Flex UNSAFE_style={{ textAlign: 'right' }} direction='column' gap='size-75'>
            {targetKind === 'trainer' ? (
                remoteHealth?.status === 'unreachable' ? (
                    <StatusLight variant='negative'>Remote trainer unavailable</StatusLight>
                ) : remoteHealth?.status === 'starting' ? (
                    <StatusLight variant='neutral'>Starting trainer container…</StatusLight>
                ) : remoteDevice ? (
                    <StatusLight variant={isRemoteDeviceBusy ? 'yellow' : 'positive'}>
                        {formatDeviceLabel(remoteDevice, deviceCount, areDevicesAlike)}
                    </StatusLight>
                ) : isCheckingRemote && remoteHealth === null ? (
                    <StatusLight variant='neutral'>Checking remote trainer…</StatusLight>
                ) : (
                    <StatusLight variant='neutral'>Remote trainer selected</StatusLight>
                )
            ) : localDevice ? (
                <StatusLight variant='positive'>
                    {formatDeviceLabel(localDevice, deviceCount, areDevicesAlike)}
                </StatusLight>
            ) : (
                <StatusLight variant='neutral'>CPU only (no GPU detected)</StatusLight>
            )}
        </Flex>
    );
};
