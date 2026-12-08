import { Flex, StatusLight } from '@geti-ui/ui';

import { SchemaDeviceInfo, SchemaRemoteTrainerHealth } from '../../../api/openapi-spec';
import { formatBytes } from './policies';
import { TrainingTargetKind } from './train-model-dialog';

interface TrainingDeviceInfoProps {
    targetKind: TrainingTargetKind;
    remoteHealth: SchemaRemoteTrainerHealth | null;
    localDevice: SchemaDeviceInfo | null;
    remoteDevice: SchemaDeviceInfo | null;
    /** How many such devices the job trains on together (all or chosen GPUs of the trainer). */
    remoteDeviceCount?: number;
    /** Whether those devices are all the same model; `remoteDevice` is then the one with the least memory. */
    areRemoteDevicesAlike?: boolean;
    isRemoteDeviceBusy: boolean;
    isCheckingRemote: boolean;
}

export const TrainingDeviceInfo = ({
    targetKind,
    remoteHealth,
    localDevice,
    remoteDevice,
    remoteDeviceCount = 1,
    areRemoteDevicesAlike = true,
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
                        {remoteDeviceCount > 1 && !areRemoteDevicesAlike ? (
                            // A mixed set trains at the pace, and within the memory, of its weakest GPU.
                            <>
                                {remoteDeviceCount} mixed GPUs
                                {remoteDevice.memory ? `, smallest ${formatBytes(remoteDevice.memory)} VRAM` : ''}
                            </>
                        ) : remoteDeviceCount > 1 ? (
                            <>
                                {remoteDeviceCount} × {remoteDevice.name}
                                {remoteDevice.memory ? `, ${formatBytes(remoteDevice.memory)} VRAM each` : ''}
                            </>
                        ) : (
                            <>
                                {remoteDevice.type.toUpperCase()} {remoteDevice.index} — {remoteDevice.name},{' '}
                                {formatBytes(remoteDevice.memory!)} VRAM
                            </>
                        )}
                    </StatusLight>
                ) : isCheckingRemote && remoteHealth === null ? (
                    <StatusLight variant='neutral'>Checking remote trainer…</StatusLight>
                ) : (
                    <StatusLight variant='neutral'>Remote trainer selected</StatusLight>
                )
            ) : localDevice ? (
                <StatusLight variant='positive'>
                    {localDevice.type.toUpperCase()} {localDevice.index} — {localDevice.name},{' '}
                    {formatBytes(localDevice.memory!)} VRAM
                </StatusLight>
            ) : (
                <StatusLight variant='neutral'>CPU only (no GPU detected)</StatusLight>
            )}
        </Flex>
    );
};
