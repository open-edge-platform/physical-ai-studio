import { Flex, StatusLight } from '@geti-ui/ui';

import { SchemaDeviceInfo, SchemaRemoteTrainerHealth } from '../../../api/openapi-spec';
import { formatBytes } from './policies';
import { TrainingTargetKind } from './use-training-target';

interface TrainingDeviceInfoProps {
    targetKind: TrainingTargetKind;
    remoteHealth: SchemaRemoteTrainerHealth | null;
    device: SchemaDeviceInfo | null;
    isRemoteDeviceBusy: boolean;
    isCheckingRemote: boolean;
}

export const TrainingDeviceInfo = ({
    targetKind,
    remoteHealth,
    device,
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
                ) : device ? (
                    <StatusLight variant={isRemoteDeviceBusy ? 'yellow' : 'positive'}>
                        {device.type.toUpperCase()} {device.index} — {device.name}, {formatBytes(device.memory!)} VRAM
                    </StatusLight>
                ) : isCheckingRemote && remoteHealth === null ? (
                    <StatusLight variant='neutral'>Checking remote trainer…</StatusLight>
                ) : (
                    <StatusLight variant='neutral'>Remote trainer selected</StatusLight>
                )
            ) : device ? (
                <StatusLight variant='positive'>
                    {device.type.toUpperCase()} {device.index} — {device.name}, {formatBytes(device.memory!)} VRAM
                </StatusLight>
            ) : (
                <StatusLight variant='neutral'>CPU only (no GPU detected)</StatusLight>
            )}
        </Flex>
    );
};
