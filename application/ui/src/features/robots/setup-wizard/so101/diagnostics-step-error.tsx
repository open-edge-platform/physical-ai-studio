import { Button, Flex } from '@geti-ui/ui';
import { useNavigate } from 'react-router';

import { InlineAlert } from '../shared/inline-alert';
import { SerialPermissionError } from '../shared/serial-permission-error';

const DeviceNotFoundError = ({ error }: { error: string }) => (
    <>
        <InlineAlert variant='error'>
            <strong>Device Not Found:</strong> {error}
        </InlineAlert>
        <InlineAlert variant='info'>
            <strong>Troubleshooting steps:</strong>
            <br />
            1. Check that the USB cable is firmly connected to both the robot controller and your computer.
            <br />
            2. Try a different USB port or cable.
            <br />
            3. Verify the robot&apos;s controller board has power (LED should be on).
            <br />
            4. Go back to robot discovery and re-scan for connected devices.
        </InlineAlert>
    </>
);

const ConnectionClosedError = () => (
    <InlineAlert variant='error'>
        <strong>Connection Lost:</strong> The connection to the robot was closed unexpectedly. This may indicate the USB
        cable was disconnected or the robot lost power. Please go back and try again.
    </InlineAlert>
);

const DefaultConnectionError = ({ error }: { error: string }) => (
    <InlineAlert variant='error'>
        <strong>Connection Error:</strong> {error}
    </InlineAlert>
);

interface DiagnosticsErrorProps {
    error: string;
    errorCode: string | null;
    port: string | null;
}

export const DiagnosticsError = ({ error, errorCode, port }: DiagnosticsErrorProps) => {
    const navigate = useNavigate();

    const errorContent = (() => {
        switch (errorCode) {
            case 'permission_denied':
                return <SerialPermissionError port={port} />;
            case 'device_not_found':
                return <DeviceNotFoundError error={error} />;
            case 'connection_closed':
                return <ConnectionClosedError />;
            default:
                return <DefaultConnectionError error={error} />;
        }
    })();

    return (
        <Flex direction='column' gap='size-200'>
            {errorContent}

            <Flex gap='size-200'>
                <Button variant='secondary' onPress={() => navigate(-1)}>
                    Back
                </Button>
            </Flex>
        </Flex>
    );
};
