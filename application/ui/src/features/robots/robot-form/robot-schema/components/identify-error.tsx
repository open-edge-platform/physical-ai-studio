import { getApiErrorMessage, isSerialPermissionDeniedError } from '../../../../../api/errors';
import { InlineAlert } from '../../../setup-wizard/shared/inline-alert';
import { SerialPermissionError } from '../../../setup-wizard/shared/serial-permission-error';

export const IdentifyError = ({ error, port = null }: { error: unknown; port?: string | null }) => {
    if (isSerialPermissionDeniedError(error)) {
        return <SerialPermissionError port={port} />;
    }

    return (
        <InlineAlert variant='error'>
            <strong>Identify Failed</strong>:{' '}
            {getApiErrorMessage(error) ??
                'The robot could not be identified. Make sure it is powered on and not already in use, then try again.'}
        </InlineAlert>
    );
};
