import { Link, View } from '@geti-ui/ui';

import { InlineAlert } from './inline-alert';

import classes from './setup-wizard.module.css';

export const SerialPermissionError = ({ port }: { port: string | null }) => {
    const portDisplay = port?.trim() || '/dev/ttyACM0';

    return (
        <>
            <InlineAlert variant='error'>
                <strong>Permission Denied</strong>
                <br />
                The application does not have permission to access the robot&apos;s USB port.
            </InlineAlert>
            <InlineAlert variant='info'>
                <strong>How to fix (on the computer running the backend):</strong>
                <br />
                <strong>Recommended</strong>: Add the backend user to the <code>dialout</code> group for permanent
                access. If you run the backend as your current user:
                <View backgroundColor='gray-200' marginY='size-100' padding='size-100' borderRadius='small'>
                    <pre className={classes.codeBlock}>sudo usermod -aG dialout $USER</pre>
                </View>
                Log out and log back in, then restart the backend. For a service or container, grant access to the user
                running that process instead.
                <br />
                <strong>Temporary workaround</strong>: Grant access to this port (resets when the device is
                reconnected). This allows all local users to read and write the device:
                <View backgroundColor='gray-200' marginY='size-100' padding='size-100' borderRadius='small'>
                    <pre className={classes.codeBlock}>sudo chmod 666 {portDisplay}</pre>
                </View>
                {!port?.trim() && (
                    <>
                        Replace <code>/dev/ttyACM0</code> with your robot&apos;s actual USB port.
                        <br />
                    </>
                )}
                See the{' '}
                <Link href='https://huggingface.co/docs/lerobot/so101' target='_blank' rel='noopener noreferrer'>
                    LeRobot SO101 docs
                </Link>{' '}
                for more details. After granting access, try again.
            </InlineAlert>
        </>
    );
};
