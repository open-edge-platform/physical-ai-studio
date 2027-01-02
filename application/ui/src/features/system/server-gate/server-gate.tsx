import { ReactNode } from 'react';

import { Button, Content, Flex, Heading, IllustratedMessage, Loading, Text, View } from '@geti-ui/ui';
import { useSpinDelay } from 'spin-delay';

import { useServerAvailability } from './use-server-availability';

const GATE_DELAY_MS = 200;
const GATE_MIN_DURATION_MS = 500;

type ServerStartupPhase = 'checking' | 'unreachable' | 'unexpected';

const getStartupCopy = (phase: ServerStartupPhase) => {
    if (phase === 'checking') {
        return {
            heading: 'Connecting to the server…',
            body: 'Waiting for Physical AI Studio to become available.',
            canRetry: false,
        };
    }
    if (phase === 'unexpected') {
        return {
            heading: 'Unexpected response from the server',
            body: 'Something else may be answering on this address. Check that the UI points at the Studio backend.',
            canRetry: true,
        };
    }
    return {
        heading: "The server isn't responding",
        body: 'Check that the backend is running and its terminal has no errors, then select Check again.',
        canRetry: true,
    };
};

const ServerStartupScreen = ({ phase, onRetry }: { phase: ServerStartupPhase; onRetry: () => void }) => {
    const copy = getStartupCopy(phase);

    return (
        <View height='100%' flex='1' UNSAFE_style={{ minHeight: '100vh' }}>
            <IllustratedMessage>
                {!copy.canRetry ? <Loading variant='intel' mode='inline' size='L' marginY='size-200' /> : null}
                <Heading>{copy.heading}</Heading>
                <Content>
                    <Flex direction='column' alignItems='center' gap='size-150'>
                        <Text>{copy.body}</Text>
                        {copy.canRetry ? (
                            <Button variant='accent' onPress={onRetry}>
                                Check again
                            </Button>
                        ) : null}
                    </Flex>
                </Content>
            </IllustratedMessage>
        </View>
    );
};

/**
 * Wait for the backend before mounting routes, loaders, and data queries so a
 * cold start is handled here instead of surfacing as a route error page.
 */
export const ServerGate = ({ children }: { children: ReactNode }) => {
    const { phase, retry } = useServerAvailability();
    const isReady = phase === 'ready';
    const showGate = useSpinDelay(!isReady, {
        delay: GATE_DELAY_MS,
        minDuration: GATE_MIN_DURATION_MS,
        ssr: false,
    });

    if (isReady) {
        return children;
    }

    if (!showGate) {
        return null;
    }

    return <ServerStartupScreen phase={phase} onRetry={retry} />;
};
