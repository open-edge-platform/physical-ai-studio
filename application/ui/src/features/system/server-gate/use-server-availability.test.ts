import { createElement, ReactNode, StrictMode } from 'react';

import { rs } from '@rstest/core';
import { QueryClientProvider } from '@tanstack/react-query';
import { act, renderHook, waitFor } from '@testing-library/react';

import { createQueryClient } from '../../../query-client/query-client';
import { useServerAvailability } from './use-server-availability';

type ProbeResult = 'ready' | 'unreachable' | 'unexpected';

const createWrapper = (strict = false) => {
    const queryClient = createQueryClient();

    return ({ children }: { children: ReactNode }) => {
        const content = createElement(QueryClientProvider, { client: queryClient }, children);
        return strict ? createElement(StrictMode, null, content) : content;
    };
};

describe('useServerAvailability', () => {
    it('waits while the server is unreachable, then fails after the timeout and stops probing', async () => {
        const probe = rs.fn(async (): Promise<ProbeResult> => 'unreachable');
        const { result } = renderHook(() => useServerAvailability({ probe, timeoutMs: 100, retryDelaysMs: [20] }), {
            wrapper: createWrapper(),
        });

        expect(result.current.phase).toBe('checking');
        await waitFor(() => expect(result.current.phase).toBe('unreachable'));
        const callsAtTimeout = probe.mock.calls.length;

        await new Promise((resolve) => setTimeout(resolve, 100));
        expect(probe).toHaveBeenCalledTimes(callsAtTimeout);

        act(() => result.current.retry());
        await waitFor(() => expect(probe).toHaveBeenCalledTimes(callsAtTimeout + 1));
    });

    it('becomes ready automatically when the server responds', async () => {
        const results: ProbeResult[] = ['unreachable', 'ready'];
        const { result } = renderHook(
            () =>
                useServerAvailability({
                    probe: async () => results.shift() ?? 'ready',
                    retryDelaysMs: [20],
                }),
            { wrapper: createWrapper() }
        );

        expect(result.current.phase).toBe('checking');
        await waitFor(() => expect(result.current.phase).toBe('ready'));
    });

    it('keeps checking under StrictMode', async () => {
        const results: ProbeResult[] = ['unreachable', 'ready'];
        const { result } = renderHook(
            () =>
                useServerAvailability({
                    probe: async () => results.shift() ?? 'ready',
                    retryDelaysMs: [20],
                }),
            { wrapper: createWrapper(true) }
        );

        expect(result.current.phase).toBe('checking');
        await waitFor(() => expect(result.current.phase).toBe('ready'));
    });

    it('stops automatic probing on an unexpected response', async () => {
        const probe = rs.fn(async (): Promise<ProbeResult> => 'unexpected');
        const { result } = renderHook(() => useServerAvailability({ probe, retryDelaysMs: [20] }), {
            wrapper: createWrapper(),
        });

        await waitFor(() => expect(result.current.phase).toBe('unexpected'));
        await new Promise((resolve) => setTimeout(resolve, 100));
        expect(probe).toHaveBeenCalledTimes(1);
    });
});
