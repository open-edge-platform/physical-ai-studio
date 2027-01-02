import { useRef } from 'react';

import { useQuery } from '@tanstack/react-query';

import { API_BASE_URL } from '../../../api/client';

type ServerAvailabilityPhase = 'checking' | 'unreachable' | 'unexpected' | 'ready';

type ProbeResult = 'ready' | 'unreachable' | 'unexpected';

class ServerProbeError extends Error {
    constructor(readonly kind: Exclude<ProbeResult, 'ready'>) {
        super(kind);
    }
}

type ServerAvailabilityOptions = {
    probe?: () => Promise<ProbeResult>;
    probeTimeoutMs?: number;
    timeoutMs?: number;
    retryDelaysMs?: number[];
};

const PROBE_TIMEOUT_MS = 5000;
const TIMEOUT_MS = 10_000;
const RETRY_DELAYS_MS = [500, 1000, 2000, 3000];
const UNREACHABLE_STATUSES = new Set([502, 503, 504]);

const apiBaseUrl = (typeof process !== 'undefined' ? process.env.PUBLIC_API_BASE_URL : undefined) ?? API_BASE_URL;

const probeServerHealth = async (probeTimeoutMs = PROBE_TIMEOUT_MS): Promise<ProbeResult> => {
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), probeTimeoutMs);

    try {
        const response = await fetch(`${apiBaseUrl}/api/health`, {
            cache: 'no-store',
            headers: { Accept: 'application/json' },
            signal: controller.signal,
        });

        if (UNREACHABLE_STATUSES.has(response.status)) {
            return 'unreachable';
        }

        if (!response.ok) {
            return 'unexpected';
        }

        // Keep the abort timer active while reading the body; proxies can send
        // headers and then stall, which would otherwise leave the gate waiting.
        const text = await response.text();
        try {
            const body: unknown = JSON.parse(text);
            if (typeof body === 'object' && body !== null && 'status' in body && body.status === 'healthy') {
                return 'ready';
            }
        } catch {
            // A 200 response that is not Studio's health JSON is unexpected.
        }

        return 'unexpected';
    } catch {
        return 'unreachable';
    } finally {
        window.clearTimeout(timeout);
    }
};

export const useServerAvailability = (options: ServerAvailabilityOptions = {}) => {
    const probe = options.probe ?? (() => probeServerHealth(options.probeTimeoutMs));
    const timeoutMs = options.timeoutMs ?? TIMEOUT_MS;
    const retryDelaysMs = options.retryDelaysMs ?? RETRY_DELAYS_MS;
    const startedAtRef = useRef<number | null>(null);

    const query = useQuery({
        queryKey: ['server-availability'],
        queryFn: async () => {
            startedAtRef.current ??= Date.now();
            const result = await probe();
            if (result !== 'ready') {
                throw new ServerProbeError(result);
            }
            return result;
        },
        retry: (_failureCount, error) => {
            if (!(error instanceof ServerProbeError) || error.kind !== 'unreachable') {
                return false;
            }
            const startedAt = startedAtRef.current;
            return startedAt !== null && Date.now() - startedAt < timeoutMs;
        },
        retryDelay: (attempt) => retryDelaysMs[Math.min(attempt, retryDelaysMs.length - 1)],
        staleTime: Infinity,
        refetchOnWindowFocus: false,
        refetchOnReconnect: false,
        retryOnMount: false,
    });

    const { refetch } = query;
    const retry = () => {
        startedAtRef.current = null;
        void refetch();
    };

    let phase: ServerAvailabilityPhase = 'checking';
    if (query.isSuccess) {
        phase = 'ready';
    } else if (query.isError && !query.isFetching) {
        phase = query.error instanceof ServerProbeError ? query.error.kind : 'unexpected';
    }

    return { phase, retry };
};
