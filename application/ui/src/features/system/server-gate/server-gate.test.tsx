import { ThemeProvider } from '@geti-ui/ui';
import { QueryClientProvider } from '@tanstack/react-query';
import { render, screen, waitFor } from '@testing-library/react';
import { HttpResponse } from 'msw';

import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { createQueryClient } from '../../../query-client/query-client';
import { ServerGate } from './server-gate';

describe('ServerGate', () => {
    it('shows the startup screen until the server is healthy, then mounts the app', async () => {
        let healthy = false;
        server.use(
            http.get('/api/health', () => {
                if (!healthy) {
                    return HttpResponse.json({ detail: 'Upstream unavailable' }, { status: 503 });
                }
                return HttpResponse.json({ status: 'healthy', instance_id: 'server-1' });
            })
        );

        render(
            <QueryClientProvider client={createQueryClient()}>
                <ThemeProvider>
                    <ServerGate>
                        <div>Application content</div>
                    </ServerGate>
                </ThemeProvider>
            </QueryClientProvider>
        );

        expect(await screen.findByRole('heading', { name: 'Connecting to the server…' })).toBeVisible();
        expect(screen.getByRole('progressbar')).toBeVisible();
        expect(screen.queryByText('Application content')).not.toBeInTheDocument();

        healthy = true;

        expect(await screen.findByText('Application content', {}, { timeout: 2000 })).toBeVisible();
        await waitFor(() => {
            expect(screen.queryByRole('heading', { name: 'Connecting to the server…' })).not.toBeInTheDocument();
        });
    });

    it('explains an unexpected response without a loader and lets the user check again', async () => {
        let healthy = false;
        server.use(
            http.get('/api/health', () => {
                if (!healthy) {
                    return HttpResponse.json({ detail: 'Unexpected response' }, { status: 500 });
                }
                return HttpResponse.json({ status: 'healthy' });
            })
        );

        render(
            <QueryClientProvider client={createQueryClient()}>
                <ThemeProvider>
                    <ServerGate>
                        <div>Application content</div>
                    </ServerGate>
                </ThemeProvider>
            </QueryClientProvider>
        );

        expect(await screen.findByRole('heading', { name: 'Unexpected response from the server' })).toBeVisible();
        expect(screen.queryByRole('progressbar')).not.toBeInTheDocument();

        healthy = true;
        screen.getByRole('button', { name: 'Check again' }).click();

        expect(await screen.findByText('Application content')).toBeVisible();
    });
});
