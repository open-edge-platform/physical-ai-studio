import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';
import { useLocation } from 'react-router';

import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { getMockedInferenceDeviceInfo } from '../../../test-utils/mocks/mock-inference-device-info';
import { getMockedModel } from '../../../test-utils/mocks/mock-model';
import { render } from '../../../test-utils/render';
import { RunModelFormat } from './run-model-format';

const Location = () => {
    const location = useLocation();
    return <output aria-label='Current location'>{location.pathname + location.search}</output>;
};

describe('RunModelFormat', () => {
    it.each(['torch', 'openvino'] as const)('runs the %s export on its preferred device', async (backend) => {
        const device = backend === 'torch' ? 'cuda:0' : 'GPU.0';
        server.use(
            http.get('/api/system/devices/inference', () =>
                HttpResponse.json([
                    getMockedInferenceDeviceInfo({ backend }),
                    getMockedInferenceDeviceInfo({
                        backend,
                        device,
                        type: backend === 'torch' ? 'cuda' : 'xpu',
                        name: 'GPU',
                        index: 0,
                    }),
                ])
            )
        );
        render(
            <>
                <RunModelFormat model={getMockedModel()} backend={backend} formatId='original' />
                <Location />
            </>,
            { path: '*' }
        );
        expect(screen.getByRole('button', { name: 'Run' })).toBeDisabled();
        await waitFor(() => expect(screen.getByRole('button', { name: 'Run' })).toBeEnabled());
        await userEvent.setup().click(screen.getByRole('button', { name: 'Run' }));
        expect(screen.getByLabelText('Current location')).toHaveTextContent(
            `/projects/project-1/models/model-1/inference/${backend}?device=${encodeURIComponent(device)}&variant=original`
        );
    });

    it('falls back to CPU when no supported accelerator is available', async () => {
        server.use(
            http.get('/api/system/devices/inference', () =>
                HttpResponse.json([
                    getMockedInferenceDeviceInfo({ backend: 'openvino', device: 'NPU', type: 'npu' }),
                    getMockedInferenceDeviceInfo({ backend: 'openvino', device: 'CPU' }),
                ])
            )
        );
        render(
            <>
                <RunModelFormat model={getMockedModel()} backend='openvino' formatId='original' />
                <Location />
            </>,
            { path: '*' }
        );
        await waitFor(() => expect(screen.getByRole('button', { name: 'Run' })).toBeEnabled());
        await userEvent.setup().click(screen.getByRole('button', { name: 'Run' }));
        expect(screen.getByLabelText('Current location')).toHaveTextContent(
            '/projects/project-1/models/model-1/inference/openvino?device=CPU&variant=original'
        );
    });

    it.each(['onnx', 'executorch'] as const)('explains why %s exports cannot run in Studio', async (backend) => {
        const requested = rs.fn();
        server.use(
            http.get('/api/system/devices/inference', () => {
                requested();
                return HttpResponse.json([]);
            })
        );
        render(<RunModelFormat model={getMockedModel()} backend={backend} formatId='original' />);
        expect(screen.getByRole('button', { name: 'Run' })).toBeDisabled();
        await userEvent.setup().click(screen.getByRole('button', { name: 'Why Run is unavailable' }));
        expect(await screen.findByText('This export cannot run in Studio.')).toBeInTheDocument();
        expect(requested).not.toHaveBeenCalled();
        await userEvent.setup().keyboard('{Escape}');
        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    });

    it('explains when no compatible device is available', async () => {
        server.use(
            http.get('/api/system/devices/inference', () =>
                HttpResponse.json([getMockedInferenceDeviceInfo({ backend: 'torch' })])
            )
        );
        render(<RunModelFormat model={getMockedModel()} backend='openvino' formatId='original' />);
        const run = screen.getByRole('button', { name: 'Run' });
        await userEvent.setup().click(await screen.findByRole('button', { name: 'Why Run is unavailable' }));
        expect(await screen.findByText('No compatible inference device is available.')).toBeInTheDocument();
        expect(run).toBeDisabled();
        await userEvent.setup().keyboard('{Escape}');
        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    });

    it('allows retrying a failed device query', async () => {
        server.use(http.get('/api/system/devices/inference', () => HttpResponse.error()));
        render(<RunModelFormat model={getMockedModel()} backend='torch' formatId='original' />);
        const retry = await screen.findByRole('button', { name: 'Retry devices' });
        expect(screen.getByRole('button', { name: 'Run' })).toBeDisabled();
        server.use(
            http.get('/api/system/devices/inference', () => HttpResponse.json([getMockedInferenceDeviceInfo()]))
        );
        await userEvent.setup().click(retry);
        await waitFor(() => expect(screen.getByRole('button', { name: 'Run' })).toBeEnabled());
        expect(screen.queryByRole('button', { name: 'Retry devices' })).not.toBeInTheDocument();
    });
});
