import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';
import { useLocation } from 'react-router';

import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { getMockedExportVariant } from '../../../test-utils/mocks/mock-export-variant';
import { getMockedModel } from '../../../test-utils/mocks/mock-model';
import { render } from '../../../test-utils/render';
import { BackendCard } from './backend-card';

const renderCard = (backendType: 'torch' | 'openvino' = 'torch', isAvailable = true, isExporting = false) => {
    return render(
        <BackendCard
            model={getMockedModel({ dataset_id: null })}
            variant={isAvailable ? getMockedExportVariant() : undefined}
            backendType={backendType}
            isExporting={isExporting}
            onCreate={() => {}}
        />
    );
};

describe('BackendCard', () => {
    beforeEach(() => {
        server.use(http.get('/api/system/devices/inference', () => HttpResponse.json([])));
    });

    it.each(['torch', 'openvino'] as const)(
        'groups %s actions in a menu with a backend download link',
        async (backend) => {
            renderCard(backend);
            const user = userEvent.setup();
            expect(screen.getByText('FP16')).toBeInTheDocument();
            expect(screen.queryByText('Original')).not.toBeInTheDocument();
            expect(screen.queryByRole('menuitem')).not.toBeInTheDocument();
            expect(screen.queryByRole('button', { name: 'Remove model format' })).not.toBeInTheDocument();
            await user.click(screen.getByRole('button', { name: /Actions for/ }));

            const download = screen.getByRole('menuitem', { name: 'Download' });
            expect(download).toHaveAttribute(
                'href',
                `http://localhost:7860/api/models/model-1/exports/${backend}/download?variant=original`
            );
            expect(download).toHaveAttribute('target', '_blank');
            expect(download).toHaveAttribute('rel', 'noopener noreferrer');
            expect(screen.getByRole('menuitem', { name: 'Remove model format' })).toBeInTheDocument();
            expect(screen.queryByRole('menuitem', { name: 'Runtime export' }) !== null).toBe(backend === 'openvino');
            expect(screen.queryByRole('menuitem', { name: /Optimize/ })).not.toBeInTheDocument();
        }
    );

    it('supports keyboard navigation and restores focus when the menu is dismissed', async () => {
        renderCard();
        const user = userEvent.setup();
        const actions = screen.getByRole('button', { name: 'Actions for PyTorch Original' });
        await user.tab();
        expect(actions).toHaveFocus();
        await user.keyboard('{Enter}');
        await waitFor(() => expect(screen.getByRole('menuitem', { name: 'Download' })).toHaveFocus());
        await user.keyboard('{ArrowDown}');
        expect(screen.getByRole('menuitem', { name: 'Remove model format' })).toHaveFocus();
        await user.keyboard('{Escape}');
        await waitFor(() => expect(screen.queryByRole('menu')).not.toBeInTheDocument());
        await waitFor(() => expect(actions).toHaveFocus());
    });

    it('requires confirmation before removing the selected backend and restores focus on cancel', async () => {
        const removed = rs.fn();
        server.use(
            http.delete('/api/models/{model_id}/exports/{backend}/variants/{variant}', ({ params }) => {
                removed(params);
                return new HttpResponse(null, { status: 204 });
            })
        );
        renderCard();
        const user = userEvent.setup();
        const actions = screen.getByRole('button', { name: 'Actions for PyTorch Original' });
        await user.click(actions);
        await user.click(screen.getByRole('menuitem', { name: 'Remove model format' }));
        expect(await screen.findByRole('dialog', { name: 'Remove model format' })).toBeInTheDocument();
        expect(removed).not.toHaveBeenCalled();
        await user.click(screen.getByRole('button', { name: 'Cancel' }));
        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
        await waitFor(() => expect(actions).toHaveFocus());

        await user.click(actions);
        await user.click(screen.getByRole('menuitem', { name: 'Remove model format' }));
        await user.click(await screen.findByRole('button', { name: 'Remove model format' }));
        await waitFor(() =>
            expect(removed).toHaveBeenCalledWith({ model_id: 'model-1', backend: 'torch', variant: 'original' })
        );
        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    });

    it('opens the existing runtime export dialog from the OpenVINO menu', async () => {
        server.use(
            http.get('/api/projects/{project_id}/environments', () => HttpResponse.json([])),
            http.get('/api/system/devices/inference', () => HttpResponse.json([]))
        );
        renderCard('openvino');
        const user = userEvent.setup();
        await user.click(screen.getByRole('button', { name: 'Actions for OpenVINO Original' }));
        await user.click(screen.getByRole('menuitem', { name: 'Runtime export' }));
        expect(await screen.findByRole('dialog', { name: 'Download runtime export' })).toBeInTheDocument();
        await user.click(screen.getByRole('button', { name: 'Cancel' }));
        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    });

    it.each([
        { isAvailable: false, isExporting: false },
        { isAvailable: false, isExporting: true },
        { isAvailable: true, isExporting: true },
    ])('hides actions when unavailable or exporting (%j)', ({ isAvailable, isExporting }) => {
        renderCard('torch', isAvailable, isExporting);
        expect(screen.queryByRole('button', { name: /Actions for/ })).not.toBeInTheDocument();
        expect(screen.queryByRole('button', { name: 'Run' })).not.toBeInTheDocument();
    });
});

const Location = () => {
    const { pathname, search } = useLocation();
    return <output aria-label='Current location'>{pathname + search}</output>;
};

it('downloads and runs the fixed package without a model format picker', async () => {
    server.use(
        http.get('/api/system/devices/inference', () =>
            HttpResponse.json([{ type: 'cpu', name: 'CPU', backend: 'openvino', device: 'CPU' }])
        )
    );
    const user = userEvent.setup();
    render(
        <>
            <BackendCard
                model={getMockedModel()}
                variant={getMockedExportVariant({ id: 'int8', weight_compression: 'int8_sym' })}
                backendType='openvino'
                onCreate={() => {}}
            />
            <Location />
        </>,
        { path: '*', route: '/projects/project-1/models' }
    );
    expect(screen.getByRole('region', { name: 'OpenVINO · INT8' })).toBeInTheDocument();
    expect(screen.getByText('INT8 symmetric')).toBeInTheDocument();
    expect(screen.queryByText('FP16')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Model format/ })).not.toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Actions for OpenVINO INT8' }));
    expect(await screen.findByRole('menuitem', { name: 'Download' })).toHaveAttribute(
        'href',
        expect.stringContaining('variant=int8')
    );
    await user.keyboard('{Escape}');
    await waitFor(() => expect(screen.getByRole('button', { name: 'Run' })).toBeEnabled());
    await user.click(screen.getByRole('button', { name: 'Run' }));
    expect(screen.getByLabelText('Current location')).toHaveTextContent('/inference/openvino?device=CPU&variant=int8');
});

it('does not offer Studio inference for ONNX packages', async () => {
    render(
        <BackendCard
            model={getMockedModel()}
            variant={getMockedExportVariant()}
            backendType='onnx'
            onCreate={() => {}}
        />
    );
    expect(screen.getByRole('button', { name: 'Run' })).toBeDisabled();
    expect(screen.queryByRole('button', { name: 'Optimize' })).not.toBeInTheDocument();
});
