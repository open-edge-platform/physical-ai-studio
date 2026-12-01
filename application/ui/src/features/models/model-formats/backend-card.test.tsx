import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { getMockedModel } from '../../../test-utils/mocks/mock-model';
import { getMockedBackendExportDetail, getMockedModelDetail } from '../../../test-utils/mocks/mock-model-detail';
import { render } from '../../../test-utils/render';
import { BackendCard } from './backend-card';

const renderCard = (backendType: 'torch' | 'openvino' = 'torch', isAvailable = true, isExporting = false) => {
    const modelDetail = getMockedModelDetail({
        exports: isAvailable ? [getMockedBackendExportDetail({ type: backendType })] : [],
    });
    return render(
        <BackendCard
            model={getMockedModel({ dataset_id: null })}
            modelDetail={modelDetail}
            backendType={backendType}
            isExporting={isExporting}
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
            expect(screen.queryByRole('menuitem')).not.toBeInTheDocument();
            expect(screen.queryByRole('button', { name: 'Remove model' })).not.toBeInTheDocument();
            await user.click(screen.getByRole('button', { name: /Actions for/ }));

            const download = screen.getByRole('menuitem', { name: 'Download' });
            expect(download).toHaveAttribute(
                'href',
                `http://localhost:7860/api/models/model-1/exports/${backend}/download`
            );
            expect(download).toHaveAttribute('target', '_blank');
            expect(download).toHaveAttribute('rel', 'noopener noreferrer');
            expect(screen.getByRole('menuitem', { name: 'Remove model' })).toBeInTheDocument();
            expect(screen.queryByRole('menuitem', { name: 'Runtime export' }) !== null).toBe(backend === 'openvino');
            expect(screen.queryByRole('menuitem', { name: /Optimize/ })).not.toBeInTheDocument();
        }
    );

    it('supports keyboard navigation and restores focus when the menu is dismissed', async () => {
        renderCard();
        const user = userEvent.setup();
        const actions = screen.getByRole('button', { name: 'Actions for PyTorch' });
        await user.tab();
        expect(actions).toHaveFocus();
        await user.keyboard('{Enter}');
        await waitFor(() => expect(screen.getByRole('menuitem', { name: 'Download' })).toHaveFocus());
        await user.keyboard('{ArrowDown}');
        expect(screen.getByRole('menuitem', { name: 'Remove model' })).toHaveFocus();
        await user.keyboard('{Escape}');
        await waitFor(() => expect(screen.queryByRole('menu')).not.toBeInTheDocument());
        await waitFor(() => expect(actions).toHaveFocus());
    });

    it('requires confirmation before removing the selected backend and restores focus on cancel', async () => {
        const removed = rs.fn();
        server.use(
            http.delete('/api/models/{model_id}/exports/{backend}', ({ params }) => {
                removed(params);
                return new HttpResponse(null, { status: 204 });
            })
        );
        renderCard();
        const user = userEvent.setup();
        const actions = screen.getByRole('button', { name: 'Actions for PyTorch' });
        await user.click(actions);
        await user.click(screen.getByRole('menuitem', { name: 'Remove model' }));
        expect(await screen.findByRole('dialog', { name: 'Remove model format' })).toBeInTheDocument();
        expect(removed).not.toHaveBeenCalled();
        await user.click(screen.getByRole('button', { name: 'Cancel' }));
        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
        await waitFor(() => expect(actions).toHaveFocus());

        await user.click(actions);
        await user.click(screen.getByRole('menuitem', { name: 'Remove model' }));
        await user.click(await screen.findByRole('button', { name: 'Remove model' }));
        await waitFor(() => expect(removed).toHaveBeenCalledWith({ model_id: 'model-1', backend: 'torch' }));
        await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    });

    it('opens the existing runtime export dialog from the OpenVINO menu', async () => {
        server.use(
            http.get('/api/projects/{project_id}/environments', () => HttpResponse.json([])),
            http.get('/api/system/devices/inference', () => HttpResponse.json([]))
        );
        renderCard('openvino');
        const user = userEvent.setup();
        await user.click(screen.getByRole('button', { name: 'Actions for OpenVINO' }));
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
