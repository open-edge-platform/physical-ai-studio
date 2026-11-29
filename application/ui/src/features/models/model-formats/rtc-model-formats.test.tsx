import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { SchemaModelExportJob } from '../../../api/openapi-spec';
import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { getMockedExportVariant } from '../../../test-utils/mocks/mock-export-variant';
import { getMockedModelDetailResponse } from '../../../test-utils/mocks/mock-model-detail-response';
import { getMockedModelExportJob } from '../../../test-utils/mocks/mock-model-export-job';
import { render } from '../../../test-utils/render';
import { ModelFormats } from './model-formats';

it('selects different OpenVINO actions independently and queues RTC from the selected source', async () => {
    const detail = getMockedModelDetailResponse({
        available_actions: [
            { backend: 'openvino', source_variant: 'original', operation: 'int8_sym' },
            { backend: 'openvino', source_variant: 'original', operation: 'rtc' },
        ],
    });
    let jobs: SchemaModelExportJob[] = [];
    const submitted = rs.fn();
    server.use(
        http.get('/api/models/{model_id}', () => HttpResponse.json(detail)),
        http.get('/api/jobs', () => HttpResponse.json(jobs)),
        http.get('/api/system/devices/inference', () => HttpResponse.json([])),
        http.post('/api/models/{model_id}/exports/{backend}/variants', async ({ request }) => {
            const body = await request.json();
            submitted(body);
            jobs = [getMockedModelExportJob({ payload: { backend: 'openvino', operation: 'rtc' } })];
            return HttpResponse.json(jobs[0], { status: 202 });
        })
    );
    render(<ModelFormats model={detail.model} />);
    const user = userEvent.setup();
    const add = await screen.findByRole('button', { name: 'Add model format' });
    await waitFor(() => expect(add).toBeEnabled());
    await user.click(add);
    const dialog = screen.getByRole('dialog');
    const radios = within(dialog).getAllByRole('radio');
    expect(new Set(radios.map((radio) => radio.getAttribute('value'))).size).toBe(2);
    await user.click(within(dialog).getByRole('radio', { name: 'OpenVINO · RTC' }));
    expect(within(dialog).getByRole('radio', { name: 'OpenVINO · INT8' })).not.toBeChecked();
    expect(submitted).not.toHaveBeenCalled();
    await user.click(within(dialog).getByRole('button', { name: 'Export RTC' }));
    const card = await screen.findByRole('region', { name: 'OpenVINO · RTC' });
    expect(await within(card).findByText('Export queued')).toBeInTheDocument();
    expect(submitted).toHaveBeenCalledWith({ source_variant: 'original', operation: 'rtc' });
    expect(screen.getByRole('region', { name: 'OpenVINO model format' })).toBeInTheDocument();
});

it('downloads and removes the selected RTC format without selecting another format', async () => {
    const detail = getMockedModelDetailResponse({ available_actions: [] });
    detail.exports[0].variants.push(getMockedExportVariant({ id: 'rtc-int8', rtc_enabled: true }));
    server.use(
        http.get('/api/models/{model_id}', () => HttpResponse.json(detail)),
        http.get('/api/jobs', () => HttpResponse.json([])),
        http.get('/api/system/devices/inference', () => HttpResponse.json([]))
    );
    render(<ModelFormats model={detail.model} />);
    const user = userEvent.setup();
    const card = await screen.findByRole('region', { name: 'OpenVINO · RTC + INT8' });
    await user.click(within(card).getByRole('button', { name: 'Actions for OpenVINO RTC + INT8' }));
    expect(screen.getByRole('menuitem', { name: 'Download' })).toHaveAttribute(
        'href',
        expect.stringContaining('variant=rtc-int8')
    );
    await user.click(screen.getByRole('menuitem', { name: 'Remove model format' }));
    expect(screen.getByRole('dialog')).toHaveTextContent('OpenVINO · RTC + INT8');
});
