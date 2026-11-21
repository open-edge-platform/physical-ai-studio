import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { SchemaProjectCamera } from '../../../api/types';
import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { render } from '../../../test-utils/render';
import { CameraForm } from './form';
import { CameraFormProvider } from './provider';

const camera = {
    id: 'camera-1',
    driver: 'custom_camera',
    name: 'Custom',
    hardware_name: 'Custom',
    fingerprint: { serial: 'custom' },
    payload: { width: 640, height: 480, fps: 30, extra: 'preserved' },
} satisfies SchemaProjectCamera;

describe('Catalog camera form', () => {
    it('edits a new registered type without a driver-specific form and preserves its payload', async () => {
        let saved: unknown;
        server.use(
            http.get('/api/cameras/catalog', () =>
                HttpResponse.json([
                    { type: 'custom_camera', display_name: 'Custom Camera', configurable: true, discoverable: false },
                ])
            ),
            http.get('/api/cameras/catalog/{camera_type}/schema', () =>
                HttpResponse.json({
                    properties: {
                        width: { type: 'integer' },
                        height: { type: 'integer' },
                        fps: { type: 'integer' },
                        enabled: { type: 'boolean', default: false },
                        mode: { type: 'string', enum: ['color', 'depth'], default: 'color' },
                    },
                })
            ),
            http.put('/api/projects/{project_id}/cameras/{camera_id}', async ({ request }) => {
                saved = await request.json();
                return HttpResponse.json({ ...camera, name: 'Renamed' });
            })
        );
        const user = userEvent.setup();
        render(
            <CameraFormProvider camera={camera}>
                <CameraForm isEdit />
            </CameraFormProvider>,
            {
                route: '/projects/project-1/cameras/camera-1/edit',
                path: '/projects/:project_id/cameras/:camera_id/edit',
            }
        );
        const name = await screen.findByRole('textbox', { name: /Name/ });
        await user.clear(name);
        await user.type(name, 'Renamed');
        expect(await screen.findByRole('switch', { name: /Enabled/ })).not.toBeChecked();
        expect(await screen.findByRole('button', { name: /Mode/ })).toBeInTheDocument();
        await user.click(screen.getByRole('button', { name: 'Update camera' }));
        await waitFor(() =>
            expect(saved).toEqual({
                ...camera,
                name: 'Renamed',
                payload: {
                    ...camera.payload,
                    enabled: false,
                    mode: 'color',
                },
            })
        );
    });

    it('keeps manual stream-profile controls when a discovered camera has no formats', async () => {
        server.use(
            http.get('/api/cameras/catalog', () =>
                HttpResponse.json([
                    { type: 'basler', display_name: 'Basler Camera', configurable: true, discoverable: true },
                ])
            ),
            http.get('/api/cameras/catalog/{camera_type}/schema', () =>
                HttpResponse.json({
                    properties: {
                        width: { anyOf: [{ type: 'integer' }, { type: 'null' }], default: null },
                        height: { anyOf: [{ type: 'integer' }, { type: 'null' }], default: null },
                        fps: { type: 'integer', default: 30 },
                    },
                })
            ),
            http.get('/api/cameras/catalog/{camera_type}/discover', () => HttpResponse.json([])),
            http.get('/api/cameras/catalog/{camera_type}/formats', () => HttpResponse.json([]))
        );
        render(
            <CameraFormProvider camera={{ ...camera, driver: 'basler' }}>
                <CameraForm isEdit />
            </CameraFormProvider>,
            {
                route: '/projects/project-1/cameras/camera-1/edit',
                path: '/projects/:project_id/cameras/:camera_id/edit',
            }
        );
        expect(await screen.findByRole('spinbutton', { name: /Width/ })).toHaveValue(640);
        expect(await screen.findByRole('spinbutton', { name: /Height/ })).toHaveValue(480);
        expect(screen.queryByRole('button', { name: /Resolution/ })).not.toBeInTheDocument();
    });
});
