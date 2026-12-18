import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { $api } from '../../../api/client';
import { SchemaProjectCamera } from '../../../api/types';
import { http } from '../../../api/utils';
import { setFeatureFlag } from '../../../config/feature-flags';
import { server } from '../../../msw-node-setup';
import { createQueryClient } from '../../../query-client/query-client';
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

const renderNewCamera = (queryClient = createQueryClient()) =>
    render(
        <CameraFormProvider>
            <CameraForm />
        </CameraFormProvider>,
        { queryClient, route: '/projects/project-1/cameras/new', path: '/projects/:project_id/cameras/new' }
    );

describe('Catalog camera form', () => {
    it('shows a loading indicator instead of partial camera choices while hardware discovery is pending', async () => {
        const catalog = [
            { type: 'usb_camera', display_name: 'USB Camera', configurable: true, discoverable: true },
            { type: 'ipcam', display_name: 'IP Camera', configurable: true, discoverable: false },
        ];
        const queryClient = createQueryClient();
        queryClient.setQueryData($api.queryOptions('get', '/api/cameras/catalog').queryKey, catalog);
        const discovery = Promise.withResolvers<void>();
        server.use(
            http.get('/api/cameras/catalog', () => HttpResponse.json(catalog)),
            http.get('/api/hardware/cameras', async () => {
                await discovery.promise;
                return HttpResponse.json([
                    {
                        driver: 'usb_camera',
                        name: 'USB webcam',
                        fingerprint: { serial: 'USB-1' },
                        default_stream_profile: { width: 640, height: 480, fps: 30 },
                    },
                ]);
            }),
            http.get('/api/cameras/catalog/{camera_type}/schema', () => HttpResponse.json({ properties: {} }))
        );
        setFeatureFlag('ipcam', true);
        try {
            renderNewCamera(queryClient);
            expect(screen.getByRole('progressbar', { name: 'Looking for cameras' })).toBeInTheDocument();
            expect(screen.queryByRole('radio')).not.toBeInTheDocument();

            discovery.resolve();
            expect(await screen.findByRole('radio', { name: 'USB Camera' })).toBeInTheDocument();
            expect(screen.getByRole('radio', { name: 'IP Camera' })).toBeInTheDocument();
            expect(screen.queryByRole('progressbar', { name: 'Looking for cameras' })).not.toBeInTheDocument();
        } finally {
            discovery.resolve();
            setFeatureFlag('ipcam');
        }
    });

    it('only lists detected hardware drivers and renders the profile pickers from the schema', async () => {
        server.use(
            http.get('/api/cameras/catalog', () =>
                HttpResponse.json([
                    { type: 'usb_camera', display_name: 'USB Camera', configurable: true, discoverable: true },
                    { type: 'realsense', display_name: 'Realsense', configurable: true, discoverable: true },
                    { type: 'basler', display_name: 'Basler', configurable: true, discoverable: true },
                ])
            ),
            http.get('/api/hardware/cameras', () =>
                HttpResponse.json([
                    {
                        driver: 'usb_camera',
                        name: 'USB webcam',
                        fingerprint: { serial: 'USB-1' },
                        default_stream_profile: { width: 640, height: 480, fps: 30 },
                    },
                    {
                        driver: 'realsense',
                        name: 'Depth camera',
                        fingerprint: { serial: 'RS-1' },
                        default_stream_profile: { width: 640, height: 480, fps: 30 },
                    },
                ])
            ),
            http.get('/api/cameras/catalog/{camera_type}/schema', () =>
                HttpResponse.json({
                    properties: {
                        width: { type: 'integer', default: 640 },
                        height: { type: 'integer', default: 480 },
                        fps: { type: 'integer', default: 30 },
                        exposure: { type: 'integer' },
                    },
                    'x-physicalai-ui': [
                        { kind: 'camera_device' },
                        { kind: 'stream_profile', bind: { width: 'width', height: 'height', fps: 'fps' } },
                    ],
                })
            ),
            http.get('/api/cameras/catalog/{camera_type}/formats', () =>
                HttpResponse.json([{ width: 640, height: 480, fps: [15, 30] }])
            )
        );

        const user = userEvent.setup();
        renderNewCamera();
        const group = within(await screen.findByRole('group', { name: 'USB Camera' }));
        expect(screen.getByRole('radio', { name: 'Realsense' })).toBeInTheDocument();
        expect(screen.queryByRole('radio', { name: 'Basler' })).not.toBeInTheDocument();
        expect(group.queryByRole('spinbutton')).not.toBeInTheDocument();
        const resolution = await group.findByRole('button', { name: /Resolution/ });
        const fps = group.getByRole('button', { name: /Frames per second/ });
        expect(resolution).toBeDisabled();
        expect(fps).toBeDisabled();

        await user.type(group.getByRole('textbox', { name: /Name/ }), 'New webcam');
        await user.click(group.getByRole('button', { name: /Select.*Camera/ }));
        await user.click(await screen.findByRole('option', { name: /USB webcam/ }));
        expect(screen.getByRole('button', { name: 'Add camera' })).toBeDisabled();
        await user.click(resolution);
        await user.click(await screen.findByRole('option', { name: '640 x 480' }));
        expect(fps).toHaveTextContent('30');
        expect(screen.getByRole('button', { name: 'Add camera' })).toBeEnabled();
    });

    it('saves a discoverable plugin camera with nested controls and custom profile bindings', async () => {
        let saved: unknown;
        server.use(
            http.get('/api/cameras/catalog', () =>
                HttpResponse.json([
                    { type: 'custom_camera', display_name: 'Custom Camera', configurable: true, discoverable: true },
                ])
            ),
            http.get('/api/hardware/cameras', () =>
                HttpResponse.json([
                    {
                        driver: 'custom_camera',
                        name: 'Plugin device',
                        fingerprint: { serial: 'custom' },
                        default_stream_profile: { width: 640, height: 480, fps: 30 },
                    },
                ])
            ),
            http.get('/api/cameras/catalog/{camera_type}/schema', () =>
                HttpResponse.json({
                    properties: {
                        image_width: { type: 'integer', default: 640 },
                        image_height: { type: 'integer', default: 480 },
                        frame_rate: { type: 'integer', default: 30 },
                        mode: { type: 'integer', enum: [1, 2] },
                        exposure: { anyOf: [{ type: 'integer' }, { type: 'null' }], default: 5 },
                    },
                    required: ['mode', 'exposure'],
                    'x-physicalai-ui': [
                        { kind: 'camera_device' },
                        {
                            kind: 'section',
                            id: 'capture',
                            title: 'Capture settings',
                            description: 'Configure the capture profile.',
                            items: [
                                { kind: 'info', text: 'Select a supported profile.', variant: 'warning' },
                                {
                                    kind: 'stream_profile',
                                    bind: { width: 'image_width', height: 'image_height', fps: 'frame_rate' },
                                    fps_fallback: 'first',
                                },
                                { kind: 'field', name: 'mode' },
                                { kind: 'field', name: 'exposure' },
                            ],
                        },
                    ],
                })
            ),
            http.get('/api/cameras/catalog/{camera_type}/formats', ({ params, request }) => {
                expect(params.camera_type).toBe('custom_camera');
                expect(new URL(request.url).searchParams.get('fingerprint')).toBe('{"serial":"custom"}');
                return HttpResponse.json([{ width: 1280, height: 720, fps: [15, 30, 60] }]);
            }),
            http.post('/api/projects/{project_id}/cameras', async ({ request }) => {
                saved = await request.json();
                return HttpResponse.json(camera);
            })
        );

        const user = userEvent.setup();
        renderNewCamera();
        const group = within(await screen.findByRole('group', { name: 'Custom Camera' }));
        expect(await group.findByRole('heading', { name: 'Capture settings' })).toBeInTheDocument();
        expect(group.getByText('Configure the capture profile.')).toBeInTheDocument();
        expect(group.getByText('Select a supported profile.')).toBeInTheDocument();
        await user.type(group.getByRole('textbox', { name: /Name/ }), 'New plugin camera');
        await user.click(group.getByRole('button', { name: /Select.*Camera/ }));
        await user.click(await screen.findByRole('option', { name: /Plugin device/ }));
        await user.click(group.getByRole('button', { name: /Mode/ }));
        await user.click(await screen.findByRole('option', { name: '2' }));
        await user.clear(group.getByRole('spinbutton', { name: /Exposure/ }));
        const submit = screen.getByRole('button', { name: 'Add camera' });
        expect(submit).toBeDisabled();
        await user.click(group.getByRole('button', { name: /Resolution/ }));
        await user.click(await screen.findByRole('option', { name: '1280 x 720' }));
        const fps = group.getByRole('button', { name: /Frames per second/ });
        expect(fps).toHaveTextContent('15');
        await user.click(fps);
        await user.click(await screen.findByRole('option', { name: '60' }));
        await user.click(submit);
        await waitFor(() =>
            expect(saved).toMatchObject({ driver: 'custom_camera', fingerprint: { serial: 'custom' } })
        );
        expect(saved).toHaveProperty('payload', {
            image_width: 1280,
            image_height: 720,
            frame_rate: 60,
            mode: 2,
            exposure: null,
        });
    });

    it('shows a manual IP stream without detected hardware and keeps the legacy defaults', async () => {
        let saved: unknown;
        server.use(
            http.get('/api/cameras/catalog', () =>
                HttpResponse.json([
                    { type: 'ipcam', display_name: 'IP Camera', configurable: true, discoverable: false },
                    { type: 'realsense', display_name: 'Realsense', configurable: true, discoverable: true },
                    { type: 'basler', display_name: 'Basler', configurable: true, discoverable: true },
                ])
            ),
            http.get('/api/hardware/cameras', () => HttpResponse.json([])),
            http.get('/api/cameras/catalog/{camera_type}/schema', () =>
                HttpResponse.json({
                    properties: {
                        url: { type: 'string', title: 'Stream URL' },
                        fps: { type: 'integer', default: 25 },
                    },
                    required: ['url'],
                    'x-physicalai-ui': [{ kind: 'field', name: 'url', fingerprint_key: 'url' }],
                    'x-physicalai-form-defaults': { width: 640, height: 480, fps: 30, url: '' },
                })
            ),
            http.post('/api/projects/{project_id}/cameras', async ({ request }) => {
                saved = await request.json();
                return HttpResponse.json({
                    ...camera,
                    driver: 'ipcam',
                    payload: { url: 'http://example.test/stream' },
                });
            })
        );
        setFeatureFlag('ipcam', true);
        try {
            const user = userEvent.setup();
            renderNewCamera();
            const group = within(await screen.findByRole('group', { name: 'IP Camera' }));
            expect(screen.queryByRole('radio', { name: 'Realsense' })).not.toBeInTheDocument();
            expect(screen.queryByRole('radio', { name: 'Basler' })).not.toBeInTheDocument();
            const url = await group.findByRole('textbox', { name: /Stream URL/ });
            expect(group.getAllByRole('textbox')).toHaveLength(2);
            expect(group.queryByRole('spinbutton')).not.toBeInTheDocument();
            await user.type(group.getByRole('textbox', { name: /Name/ }), 'Stream');
            await user.type(url, 'http://example.test/stream');
            await user.click(screen.getByRole('button', { name: 'Add camera' }));
            await waitFor(() =>
                expect(saved).toMatchObject({
                    fingerprint: { url: 'http://example.test/stream' },
                    payload: { url: 'http://example.test/stream', width: 640, height: 480, fps: 30 },
                })
            );
        } finally {
            setFeatureFlag('ipcam');
        }
    });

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
            http.get('/api/hardware/cameras', () => HttpResponse.json([])),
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
