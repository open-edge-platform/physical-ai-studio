import { rs } from '@rstest/core';
import { fireEvent, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { SchemaSessionModel } from '../../../api/openapi-spec';
import { render } from '../../../test-utils/render';
import { InferenceMode } from './inference-mode';
import { InferenceSettingsProvider } from './inference-settings';

const send = rs.fn(async (_command: unknown) => ({ ok: true }));
const model: SchemaSessionModel = {
    model_id: 'm',
    name: 'Pi0.5',
    backend: 'torch',
    device: 'cuda',
    tasks: ['pick', 'place'],
    variant: 'original',
    introspection: {
        sources: ['attention', 'activation'],
        num_layers: 18,
        num_heads: 8,
        default_layers: [14, 16],
        supports_modality: true,
        supports_tokens: true,
        supports_live_toggle: true,
    },
    vision_maps: null,
};

let control: { type: 'model' } | null = null;

beforeEach(() => {
    send.mockClear();
    control = null;
    model.vision_maps = null;
    model.introspection = {
        sources: ['attention', 'activation'],
        num_layers: 18,
        num_heads: 8,
        default_layers: [14, 16],
        supports_modality: true,
        supports_tokens: true,
        supports_live_toggle: true,
    };
});

rs.mock('../runtime-session-provider', () => ({
    ERROR_TOAST: {},
    failureOf: () => null,
    useRuntimeSession: () => ({
        state: {
            environment: { name: 'Bench', cameras: [] },
            model,
            control,
        },
        statuses: {},
        send,
    }),
}));

const renderInferenceMode = () =>
    render(
        <InferenceSettingsProvider>
            <InferenceMode />
        </InferenceSettingsProvider>,
        { route: '/projects/p/inference', path: '/projects/:project_id/inference' }
    );

describe('InferenceMode', () => {
    it('runs a multi-task model on one of its tasks, without free text', () => {
        renderInferenceMode();

        expect(screen.queryByRole('textbox', { name: 'Task' })).not.toBeInTheDocument();
        fireEvent.click(screen.getByRole('button', { name: 'Play' }));

        expect(send).toHaveBeenCalledWith(
            expect.objectContaining({ control: expect.objectContaining({ type: 'model', task: 'pick' }) })
        );
        expect(send).toHaveBeenCalledWith(
            expect.objectContaining({ control: expect.not.objectContaining({ vision_maps: expect.anything() }) })
        );
    });

    it('toggles live attention inspection via set_vision_maps even while running', async () => {
        control = { type: 'model' };
        renderInferenceMode();
        const user = userEvent.setup();

        await user.click(screen.getByRole('switch', { name: 'Inspect attention' }));

        expect(send).toHaveBeenCalledWith({
            command: 'set_vision_maps',
            vision_maps: {
                source: 'attention',
                layers: [14, 16],
                head: 'auto',
                include_self: false,
                include_head_gallery: false,
            },
        });
    });

    it('disables Play while an inspection toggle is pending', async () => {
        let resolveToggle!: (ack: { ok: boolean }) => void;
        send.mockImplementationOnce(
            () =>
                new Promise<{ ok: boolean }>((resolve) => {
                    resolveToggle = resolve;
                })
        );
        renderInferenceMode();
        const user = userEvent.setup();

        await user.click(screen.getByRole('switch', { name: 'Inspect attention' }));
        expect(screen.getByRole('button', { name: 'Play' })).toBeDisabled();

        resolveToggle({ ok: true });
        expect(await screen.findByRole('button', { name: 'Play' })).toBeEnabled();
    });

    it('does not offer inspection for unsupported exports', () => {
        model.introspection = {
            sources: [],
            num_layers: 0,
            num_heads: 0,
            default_layers: null,
            supports_modality: false,
            supports_tokens: false,
            supports_live_toggle: true,
        };
        renderInferenceMode();
        expect(screen.queryByRole('switch', { name: 'Inspect attention' })).not.toBeInTheDocument();
    });
});
