import { rs } from '@rstest/core';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { SchemaAttentionSnapshot, SchemaVisionMapOptions } from '../../../api/openapi-spec';
import { render } from '../../../test-utils/render';
import { AttentionInspectorCell } from './attention-inspector-cell';

const send = rs.fn(async (_command: unknown) => ({ ok: true }));
const updateOverlayPrefs = rs.fn();

let visionMaps: SchemaVisionMapOptions | null = null;
let snapshot: SchemaAttentionSnapshot = {};

rs.mock('../runtime-session-provider', () => ({
    ERROR_TOAST: {},
    useRuntimeSession: () => ({
        state: {
            control: { type: 'model' },
            model: {
                model_id: 'm1',
                name: 'Pi0.5',
                backend: 'torch',
                device: 'cuda',
                tasks: [],
                introspection: {
                    sources: ['attention', 'activation'],
                    num_layers: 18,
                    num_heads: 8,
                    default_layers: [14, 16],
                    supports_modality: true,
                    supports_tokens: true,
                    supports_live_toggle: true,
                },
                vision_maps: visionMaps,
            },
        },
        attention: {
            value: snapshot,
            subscribe: () => () => undefined,
        },
        overlayPrefs: { opacity: 0.55, colormap: 'turbo', hiddenCameras: {} },
        updateOverlayPrefs,
        send,
    }),
}));

describe('AttentionInspectorCell', () => {
    beforeEach(() => {
        send.mockClear();
        updateOverlayPrefs.mockClear();
        visionMaps = {
            source: 'attention',
            layers: [14, 16],
            head: 'auto',
            include_self: false,
            include_head_gallery: false,
        };
        snapshot = {
            modality_shares: { 'camera:top': 0.45, 'camera:wrist': 0.25, state: 0.18, prompt: 0.12 },
            token_attention: [
                { text: 'pick', weight: 0.2, share: 0.15 },
                { text: 'red', weight: 1.0, share: 0.55 },
                { text: 'cup', weight: 0.5, share: 0.3 },
            ],
            selected_heads: { top: { layer: 15, head: 3, score: 0.42 } },
            head_gallery: {
                top: [
                    {
                        layer: 15,
                        head: 3,
                        score: 0.42,
                        grid: [
                            [0.1, 0.9],
                            [0.2, 0.3],
                        ],
                    },
                ],
            },
        };
    });

    it('renders modality shares, prompt words, auto-selected head, and pins it live', async () => {
        const user = userEvent.setup();
        render(<AttentionInspectorCell />);

        expect(screen.getByRole('img', { name: 'Attention modality breakdown' })).toBeInTheDocument();
        expect(screen.getByText('red')).toBeInTheDocument();
        expect(screen.getByText('Auto: L15·H3')).toBeInTheDocument();

        await user.click(screen.getByRole('button', { name: 'Pin auto-selected head' }));
        expect(send).toHaveBeenCalledWith({
            command: 'set_vision_maps',
            vision_maps: expect.objectContaining({ layers: [15, 15], head: 3 }),
        });
    });

    it('toggles head explorer and lets the user click a head thumbnail to select it', async () => {
        visionMaps = {
            source: 'attention',
            layers: [14, 16],
            head: 'auto',
            include_self: false,
            include_head_gallery: true,
        };
        const user = userEvent.setup();
        render(<AttentionInspectorCell />);

        const thumbButton = screen.getByRole('button', { name: 'Select layer 15 head 3' });
        expect(thumbButton).toHaveAttribute('aria-pressed', 'false');
        await user.click(thumbButton);
        expect(thumbButton).toHaveAttribute('aria-pressed', 'true');
        expect(send).toHaveBeenCalledWith({
            command: 'set_vision_maps',
            vision_maps: expect.objectContaining({ layers: [15, 15], head: 3 }),
        });
    });

    it('preserves concurrent option edits while a previous update is still pending', async () => {
        let resolveFirst!: (ack: { ok: boolean }) => void;
        send.mockImplementationOnce(
            () =>
                new Promise<{ ok: boolean }>((resolve) => {
                    resolveFirst = resolve;
                })
        );
        const user = userEvent.setup();
        render(<AttentionInspectorCell />);

        await user.click(screen.getByRole('checkbox', { name: 'Include self' }));
        await user.click(screen.getByRole('button', { name: 'Explore heads' }));

        expect(send).toHaveBeenNthCalledWith(1, {
            command: 'set_vision_maps',
            vision_maps: expect.objectContaining({ include_self: true, include_head_gallery: false }),
        });
        expect(send).toHaveBeenNthCalledWith(2, {
            command: 'set_vision_maps',
            vision_maps: expect.objectContaining({ include_self: true, include_head_gallery: true }),
        });
        resolveFirst({ ok: true });
    });

    it('shows info popups for include self, map source, and head mode', async () => {
        const user = userEvent.setup();
        render(<AttentionInspectorCell />);

        const includeSelfInfo = screen.getByRole('button', { name: /include self information/i });
        const mapSourceInfo = screen.getByRole('button', { name: /map source information/i });
        const headModeInfo = screen.getByRole('button', { name: /head mode information/i });

        await user.click(includeSelfInfo);
        expect(screen.getByText(/own action tokens/i)).toBeInTheDocument();
        await user.keyboard('{Escape}');

        await user.click(mapSourceInfo);
        expect(screen.getByText(/action-prediction layers attend to/i)).toBeInTheDocument();
        await user.keyboard('{Escape}');

        await user.click(headModeInfo);
        expect(screen.getByText(/single-patch attention sinks/i)).toBeInTheDocument();
        await user.keyboard('{Escape}');
    });

    it('shows a Reset action when a single head is pinned and restores auto mode with default layers', async () => {
        visionMaps = {
            source: 'attention',
            layers: [15, 15],
            head: 3,
            include_self: false,
            include_head_gallery: false,
        };
        const user = userEvent.setup();
        render(<AttentionInspectorCell />);

        await user.click(screen.getByRole('button', { name: 'Reset' }));
        expect(send).toHaveBeenCalledWith({
            command: 'set_vision_maps',
            vision_maps: expect.objectContaining({ head: 'auto', layers: [14, 16] }),
        });
    });
});
