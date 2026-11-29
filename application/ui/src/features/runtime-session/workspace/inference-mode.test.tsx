import { rs } from '@rstest/core';
import { fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { render } from '../../../test-utils/render';
import { InferenceMode } from './inference-mode';

const send = rs.fn(async () => ({ ok: true }));
const modelOptions = { rtc_enabled: false, chunk_size: 10 };

rs.mock('../runtime-session-provider', () => ({
    ERROR_TOAST: {},
    failureOf: () => null,
    useRuntimeSession: () => ({
        state: {
            environment: { name: 'Bench', cameras: [] },
            model: {
                model_id: 'm',
                name: 'ACT',
                backend: 'torch',
                device: 'cpu',
                tasks: ['pick', 'place'],
                ...modelOptions,
            },
        },
        statuses: {},
        send,
    }),
}));

describe('InferenceMode', () => {
    beforeEach(() => {
        modelOptions.rtc_enabled = false;
        send.mockClear();
    });
    it('runs a multi-task model on one of its tasks, without free text', async () => {
        render(<InferenceMode />);

        expect(screen.queryByRole('textbox', { name: 'Task' })).not.toBeInTheDocument();
        fireEvent.click(await screen.findByRole('button', { name: 'Play' }));

        expect(send).toHaveBeenCalledWith(
            expect.objectContaining({ control: expect.objectContaining({ type: 'model', task: 'pick' }) })
        );
    });

    it('offers guided RTC only for a capable export and sends its tuning', async () => {
        modelOptions.rtc_enabled = true;
        render(<InferenceMode />);
        const user = userEvent.setup();
        await user.click(screen.getByRole('button', { name: /Execution/ }));
        await user.click(await screen.findByRole('option', { name: 'Real-time chunking' }));
        expect(screen.getByRole('slider', { name: 'RTC execution horizon' })).toBeInTheDocument();
        expect(screen.queryByRole('slider', { name: 'Request the next chunk at' })).not.toBeInTheDocument();
        await user.click(screen.getByRole('button', { name: 'Play' }));
        await waitFor(() =>
            expect(send).toHaveBeenCalledWith(
                expect.objectContaining({
                    control: expect.objectContaining({
                        execution: expect.objectContaining({
                            mode: 'rtc',
                            execution_horizon: 1,
                            max_guidance_weight: 5,
                        }),
                    }),
                })
            )
        );
    });

    it('does not offer RTC execution for an ordinary export', async () => {
        render(<InferenceMode />);
        await userEvent.setup().click(screen.getByRole('button', { name: /Execution/ }));
        expect(screen.queryByRole('option', { name: 'Real-time chunking' })).not.toBeInTheDocument();
    });
});
