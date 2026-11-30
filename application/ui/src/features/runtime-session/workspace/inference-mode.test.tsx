import { rs } from '@rstest/core';
import { fireEvent, screen } from '@testing-library/react';

import { render } from '../../../test-utils/render';
import { InferenceMode } from './inference-mode';

const send = rs.fn(async () => ({ ok: true }));
const ACT = { model_id: 'm', name: 'ACT', backend: 'torch', device: 'cpu', tasks: ['pick', 'place'] };
let model: Record<string, unknown> | null = ACT;

rs.mock('../runtime-session-provider', () => ({
    ERROR_TOAST: {},
    failureOf: () => null,
    useRuntimeSession: () => ({
        state: { environment: { name: 'Bench', cameras: [] }, model },
        statuses: {},
        send,
    }),
}));

const chooseRtc = async () => {
    fireEvent.click(await screen.findByRole('button', { name: /Execution/ }));
    fireEvent.click(await screen.findByRole('option', { name: 'Real-time chunking (RTC)' }));
};

describe('InferenceMode', () => {
    beforeEach(() => {
        model = ACT;
        send.mockClear();
    });

    it('runs an RTC export with its horizon and guidance, and measures the latency unless told', async () => {
        model = { model_id: 'p', name: 'pi05', backend: 'openvino', device: 'GPU', tasks: [], rtc: true };
        render(<InferenceMode />);

        await chooseRtc();
        expect(screen.getByRole('slider', { name: 'Guided actions (horizon)' })).toBeInTheDocument();
        expect(screen.getByRole('slider', { name: 'Expected inference latency' })).toBeInTheDocument();
        expect(screen.queryByRole('slider', { name: 'Request the next chunk at' })).not.toBeInTheDocument();
        fireEvent.click(screen.getByRole('button', { name: 'Play' }));

        expect(send).toHaveBeenCalledWith(
            expect.objectContaining({
                control: expect.objectContaining({
                    execution: expect.objectContaining({
                        mode: 'rtc',
                        execution_horizon: 25,
                        max_guidance_weight: 5,
                        initial_latency_s: null,
                    }),
                }),
            })
        );
    });

    it('keeps the horizon within half the chunk of a short-chunk export', async () => {
        model = {
            model_id: 'p',
            name: 'short',
            backend: 'openvino',
            device: 'CPU',
            tasks: [],
            rtc: true,
            rtc_max_horizon: 5,
        };
        render(<InferenceMode />);

        await chooseRtc();
        const horizon = screen.getByRole('slider', { name: 'Guided actions (horizon)' });
        expect(horizon).toHaveAttribute('max', '5');
        expect(horizon).toHaveValue('5');
        fireEvent.click(screen.getByRole('button', { name: 'Play' }));

        expect(send).toHaveBeenCalledWith(
            expect.objectContaining({
                control: expect.objectContaining({
                    execution: expect.objectContaining({ mode: 'rtc', execution_horizon: 5 }),
                }),
            })
        );
    });

    it('never offers or sends a horizon above what the API takes, even for a long-chunk export', async () => {
        model = {
            model_id: 'p',
            name: 'long',
            backend: 'openvino',
            device: 'CPU',
            tasks: [],
            rtc: true,
            rtc_max_horizon: 120,
        };
        render(<InferenceMode />);

        await chooseRtc();
        const horizon = screen.getByRole('slider', { name: 'Guided actions (horizon)' });
        expect(horizon).toHaveAttribute('max', '100');
        fireEvent.keyDown(horizon, { key: 'End' });
        fireEvent.click(screen.getByRole('button', { name: 'Play' }));

        const sent = (
            send.mock.calls.at(-1) as unknown as [{ control: { execution: { execution_horizon: number } } }]
        )[0];
        expect(sent.control.execution.execution_horizon).toBeLessThanOrEqual(100);
    });

    it('fixes the horizon at 1 for an export of 2 or 3 actions, with no slider', async () => {
        model = {
            model_id: 'p',
            name: 'tiny',
            backend: 'onnx',
            device: 'CPU',
            tasks: [],
            rtc: true,
            rtc_max_horizon: 1,
        };
        render(<InferenceMode />);

        await chooseRtc();
        expect(screen.queryByRole('slider', { name: 'Guided actions (horizon)' })).not.toBeInTheDocument();
        expect(screen.getByText('Guided actions (horizon): 1')).toBeInTheDocument();
        fireEvent.click(screen.getByRole('button', { name: 'Play' }));

        expect(send).toHaveBeenCalledWith(
            expect.objectContaining({
                control: expect.objectContaining({
                    execution: expect.objectContaining({ mode: 'rtc', execution_horizon: 1 }),
                }),
            })
        );
    });

    it('runs an RTC export only with RTC, and says why the other modes are off', async () => {
        model = { model_id: 'p', name: 'pi05', backend: 'openvino', device: 'CPU', tasks: [], rtc: true };
        render(<InferenceMode />);

        const picker = await screen.findByRole('button', { name: /Execution/ });
        expect(picker).toHaveTextContent('Real-time chunking (RTC)');
        expect(screen.getByText('This model was exported with RTC, so it runs only with RTC.')).toBeInTheDocument();
        fireEvent.click(picker);
        for (const name of ['Synchronous', 'Asynchronous']) {
            const option = await screen.findByRole('option', { name: new RegExp(`^${name}`) });
            expect(option).toHaveAttribute('aria-disabled', 'true');
            expect(option).toHaveTextContent('Needs a model exported without RTC');
        }
        expect(screen.getByRole('option', { name: /^Real-time chunking/ })).not.toHaveAttribute(
            'aria-disabled',
            'true'
        );
        fireEvent.keyDown(screen.getByRole('listbox'), { key: 'Escape' });
        fireEvent.click(screen.getByRole('button', { name: 'Play' }));

        expect(send).toHaveBeenCalledWith(
            expect.objectContaining({
                control: expect.objectContaining({ execution: expect.objectContaining({ mode: 'rtc' }) }),
            })
        );
    });

    it('runs an export without RTC only synchronously or asynchronously, and says why RTC is off', async () => {
        render(<InferenceMode />);

        const picker = await screen.findByRole('button', { name: /Execution/ });
        expect(picker).toHaveTextContent('Synchronous');
        fireEvent.click(picker);
        const rtc = await screen.findByRole('option', { name: /^Real-time chunking/ });
        expect(rtc).toHaveAttribute('aria-disabled', 'true');
        expect(rtc).toHaveTextContent('Needs a model exported with RTC');
        fireEvent.click(screen.getByRole('option', { name: /^Asynchronous/ }));
        fireEvent.click(screen.getByRole('button', { name: 'Play' }));

        expect(send).toHaveBeenCalledWith(
            expect.objectContaining({
                control: expect.objectContaining({ execution: expect.objectContaining({ mode: 'async' }) }),
            })
        );
    });

    it('says why a mode is off for an export loaded after the panel opened', async () => {
        model = null;
        render(<InferenceMode />);
        await screen.findByRole('button', { name: /Execution/ });

        model = { model_id: 'p', name: 'pi05', backend: 'openvino', device: 'CPU', tasks: [], rtc: true };
        fireEvent.change(screen.getByRole('textbox', { name: 'Task' }), { target: { value: 'pick' } });
        fireEvent.click(screen.getByRole('button', { name: /Execution/ }));

        const sync = await screen.findByRole('option', { name: /^Synchronous/ });
        expect(sync).toHaveAttribute('aria-disabled', 'true');
        expect(sync).toHaveTextContent('Needs a model exported without RTC');
    });

    it('goes back to a mode the newly loaded export can run', async () => {
        model = { model_id: 'p', name: 'pi05', backend: 'openvino', device: 'CPU', tasks: [], rtc: true };
        render(<InferenceMode />);
        expect(await screen.findByRole('button', { name: /Execution/ })).toHaveTextContent('Real-time chunking');

        // Another export is loaded; the panel reads it on its next render.
        model = { model_id: 'q', name: 'pi05 plain', backend: 'openvino', device: 'CPU', tasks: [], rtc: false };
        fireEvent.change(screen.getByRole('textbox', { name: 'Task' }), { target: { value: 'pick' } });

        expect(screen.getByRole('button', { name: /Execution/ })).toHaveTextContent('Synchronous');
    });

    it('runs a multi-task model on one of its tasks, without free text', async () => {
        render(<InferenceMode />);

        expect(screen.queryByRole('textbox', { name: 'Task' })).not.toBeInTheDocument();
        fireEvent.click(await screen.findByRole('button', { name: 'Play' }));

        expect(send).toHaveBeenCalledWith(
            expect.objectContaining({ control: expect.objectContaining({ type: 'model', task: 'pick' }) })
        );
    });
});
