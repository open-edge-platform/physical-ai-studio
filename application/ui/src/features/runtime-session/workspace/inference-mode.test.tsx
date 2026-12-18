import { useSyncExternalStore } from 'react';

import { rs } from '@rstest/core';
import { act, fireEvent, screen, within } from '@testing-library/react';

import { render } from '../../../test-utils/render';
import { InferenceMode } from './inference-mode';
import { InferenceSettingsProvider } from './inference-settings';

const send = rs.fn(async () => ({ ok: true }));
const ACT = { model_id: 'm', name: 'ACT', backend: 'torch', device: 'cpu', tasks: ['pick', 'place'] };
const RTC = { model_id: 'p', name: 'pi05', backend: 'openvino', device: 'GPU', tasks: [], rtc: true };
let model: Record<string, unknown> | null = ACT;
const listeners = new Set<() => void>();
const subscribe = (listener: () => void) => {
    listeners.add(listener);
    return () => listeners.delete(listener);
};
const loadModel = (next: Record<string, unknown> | null) =>
    act(() => {
        model = next;
        listeners.forEach((listener) => listener());
    });

rs.mock('../runtime-session-provider', () => ({
    ERROR_TOAST: {},
    failureOf: () => null,
    useRuntimeSession: () => ({
        state: { environment: { name: 'Bench', cameras: [] }, model: useSyncExternalStore(subscribe, () => model) },
        statuses: {},
        send,
    }),
}));

const renderPanel = () =>
    render(
        <InferenceSettingsProvider>
            <InferenceMode />
        </InferenceSettingsProvider>,
        { route: '/projects/p/inference', path: '/projects/:project_id/inference' }
    );

const lastExecution = () =>
    (send.mock.calls.at(-1) as unknown as [{ control: { execution: Record<string, unknown> } }])[0].control.execution;

const clickPlay = async () => {
    const button = await screen.findByRole('button', { name: 'Play' });
    await act(async () => {
        fireEvent.click(button);
    });
};

describe('InferenceMode', () => {
    beforeEach(() => {
        model = ACT;
        send.mockClear();
        window.sessionStorage.clear();
    });

    it('runs an RTC export with its horizon and guidance defaults', async () => {
        model = RTC;
        renderPanel();

        expect(await screen.findByRole('slider', { name: 'Guided actions (horizon)' })).toHaveValue('25');
        expect(screen.getByRole('slider', { name: 'Guidance weight' })).toHaveValue('5');
        expect(screen.queryByRole('slider', { name: 'Request the next chunk at' })).not.toBeInTheDocument();
        await clickPlay();

        expect(lastExecution()).toEqual(
            expect.objectContaining({ mode: 'rtc', execution_horizon: 25, max_guidance_weight: 5 })
        );
    });

    it('clamps RTC horizon to export and API limits, and fixes horizon=1 without a slider', async () => {
        model = { ...RTC, rtc_max_horizon: 120 };
        renderPanel();
        const horizon = () => screen.getByRole('slider', { name: 'Guided actions (horizon)' });
        expect(horizon()).toHaveAttribute('max', '100');
        fireEvent.keyDown(horizon(), { key: 'End' });
        expect(horizon()).toHaveValue('100');

        // Switching to a short-chunk export clamps temporarily without lowering the stored preference.
        loadModel({ ...RTC, rtc_max_horizon: 5 });
        expect(horizon()).toHaveValue('5');
        await clickPlay();
        expect(lastExecution()).toEqual(expect.objectContaining({ mode: 'rtc', execution_horizon: 5 }));

        loadModel({ ...RTC, rtc_max_horizon: 120 });
        expect(horizon()).toHaveValue('100');

        // A chunk of 2-3 actions has max horizon 1: fixed label, no slider.
        loadModel({ ...RTC, rtc_max_horizon: 1 });
        expect(screen.queryByRole('slider', { name: 'Guided actions (horizon)' })).not.toBeInTheDocument();
        expect(screen.getByText('Guided actions (horizon): 1')).toBeInTheDocument();
        await clickPlay();
        expect(lastExecution()).toEqual(expect.objectContaining({ mode: 'rtc', execution_horizon: 1 }));
    });

    it('gates execution modes to match the loaded export and updates across export switches', async () => {
        const options = async () => {
            fireEvent.click(screen.getByRole('button', { name: /Execution/ }));
            const listbox = await screen.findByRole('listbox');
            const found = Object.fromEntries(
                ['Synchronous', 'Asynchronous', 'Real-time chunking'].map((name) => [
                    name,
                    within(listbox).getByRole('option', { name: new RegExp(`^${name}`) }),
                ])
            );
            fireEvent.keyDown(listbox, { key: 'Escape' });
            return found;
        };

        model = null;
        renderPanel();
        await screen.findByRole('button', { name: /Execution/ });
        expect(screen.getByRole('button', { name: 'Play' })).toBeDisabled();

        for (const [loaded, expectedMode] of [
            [{ ...RTC, rtc: false }, 'sync'],
            [RTC, 'rtc'],
            [{ ...RTC, backend: 'torch' }, 'rtc'],
            [{ ...RTC, rtc: false }, 'sync'],
        ] as const) {
            loadModel(loaded);
            if (loaded.rtc) {
                const note =
                    loaded.backend === 'torch' ? /PyTorch checkpoint Studio cannot check/ : /runs only with RTC/;
                expect(screen.getByText(note)).toBeInTheDocument();
            }
            const found = await options();
            const off = loaded.rtc ? ['Synchronous', 'Asynchronous'] : ['Real-time chunking'];
            for (const [name, option] of Object.entries(found)) {
                expect(option.getAttribute('aria-disabled') === 'true').toBe(off.includes(name));
            }
            await clickPlay();
            expect(lastExecution().mode).toBe(expectedMode);
        }
    });

    it('persists chosen mode and RTC settings across remounts', async () => {
        const plain = renderPanel();
        fireEvent.click(await screen.findByRole('button', { name: /Execution/ }));
        fireEvent.click(await screen.findByRole('option', { name: /^Asynchronous/ }));
        plain.unmount();

        const plainAgain = renderPanel();
        expect(await screen.findByRole('button', { name: /Execution/ })).toHaveTextContent('Asynchronous');
        plainAgain.unmount();

        model = RTC;
        const rtcFirst = renderPanel();
        const horizon = await screen.findByRole('slider', { name: 'Guided actions (horizon)' });
        fireEvent.keyDown(horizon, { key: 'Home' });
        fireEvent.keyDown(horizon, { key: 'ArrowRight' });
        const guidance = screen.getByRole('slider', { name: 'Guidance weight' });
        fireEvent.keyDown(guidance, { key: 'Home' });
        fireEvent.keyDown(guidance, { key: 'ArrowRight' });
        rtcFirst.unmount();

        renderPanel();
        expect(await screen.findByRole('slider', { name: 'Guided actions (horizon)' })).toHaveValue('2');
        expect(screen.getByRole('slider', { name: 'Guidance weight' })).toHaveValue('0.5');
        await clickPlay();
        expect(lastExecution()).toEqual(
            expect.objectContaining({ mode: 'rtc', execution_horizon: 2, max_guidance_weight: 0.5 })
        );
    });

    it('runs a multi-task model on one of its tasks, without free text', async () => {
        renderPanel();

        expect(screen.queryByRole('textbox', { name: 'Task' })).not.toBeInTheDocument();
        await clickPlay();

        expect(send).toHaveBeenCalledWith(
            expect.objectContaining({ control: expect.objectContaining({ type: 'model', task: 'pick' }) })
        );
    });
});
