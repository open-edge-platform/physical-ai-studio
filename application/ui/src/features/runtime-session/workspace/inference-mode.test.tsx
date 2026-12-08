import { useSyncExternalStore } from 'react';

import { rs } from '@rstest/core';
import { act, fireEvent, screen, within } from '@testing-library/react';

import { render } from '../../../test-utils/render';
import { InferenceMode } from './inference-mode';
import { InferenceSettingsProvider } from './inference-settings';

const send = rs.fn(async () => ({ ok: true }));
const ACT = { model_id: 'm', name: 'ACT', backend: 'torch', device: 'cpu', tasks: ['pick', 'place'] };
let model: Record<string, unknown> | null = ACT;
// The session state as a store, so a test can load another model into a mounted panel, as the session does.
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

// The panel as the workspace holds it: under the settings provider, in a project.
const renderPanel = () =>
    render(
        <InferenceSettingsProvider>
            <InferenceMode />
        </InferenceSettingsProvider>,
        { route: '/projects/p/inference', path: '/projects/:project_id/inference' }
    );

const chooseRtc = async () => {
    fireEvent.click(await screen.findByRole('button', { name: /Execution/ }));
    fireEvent.click(await screen.findByRole('option', { name: 'Real-time chunking (RTC)' }));
};

describe('InferenceMode', () => {
    beforeEach(() => {
        model = ACT;
        send.mockClear();
        // The settings are kept per project in session storage: each test starts from the defaults.
        window.sessionStorage.clear();
    });

    it('runs an RTC export with its horizon and guidance, and leaves the latency for RTC to measure', async () => {
        model = { model_id: 'p', name: 'pi05', backend: 'openvino', device: 'GPU', tasks: [], rtc: true };
        renderPanel();

        await chooseRtc();
        expect(screen.getByRole('slider', { name: 'Guided actions (horizon)' })).toBeInTheDocument();
        expect(screen.queryByRole('slider', { name: 'Expected inference latency' })).not.toBeInTheDocument();
        expect(screen.queryByRole('slider', { name: 'Request the next chunk at' })).not.toBeInTheDocument();
        fireEvent.click(screen.getByRole('button', { name: 'Play' }));

        expect(send).toHaveBeenCalledWith(
            expect.objectContaining({
                control: expect.objectContaining({
                    execution: expect.objectContaining({
                        mode: 'rtc',
                        execution_horizon: 25,
                        max_guidance_weight: 5,
                    }),
                }),
            })
        );
        expect(JSON.stringify(send.mock.calls)).not.toContain('latency');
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
        renderPanel();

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
        renderPanel();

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
        renderPanel();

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
        renderPanel();

        const picker = await screen.findByRole('button', { name: /Execution/ });
        expect(picker).toHaveTextContent('Real-time chunking (RTC)');
        // A graph export was checked against its manifest on load: no caveat.
        expect(
            screen.getByText("This export's manifest lists the RTC inputs, so it runs only with RTC.")
        ).toBeInTheDocument();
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
        renderPanel();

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
        renderPanel();
        await screen.findByRole('button', { name: /Execution/ });
        // Nothing loaded (an export the worker refused never is): nothing to play.
        expect(screen.getByRole('button', { name: 'Play' })).toBeDisabled();

        loadModel({ model_id: 'p', name: 'pi05', backend: 'openvino', device: 'CPU', tasks: [], rtc: true });
        fireEvent.click(screen.getByRole('button', { name: /Execution/ }));

        const sync = await screen.findByRole('option', { name: /^Synchronous/ });
        expect(sync).toHaveAttribute('aria-disabled', 'true');
        expect(sync).toHaveTextContent('Needs a model exported without RTC');
    });

    it('follows the loaded export when the same model switches between a plain and an RTC export', async () => {
        const plain = { model_id: 'p', name: 'pi05', backend: 'torch', device: 'CPU', tasks: [], rtc: false };
        const rtc = { ...plain, backend: 'openvino', rtc: true };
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
        const playedMode = () => {
            fireEvent.click(screen.getByRole('button', { name: 'Play' }));
            const sent = send.mock.calls.at(-1) as unknown as [{ control: { execution: { mode: string } } }];
            return sent[0].control.execution.mode;
        };
        model = plain;
        renderPanel();
        await screen.findByRole('button', { name: /Execution/ });

        for (const [loaded, mode] of [
            [plain, 'sync'],
            [rtc, 'rtc'],
            [plain, 'sync'],
        ] as const) {
            loadModel(loaded);
            const found = await options();
            const off = loaded.rtc ? ['Synchronous', 'Asynchronous'] : ['Real-time chunking'];
            for (const [name, option] of Object.entries(found)) {
                const disabled = off.includes(name);
                expect(option.getAttribute('aria-disabled') === 'true').toBe(disabled);
                if (disabled) {
                    const reason = loaded.rtc
                        ? 'Needs a model exported without RTC'
                        : 'Needs a model exported with RTC';
                    expect(option).toHaveTextContent(reason);
                }
            }
            expect(playedMode()).toBe(mode);
        }
    });

    it('runs a torch checkpoint whose manifest lists the RTC inputs only with RTC', async () => {
        model = {
            model_id: 't',
            name: 'torch with RTC metadata',
            backend: 'torch',
            device: 'CPU',
            tasks: [],
            rtc: true,
        };
        renderPanel();

        const picker = await screen.findByRole('button', { name: /Execution/ });
        expect(picker).toHaveTextContent('Real-time chunking');
        // The manifest decides, and a checkpoint cannot be checked against it: say so, and how to fix a wrong one.
        expect(
            screen.getByText(
                "This export's manifest lists the RTC inputs, so it runs only with RTC. " +
                    'For a PyTorch checkpoint Studio cannot check that the policy uses them; ' +
                    'if it was exported with RTC by mistake, export it again without RTC.'
            )
        ).toBeInTheDocument();
        fireEvent.click(picker);
        for (const name of ['Synchronous', 'Asynchronous']) {
            const option = await screen.findByRole('option', { name: new RegExp(`^${name}`) });
            expect(option).toHaveAttribute('aria-disabled', 'true');
            expect(option).toHaveTextContent('Needs a model exported without RTC');
        }
        fireEvent.click(screen.getByRole('option', { name: /^Real-time chunking/ }));
        fireEvent.click(screen.getByRole('button', { name: 'Play' }));

        expect(send).toHaveBeenCalledWith(
            expect.objectContaining({
                control: expect.objectContaining({ execution: expect.objectContaining({ mode: 'rtc' }) }),
            })
        );
    });

    it('keeps the chosen mode across a remount, as a mode switch does', async () => {
        const first = renderPanel();
        fireEvent.click(await screen.findByRole('button', { name: /Execution/ }));
        fireEvent.click(await screen.findByRole('option', { name: /^Asynchronous/ }));
        first.unmount();

        renderPanel();
        expect(await screen.findByRole('button', { name: /Execution/ })).toHaveTextContent('Asynchronous');
        fireEvent.click(screen.getByRole('button', { name: 'Play' }));

        expect(send).toHaveBeenCalledWith(
            expect.objectContaining({
                control: expect.objectContaining({ execution: expect.objectContaining({ mode: 'async' }) }),
            })
        );
    });

    it('keeps the RTC horizon and guidance across a remount, as a mode switch does', async () => {
        model = { model_id: 'p', name: 'pi05', backend: 'openvino', device: 'GPU', tasks: [], rtc: true };
        const first = renderPanel();
        await chooseRtc();
        const horizon = screen.getByRole('slider', { name: 'Guided actions (horizon)' });
        fireEvent.keyDown(horizon, { key: 'Home' });
        fireEvent.keyDown(horizon, { key: 'ArrowRight' });
        fireEvent.keyDown(horizon, { key: 'ArrowRight' });
        fireEvent.keyDown(horizon, { key: 'ArrowRight' });
        const guidance = screen.getByRole('slider', { name: 'Guidance weight' });
        fireEvent.keyDown(guidance, { key: 'Home' });
        fireEvent.keyDown(guidance, { key: 'ArrowRight' });
        fireEvent.keyDown(guidance, { key: 'ArrowRight' });
        fireEvent.keyDown(guidance, { key: 'ArrowRight' });
        fireEvent.keyDown(guidance, { key: 'ArrowRight' });
        first.unmount();

        renderPanel();
        expect(await screen.findByRole('slider', { name: 'Guided actions (horizon)' })).toHaveValue('4');
        expect(screen.getByRole('slider', { name: 'Guidance weight' })).toHaveValue('2');
        fireEvent.click(screen.getByRole('button', { name: 'Play' }));

        expect(send).toHaveBeenCalledWith(
            expect.objectContaining({
                control: expect.objectContaining({
                    execution: expect.objectContaining({ mode: 'rtc', execution_horizon: 4, max_guidance_weight: 2 }),
                }),
            })
        );
    });

    it('clamps a kept horizon to a short-chunk export without lowering it for the next export', async () => {
        const rtcModel = { model_id: 'p', name: 'pi05', backend: 'openvino', device: 'GPU', tasks: [], rtc: true };
        model = { ...rtcModel, rtc_max_horizon: 30 };
        renderPanel();
        await chooseRtc();
        const horizon = () => screen.getByRole('slider', { name: 'Guided actions (horizon)' });
        fireEvent.keyDown(horizon(), { key: 'End' });
        expect(horizon()).toHaveValue('30');

        loadModel({ ...rtcModel, model_id: 's', rtc_max_horizon: 5 });
        expect(horizon()).toHaveValue('5');

        loadModel({ ...rtcModel, rtc_max_horizon: 30 });
        expect(horizon()).toHaveValue('30');
    });

    it('runs a multi-task model on one of its tasks, without free text', async () => {
        renderPanel();

        expect(screen.queryByRole('textbox', { name: 'Task' })).not.toBeInTheDocument();
        fireEvent.click(await screen.findByRole('button', { name: 'Play' }));

        expect(send).toHaveBeenCalledWith(
            expect.objectContaining({ control: expect.objectContaining({ type: 'model', task: 'pick' }) })
        );
    });
});
