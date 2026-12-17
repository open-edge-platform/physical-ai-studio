// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useSyncExternalStore } from 'react';

import { toast } from '@geti-ui/ui';
import { afterEach, beforeEach, describe, expect, it, rs } from '@rstest/core';
import { act, fireEvent, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';
import { useNavigate } from 'react-router';

import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { render } from '../../../test-utils/render';
import { SessionWorkspace } from './session-workspace';

// model-c was trained on another dataset with the same default task as model-a; model-m only
// takes a fixed set of tasks, which its dataset's default is not one of.
const DEFAULT_TASKS: Record<string, string> = {
    'model-a': 'Pick the cube',
    'model-b': 'Sort the bucket',
    'model-c': 'Pick the cube',
    'model-m': 'Do something else',
};
const FIXED_TASKS: Record<string, string[]> = { 'model-m': ['pick', 'place'] };
const TYPED = 'Put the red cube in the bucket';

const send = rs.fn(async () => ({ ok: true }));

// The loaded model, swappable while the workspace stays mounted.
let modelId = 'model-a';
const listeners = new Set<() => void>();
const swapModel = (id: string) => {
    modelId = id;
    listeners.forEach((listener) => listener());
};
const useModelId = () =>
    useSyncExternalStore(
        (listener) => {
            listeners.add(listener);
            return () => listeners.delete(listener);
        },
        () => modelId
    );

rs.mock('../session-viewer', () => ({ SessionViewer: () => <div>Viewer</div> }));
rs.mock('./parts-panel', () => ({ PartsPanel: () => null }));
rs.mock('./record-mode', () => ({ RecordMode: () => <div>Record panel</div> }));

rs.mock('../runtime-session-provider', () => ({
    ERROR_TOAST: {},
    failureOf: () => null,
    useRuntimeSession: () => {
        const model_id = useModelId();
        return {
            state: {
                environment: { name: 'Bench', cameras: [] },
                dataset: { is_recording: false },
                model: {
                    model_id,
                    name: model_id,
                    backend: 'torch',
                    device: 'cpu',
                    tasks: FIXED_TASKS[model_id] ?? [],
                },
            },
            statuses: {},
            send,
        };
    },
}));

/** The datasets whose default task the backend has served, in order. */
let served: string[] = [];
/** The datasets whose default task failed to fetch, in order. */
let failed: string[] = [];
/** How the next request for a dataset's default task goes: fails, waits for a release, or is served. */
let nextDataset: 'fail' | Promise<void> | null = null;

/** How the next request for a model fails, or waits for a release; served otherwise. */
let nextModel: 'fail' | Promise<void> | null = null;
/** How each request for a model went, in order: failed, still in flight, or served. */
let modelRequests: Array<{ model_id: string; outcome: 'failed' | 'in flight' | 'served' }> = [];

const mockModels = () =>
    server.use(
        http.get('/api/models/{model_id}', async ({ params }) => {
            const request = { model_id: String(params.model_id), outcome: 'in flight' as const };
            const record = (outcome: (typeof modelRequests)[number]['outcome']) =>
                (modelRequests = [...modelRequests.filter((entry) => entry !== request), { ...request, outcome }]);
            const next = nextModel;
            nextModel = null;
            if (next === 'fail') {
                record('failed');
                return HttpResponse.json({ message: 'unavailable' }, { status: 503 }) as never;
            }
            modelRequests.push(request);
            await next;
            record('served');
            return HttpResponse.json({
                model: { id: params.model_id, dataset_id: `dataset-of-${params.model_id}` },
            }) as never;
        }),
        http.get('/api/dataset/{dataset_id}', async ({ params }) => {
            const dataset_id = String(params.dataset_id);
            const next = nextDataset;
            nextDataset = null;
            if (next === 'fail') {
                failed.push(dataset_id);
                return HttpResponse.json({ message: 'unavailable' }, { status: 503 }) as never;
            }
            await next;
            served.push(dataset_id);
            return HttpResponse.json({
                id: dataset_id,
                default_task: DEFAULT_TASKS[dataset_id.replace('dataset-of-', '')],
            }) as never;
        })
    );

/** Opens another project in place, as a link in the app would: the workspace stays mounted. */
const GoToProject = ({ project_id }: { project_id: string }) => {
    const navigate = useNavigate();
    return <button onClick={() => navigate(`/projects/${project_id}/inference`)}>Open {project_id}</button>;
};

const renderWorkspace = (project_id = 'project-1') =>
    render(
        <>
            <SessionWorkspace initialMode='inference' cancelHref='/' />
            <GoToProject project_id='project-2' />
        </>,
        { route: `/projects/${project_id}/inference`, path: '/projects/:project_id/inference' }
    );

type Scope = Pick<typeof screen, 'findByRole'>;

const taskBox = (scope: Scope = screen) => scope.findByRole('textbox', { name: 'Task' });

const pick = async (label: RegExp, option: string) => {
    const user = userEvent.setup();
    await user.click(await screen.findByRole('button', { name: label }));
    await user.click(await screen.findByRole('option', { name: option }));
};

const switchMode = async (option: 'Record' | 'Inference') => {
    await pick(/Mode/, option);
};

const setSlider = async (name: string, value: number, scope: Scope = screen) => {
    fireEvent.change(await scope.findByRole('slider', { name }), { target: { value: String(value) } });
};

/** Load ``id`` and wait until its default task has been served and rendered. */
const loadModel = async (id: string) => {
    const before = served.length;
    act(() => swapModel(id));
    // A default served earlier comes from the cache; wait for the new one only.
    if (!served.includes(`dataset-of-${id}`)) {
        await waitFor(() => expect(served.slice(before)).toContain(`dataset-of-${id}`));
    }
    await act(async () => {});
};

/** The model control the next Play sends. */
const played = async () => {
    send.mockClear();
    fireEvent.click(await screen.findByRole('button', { name: 'Play' }));
    await waitFor(() => expect(send).toHaveBeenCalled());
    const [command] = send.mock.calls.at(-1) as unknown as [{ control: unknown }];
    return command.control;
};

const storeSettings = (values: Record<string, unknown>) =>
    window.sessionStorage.setItem('physicalai:inferenceSettings:project-1', JSON.stringify(values));

beforeEach(() => {
    window.localStorage.clear();
    window.sessionStorage.clear();
    modelId = 'model-a';
    served = [];
    failed = [];
    nextDataset = null;
    nextModel = null;
    modelRequests = [];
    mockModels();
});

afterEach(() => {
    send.mockClear();
});

describe('SessionWorkspace inference settings', () => {
    it('keeps the task and every execution setting across a switch to Record and back, and a reload', async () => {
        const first = renderWorkspace();
        await waitFor(async () => expect(await taskBox()).toHaveValue('Pick the cube'));

        fireEvent.change(await taskBox(), { target: { value: TYPED } });
        await pick(/Execution/, 'Asynchronous');
        await setSlider('Action rate', 15);
        await setSlider('Request the next chunk at', 0.2);

        await switchMode('Record');
        expect(await screen.findByText('Record panel')).toBeInTheDocument();
        await switchMode('Inference');

        const expected = { task: TYPED, hz: 15, execution: { mode: 'async', request_threshold: 0.2 } };
        expect(await taskBox()).toHaveValue(TYPED);
        expect(await played()).toMatchObject(expected);

        first.unmount();
        renderWorkspace();
        expect(await taskBox()).toHaveValue(TYPED);
        expect(await played()).toMatchObject(expected);
    });

    it('keeps a typed task when another model is loaded', async () => {
        renderWorkspace();
        await waitFor(async () => expect(await taskBox()).toHaveValue('Pick the cube'));

        fireEvent.change(await taskBox(), { target: { value: TYPED } });
        await loadModel('model-b');

        expect(await taskBox()).toHaveValue(TYPED);
    });

    it('keeps a model default that was run without editing when another model is loaded', async () => {
        renderWorkspace();
        await waitFor(async () => expect(await taskBox()).toHaveValue('Pick the cube'));

        await loadModel('model-b');

        expect(await taskBox()).toHaveValue('Pick the cube');
        expect(await played()).toMatchObject({ task: 'Pick the cube' });
    });

    it("fills a cleared task with the next model's default, also when it is the same text", async () => {
        renderWorkspace();
        await waitFor(async () => expect(await taskBox()).toHaveValue('Pick the cube'));
        // Clear it with model-a's default cached, then load model-c, whose default is the same text.
        await loadModel('model-c');
        await loadModel('model-a');
        fireEvent.change(await taskBox(), { target: { value: '' } });
        await loadModel('model-c');

        expect(await taskBox()).toHaveValue('Pick the cube');
    });

    it('keeps a cleared task cleared on a reload with the same model', async () => {
        const first = renderWorkspace();
        await waitFor(async () => expect(await taskBox()).toHaveValue('Pick the cube'));
        fireEvent.change(await taskBox(), { target: { value: '' } });
        first.unmount();

        served = [];
        renderWorkspace();
        await waitFor(() => expect(served).toContain('dataset-of-model-a'));
        await act(async () => {});

        expect(await taskBox()).toHaveValue('');
    });

    it("keeps each workspace's draft its own, and nothing in storage shared with other tabs", async () => {
        const tabA = renderWorkspace();
        const tabB = renderWorkspace();
        const a = within(tabA.container);
        const b = within(tabB.container);
        await waitFor(async () => expect(await taskBox(a)).toHaveValue('Pick the cube'));
        await waitFor(async () => expect(await taskBox(b)).toHaveValue('Pick the cube'));

        fireEvent.change(await taskBox(a), { target: { value: 'Stack the cups' } });
        fireEvent.change(await taskBox(b), { target: { value: TYPED } });
        await loadModel('model-b');

        expect(await taskBox(a)).toHaveValue('Stack the cups');
        expect(await taskBox(b)).toHaveValue(TYPED);
        // localStorage is shared by every tab of the origin; sessionStorage belongs to this tab.
        expect(window.localStorage.length).toBe(0);
    });

    it.each([
        { name: 'out of range', stored: { task: 5, mode: 'turbo', hz: 250, threshold: 1.5 } },
        { name: 'off the steps', stored: { mode: 'async', hz: 7, threshold: 0.33 } },
        { name: 'of the wrong type', stored: { task: ['x'], mode: 3, hz: '15', threshold: null } },
    ])('runs the defaults in place of stored values $name', async ({ stored }) => {
        storeSettings(stored);
        renderWorkspace();
        await waitFor(async () => expect(await taskBox()).toHaveValue('Pick the cube'));

        expect(await played()).toMatchObject({
            task: 'Pick the cube',
            hz: 30,
            execution: { mode: stored.mode === 'async' ? 'async' : 'sync', request_threshold: 0.5 },
        });
    });

    it('starts from the defaults when the stored settings are not JSON', async () => {
        window.sessionStorage.setItem('physicalai:inferenceSettings:project-1', '{not json');
        renderWorkspace();
        await waitFor(async () => expect(await taskBox()).toHaveValue('Pick the cube'));

        expect(await played()).toMatchObject({
            task: 'Pick the cube',
            hz: 30,
            execution: { mode: 'sync', request_threshold: 0.5 },
        });
    });

    it('defaults invalid fields without losing the valid task and execution settings', async () => {
        storeSettings({ task: TYPED, taskEdited: true, mode: 'async', hz: 7, threshold: 0.2 });
        renderWorkspace();
        expect(await taskBox()).toHaveValue(TYPED);
        expect(await played()).toMatchObject({
            task: TYPED,
            hz: 30,
            execution: { mode: 'async', request_threshold: 0.2 },
        });
    });

    it('persists an edited task and its ownership in one write', async () => {
        renderWorkspace();
        await waitFor(async () => expect(await taskBox()).toHaveValue('Pick the cube'));
        const write = rs.spyOn(Storage.prototype, 'setItem');
        try {
            fireEvent.change(await taskBox(), { target: { value: TYPED } });
            expect(write).toHaveBeenCalledTimes(1);
            expect(JSON.parse(write.mock.calls[0][1])).toMatchObject({ task: TYPED, taskEdited: true });
        } finally {
            write.mockRestore();
        }
    });

    it('keeps the settings of each project apart', async () => {
        const first = renderWorkspace('project-1');
        await waitFor(async () => expect(await taskBox()).toHaveValue('Pick the cube'));
        fireEvent.change(await taskBox(), { target: { value: TYPED } });
        await pick(/Execution/, 'Asynchronous');
        first.unmount();

        renderWorkspace('project-2');
        await waitFor(async () => expect(await taskBox()).toHaveValue('Pick the cube'));
        expect(await played()).toMatchObject({ task: 'Pick the cube', execution: { mode: 'sync' } });
    });

    it('keeps the task a fixed-task model picked by itself when a free-text model is loaded next', async () => {
        renderWorkspace();
        await waitFor(async () => expect(await taskBox()).toHaveValue('Pick the cube'));

        await loadModel('model-m');
        expect(await played()).toMatchObject({ task: 'pick' });
        await loadModel('model-b');

        expect(await taskBox()).toHaveValue('pick');
    });

    it('keeps a typed task over the one a fixed-task model picks by itself', async () => {
        renderWorkspace();
        await waitFor(async () => expect(await taskBox()).toHaveValue('Pick the cube'));
        fireEvent.change(await taskBox(), { target: { value: TYPED } });

        await loadModel('model-m');
        expect(await played()).toMatchObject({ task: 'pick' });
        await loadModel('model-b');

        expect(await taskBox()).toHaveValue(TYPED);
    });

    it("fills the task once a model's default task can be fetched after a failed fetch", async () => {
        nextDataset = 'fail';
        const first = renderWorkspace();
        await waitFor(async () => expect(await screen.findByRole('textbox', { name: 'Task' })).toBeInTheDocument());
        await act(async () => {});
        expect(await taskBox()).toHaveValue('');
        first.unmount();

        renderWorkspace();
        await waitFor(async () => expect(await taskBox()).toHaveValue('Pick the cube'));
    });

    it('says once that the settings will not be kept when the browser blocks storage', async () => {
        const blocked = () => {
            throw new DOMException('blocked', 'SecurityError');
        };
        const getItem = rs.spyOn(Storage.prototype, 'getItem').mockImplementation(blocked);
        const setItem = rs.spyOn(Storage.prototype, 'setItem').mockImplementation(blocked);
        const notify = rs.spyOn(toast, 'info').mockReturnValue(rs.fn() as never);
        try {
            renderWorkspace();
            await waitFor(async () => expect(await taskBox()).toHaveValue('Pick the cube'));
            fireEvent.change(await taskBox(), { target: { value: TYPED } });
            await setSlider('Action rate', 15);
            await switchMode('Record');
            await switchMode('Inference');

            // The settings still hold on this page.
            expect(await played()).toMatchObject({ task: TYPED, hz: 15 });
            expect(notify).toHaveBeenCalledTimes(1);
            expect(String(notify.mock.calls[0][0])).toMatch(/not be kept/);
        } finally {
            getItem.mockRestore();
            setItem.mockRestore();
            notify.mockRestore();
        }
    });

    it('keeps the draft on the page over older stored values when storing fails', async () => {
        storeSettings({ task: 'Stored earlier', hz: 20 });
        const setItem = rs.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
            throw new DOMException('full', 'QuotaExceededError');
        });
        const notify = rs.spyOn(toast, 'info').mockReturnValue(rs.fn() as never);
        try {
            renderWorkspace();
            expect(await taskBox()).toHaveValue('Stored earlier');
            fireEvent.change(await taskBox(), { target: { value: TYPED } });
            await setSlider('Action rate', 15);
            await loadModel('model-b');
            await switchMode('Record');
            await switchMode('Inference');

            expect(await taskBox()).toHaveValue(TYPED);
            expect(await played()).toMatchObject({ task: TYPED, hz: 15 });
            expect(notify).toHaveBeenCalledTimes(1);
        } finally {
            setItem.mockRestore();
            notify.mockRestore();
        }
    });

    it("fills a cleared task again when its model comes back after another model's default failed to fetch", async () => {
        renderWorkspace();
        await waitFor(async () => expect(await taskBox()).toHaveValue('Pick the cube'));
        fireEvent.change(await taskBox(), { target: { value: '' } });

        nextDataset = 'fail';
        act(() => swapModel('model-b'));
        await waitFor(() => expect(failed).toContain('dataset-of-model-b'));
        await act(async () => {});
        expect(await taskBox()).toHaveValue('');
        await loadModel('model-a');

        expect(await taskBox()).toHaveValue('Pick the cube');
    });

    it.each([
        { name: 'fails', next: (): typeof nextModel => 'fail', outcome: 'failed' as const },
        {
            name: 'is still loading',
            next: (): typeof nextModel => new Promise(() => {}),
            outcome: 'in flight' as const,
        },
    ])(
        "fills a cleared task again when its model comes back while another model's details $name",
        async ({ next, outcome }) => {
            renderWorkspace();
            await waitFor(async () => expect(await taskBox()).toHaveValue('Pick the cube'));
            fireEvent.change(await taskBox(), { target: { value: '' } });

            nextModel = next();
            act(() => swapModel('model-b'));
            // model-b's details have failed, or are still being fetched, before model-a comes back.
            await waitFor(() => expect(modelRequests).toContainEqual({ model_id: 'model-b', outcome }));
            await act(async () => {
                await new Promise((resolve) => setTimeout(resolve, 0));
            });
            expect(modelRequests).toContainEqual({ model_id: 'model-b', outcome });
            expect(await taskBox()).toHaveValue('');
            await loadModel('model-a');

            expect(await taskBox()).toHaveValue('Pick the cube');
        }
    );

    it('starts from the other project’s settings when another project opens in place', async () => {
        renderWorkspace('project-1');
        await waitFor(async () => expect(await taskBox()).toHaveValue('Pick the cube'));
        fireEvent.change(await taskBox(), { target: { value: TYPED } });
        await setSlider('Action rate', 15);

        fireEvent.click(screen.getByRole('button', { name: 'Open project-2' }));

        await waitFor(async () => expect(await taskBox()).toHaveValue('Pick the cube'));
        expect(await played()).toMatchObject({ task: 'Pick the cube', hz: 30 });
        expect(
            JSON.parse(window.sessionStorage.getItem('physicalai:inferenceSettings:project-1') ?? '{}')
        ).toMatchObject({ task: TYPED });
        expect(
            JSON.parse(window.sessionStorage.getItem('physicalai:inferenceSettings:project-2') ?? '{}')
        ).not.toMatchObject({ task: TYPED });
    });

    it('drops a stored value it could not replace, so a later workspace does not bring it back', async () => {
        storeSettings({ task: 'Stored earlier' });
        const setItem = rs.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
            throw new DOMException('full', 'QuotaExceededError');
        });
        const notify = rs.spyOn(toast, 'info').mockReturnValue(rs.fn() as never);
        try {
            const first = renderWorkspace();
            expect(await taskBox()).toHaveValue('Stored earlier');
            fireEvent.change(await taskBox(), { target: { value: TYPED } });
            first.unmount();
        } finally {
            setItem.mockRestore();
            notify.mockRestore();
        }

        renderWorkspace();
        await waitFor(async () => expect(await taskBox()).toHaveValue('Pick the cube'));
    });

    it('says in each workspace that its settings will not be kept', async () => {
        const blocked = () => {
            throw new DOMException('blocked', 'SecurityError');
        };
        const getItem = rs.spyOn(Storage.prototype, 'getItem').mockImplementation(blocked);
        const setItem = rs.spyOn(Storage.prototype, 'setItem').mockImplementation(blocked);
        const notify = rs.spyOn(toast, 'info').mockReturnValue(rs.fn() as never);
        try {
            const first = renderWorkspace();
            await waitFor(async () => expect(await taskBox()).toHaveValue('Pick the cube'));
            await waitFor(() => expect(notify).toHaveBeenCalledTimes(1));
            first.unmount();

            renderWorkspace();
            await waitFor(async () => expect(await taskBox()).toHaveValue('Pick the cube'));
            await waitFor(() => expect(notify).toHaveBeenCalledTimes(2));
        } finally {
            getItem.mockRestore();
            setItem.mockRestore();
            notify.mockRestore();
        }
    });
});
