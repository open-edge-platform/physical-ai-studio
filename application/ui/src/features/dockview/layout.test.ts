// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it, rs } from '@rstest/core';
import type { DockviewApi } from 'dockview-react';

import { createDockPanelSync, DockPanelSpec, syncDockPanels } from './layout';

const panel = (id: string, column: DockPanelSpec['column'] = 'camera'): DockPanelSpec => ({
    id,
    title: id,
    component: column === 'camera' ? 'camera' : 'follower',
    params: { id },
    column,
});

/** The parts of Dockview the reconciliation uses: its panels and the way panels are added and removed. */
const createApi = () => {
    const panels = new Map<string, { id: string }>();
    const removeListeners = new Set<(panel: { id: string }) => void>();
    const addPanel = rs.fn((options: { id: string }) => {
        const created = { id: options.id };
        panels.set(options.id, created);
        return created;
    });
    const removePanel = rs.fn((removed: { id: string }) => {
        if (!panels.delete(removed.id)) {
            return;
        }
        removeListeners.forEach((listener) => listener(removed));
    });
    return {
        api: {
            get panels() {
                return [...panels.values()];
            },
            addPanel,
            removePanel,
            onDidRemovePanel: (listener: (panel: { id: string }) => void) => {
                removeListeners.add(listener);
                return { dispose: () => removeListeners.delete(listener) };
            },
        } as unknown as DockviewApi,
        addPanel,
        removePanel,
    };
};

describe('syncDockPanels', () => {
    it('puts cameras in a left column and followers in a full-height right column', () => {
        const { api, addPanel } = createApi();

        syncDockPanels(api, [panel('camera-1'), panel('camera-2'), panel('follower-1', 'follower')]);

        expect(addPanel.mock.calls.map(([options]) => options)).toEqual([
            expect.not.objectContaining({ position: expect.anything() }),
            expect.objectContaining({ id: 'camera-2', position: { direction: 'below', referencePanel: 'camera-1' } }),
            expect.objectContaining({ id: 'follower-1', position: { direction: 'right' } }),
        ]);
    });

    it('stacks later followers in the follower column', () => {
        const { api, addPanel } = createApi();

        syncDockPanels(api, [panel('camera-1'), panel('follower-1', 'follower'), panel('follower-2', 'follower')]);

        expect(addPanel).toHaveBeenLastCalledWith(
            expect.objectContaining({
                id: 'follower-2',
                position: { direction: 'below', referencePanel: 'follower-1' },
            })
        );
    });

    it('leaves the dock alone when the environment has not changed', () => {
        const { api, addPanel, removePanel } = createApi();
        const specs = [panel('camera-1'), panel('follower-1', 'follower')];
        syncDockPanels(api, specs);
        addPanel.mockClear();
        removePanel.mockClear();

        syncDockPanels(
            api,
            specs.map((spec) => ({ ...spec }))
        );

        expect(addPanel).not.toHaveBeenCalled();
        expect(removePanel).not.toHaveBeenCalled();
    });

    it('adds and removes only the panels whose availability changed', () => {
        const { api, addPanel, removePanel } = createApi();
        syncDockPanels(api, [panel('camera-1'), panel('camera-2'), panel('follower-1', 'follower')]);
        addPanel.mockClear();

        syncDockPanels(api, [panel('camera-1'), panel('camera-3'), panel('follower-1', 'follower')]);

        expect(removePanel.mock.calls.map(([removed]) => removed.id)).toEqual(['camera-2']);
        expect(addPanel).toHaveBeenCalledTimes(1);
        expect(addPanel).toHaveBeenCalledWith(
            expect.objectContaining({ id: 'camera-3', position: { direction: 'below', referencePanel: 'camera-1' } })
        );
    });
});

describe('createDockPanelSync', () => {
    it('does not bring back a panel the user closed when the environment updates', () => {
        const { api, addPanel } = createApi();
        const dock = createDockPanelSync(api);
        const specs = [panel('camera-1'), panel('camera-2'), panel('follower-1', 'follower')];
        dock.sync(specs);

        const removed = api.panels.find((candidate) => candidate.id === 'camera-2');
        if (!removed) {
            throw new Error('camera-2 was not added');
        }
        api.removePanel(removed);
        addPanel.mockClear();
        dock.sync(specs.map((spec) => ({ ...spec })));

        expect(addPanel).not.toHaveBeenCalled();
        expect(api.panels.map((candidate) => candidate.id)).not.toContain('camera-2');
    });

    it('still shows a panel again after its device left and returned to the environment', () => {
        const { api, addPanel } = createApi();
        const dock = createDockPanelSync(api);
        dock.sync([panel('camera-1'), panel('camera-2')]);

        dock.sync([panel('camera-1')]);
        addPanel.mockClear();
        dock.sync([panel('camera-1'), panel('camera-2')]);

        expect(addPanel).toHaveBeenCalledWith(expect.objectContaining({ id: 'camera-2' }));
    });
});
