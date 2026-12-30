// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it, rs } from '@rstest/core';
import type { DockviewApi } from 'dockview-react';

import { DockPanelSpec, syncDockPanels } from './layout';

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
    const addPanel = rs.fn((options: { id: string }) => {
        const created = { id: options.id };
        panels.set(options.id, created);
        return created;
    });
    const removePanel = rs.fn((removed: { id: string }) => {
        panels.delete(removed.id);
    });
    return {
        api: {
            get panels() {
                return [...panels.values()];
            },
            addPanel,
            removePanel,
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
