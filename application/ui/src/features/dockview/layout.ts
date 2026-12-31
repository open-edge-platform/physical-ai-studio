// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import type { DockviewApi, IDockviewPanel } from 'dockview-react';

/** A panel the current environment can show. ``column`` groups panels into the default columns. */
export interface DockPanelSpec {
    id: string;
    title: string;
    component: string;
    params: Record<string, unknown>;
    column: 'camera' | 'follower';
}

const addPanel = (api: DockviewApi, panel: DockPanelSpec, specs: DockPanelSpec[]): IDockviewPanel => {
    const firstInColumn = specs.find(
        (candidate) =>
            candidate.column === panel.column &&
            candidate.id !== panel.id &&
            api.panels.some((existing) => existing.id === candidate.id)
    );

    if (firstInColumn) {
        return api.addPanel({
            ...panel,
            position: { direction: 'below', referencePanel: firstInColumn.id },
        });
    }

    if (api.panels.length === 0) {
        return api.addPanel(panel);
    }

    // A new column spans the whole dock, rather than splitting whichever row happened to be active.
    return api.addPanel({
        ...panel,
        position: { direction: panel.column === 'camera' ? 'left' : 'right' },
    });
};

/**
 * Reconcile the dock with the panels the environment can show, keeping the arrangement of panels
 * that are already open. Cameras and followers without a column of their own get one on the left
 * and right respectively.
 */
export const syncDockPanels = (api: DockviewApi, specs: DockPanelSpec[]) => {
    specs.forEach((panel) => {
        if (!api.panels.some((existing) => existing.id === panel.id)) {
            addPanel(api, panel, specs);
        }
    });

    const available = new Set(specs.map((panel) => panel.id));
    api.panels.filter((panel) => !available.has(panel.id)).forEach((panel) => api.removePanel(panel));
};

/**
 * Reconciles a dock without bringing back panels the user closed. Only environment changes call
 * ``sync``; a removal made anywhere else is the user closing the panel.
 */
export const createDockPanelSync = (api: DockviewApi) => {
    const closed = new Set<string>();
    let syncing = false;

    const subscription = api.onDidRemovePanel((panel) => {
        if (!syncing) {
            closed.add(panel.id);
        }
    });

    return {
        sync: (specs: DockPanelSpec[]) => {
            syncing = true;
            try {
                syncDockPanels(
                    api,
                    specs.filter((panel) => !closed.has(panel.id))
                );
            } finally {
                syncing = false;
            }
        },
        dispose: () => subscription.dispose(),
    };
};
