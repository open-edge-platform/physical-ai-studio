// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

// Temporary storage migration. Remove this file and its import in index.tsx after the rollout.
// It runs before the router starts; successful copies remove their old keys, so reloads are safe.
export const migrateBrowserStorage = () => {
    for (const type of ['localStorage', 'sessionStorage'] as const) {
        try {
            const storage = window[type];
            const drafts = new Map<string, { values: Record<string, unknown>; keys: string[] }>();
            const move = (key: string, value: unknown, oldKeys: string[]) => {
                try {
                    const destination = `physicalai:${key}`;
                    if (oldKeys.includes(destination) || storage.getItem(destination) === null) {
                        storage.setItem(destination, JSON.stringify(value));
                    }
                    oldKeys.filter((oldKey) => oldKey !== destination).forEach((oldKey) => storage.removeItem(oldKey));
                } catch {
                    // Keep the source if copying fails; the next page load can retry.
                }
            };

            for (const key of Object.keys(storage)) {
                const raw = storage.getItem(key);
                if (raw === null) continue;
                const inference =
                    // eslint-disable-next-line max-len
                    /^physicalai:inferenceSettings:(.+):(task|taskEdited|modelId|fillPending|mode|threshold|hz|horizon|guidance)$/.exec(
                        key
                    );
                if (inference) {
                    const [, project, field] = inference;
                    const draft = drafts.get(project) ?? { values: {}, keys: [] };
                    try {
                        draft.values[field] = JSON.parse(raw);
                    } catch {
                        // Other valid fields in this draft still migrate.
                    }
                    draft.keys.push(key);
                    drafts.set(project, draft);
                } else if (/^physicalai:(lastDataset|thumbnailCamera):/.test(key)) {
                    try {
                        const parsed: unknown = JSON.parse(raw);
                        if (typeof parsed === 'string' || parsed === null) continue;
                    } catch {
                        // Legacy string preferences are not JSON encoded yet.
                    }
                    move(key.slice('physicalai:'.length), raw, [key]);
                } else if (key.startsWith('simulation-scene:')) {
                    move(key, raw, [key]);
                } else if (key.startsWith('simulation-cameras-dismissed:')) {
                    move(key, raw === '1', [key]);
                } else if (/^physicalai:featureFlags:|^physicalai\.pending-recorded-episodes:/.test(key)) {
                    try {
                        move(key.replace(/^physicalai[:.]/, ''), JSON.parse(raw), [key]);
                    } catch {
                        // Ignore malformed legacy JSON.
                    }
                }
            }
            for (const [project, draft] of drafts) {
                move(`inferenceSettings:${project}`, draft.values, draft.keys);
            }
        } catch {
            // Blocked browser storage must not stop application startup.
        }
    }
};

migrateBrowserStorage();
