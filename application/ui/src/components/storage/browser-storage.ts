// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

export type StorageParser<T> = (value: unknown) => T | undefined;

export const parseString: StorageParser<string> = (value) =>
    typeof value === 'string' && value !== '' ? value : undefined;
export const parseBoolean: StorageParser<boolean> = (value) => (typeof value === 'boolean' ? value : undefined);

const storageKey = (key: string) => `physicalai:${key}`;

const createBrowserStorage = (type: 'localStorage' | 'sessionStorage') => {
    const removeItem = (key: string): boolean => {
        try {
            window[type].removeItem(storageKey(key));
            return true;
        } catch {
            return false;
        }
    };

    return {
        getItem: <T>(key: string, parse: StorageParser<T>) => {
            let raw: string | null;
            try {
                raw = window[type].getItem(storageKey(key));
            } catch {
                return { value: undefined, failed: true };
            }
            try {
                return { value: raw === null ? undefined : parse(JSON.parse(raw)), failed: false };
            } catch {
                // Reads stay side-effect free, including during abandoned React renders.
                return { value: undefined, failed: false };
            }
        },
        setItem: (key: string, value: unknown): boolean => {
            try {
                const raw = JSON.stringify(value);
                if (raw === undefined) throw new TypeError('Storage values must be JSON serializable');
                window[type].setItem(storageKey(key), raw);
                return true;
            } catch {
                // Do not let a value we failed to replace reappear on the next mount.
                removeItem(key);
                return false;
            }
        },
        removeItem,
    };
};

/** Safe imperative access for route loaders and other non-React callers. Keys omit the app prefix. */
export const localStorageStore = createBrowserStorage('localStorage');
export const sessionStorageStore = createBrowserStorage('sessionStorage');
