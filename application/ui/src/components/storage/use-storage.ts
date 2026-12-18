// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { Dispatch, SetStateAction, useCallback, useEffect, useRef, useState } from 'react';

import { toast } from '@geti-ui/ui';

import { localStorageStore, sessionStorageStore, StorageParser } from './browser-storage';

/**
 * Read once per key, then keep the mounted UI authoritative even when persistence fails.
 * These hooks do not subscribe to other tabs or other consumers of the same key.
 * React owns the update queue; only committed edits are persisted. Defaults are not written.
 */
const useStorage = <T>(store: typeof localStorageStore, key: string, defaultValue: T, parse: StorageParser<T>) => {
    const read = () => {
        const { value, failed } = store.getItem(key, parse);
        return { key, value: value === undefined ? defaultValue : value, failed, edited: false };
    };
    const [opened, setOpened] = useState(read);
    if (opened.key !== key) {
        setOpened(read());
    }

    const setValue: Dispatch<SetStateAction<T>> = useCallback(
        (action) =>
            setOpened((previous) => {
                if (previous.key !== key) return previous;
                const value = action instanceof Function ? action(previous.value) : action;
                return Object.is(value, previous.value) ? previous : { ...previous, value, edited: true };
            }),
        [key]
    );

    useEffect(() => {
        if (opened.edited && !store.setItem(opened.key, opened.value)) {
            setOpened((previous) => (previous.failed ? previous : { ...previous, failed: true }));
        }
    }, [store, opened.key, opened.value, opened.edited]);

    return [opened.value, setValue, opened.failed] as const;
};

export const useLocalStorage = <T>(key: string, defaultValue: T, parse: StorageParser<T>) =>
    useStorage(localStorageStore, key, defaultValue, parse);

export const useSessionStorage = <T>(key: string, defaultValue: T, parse: StorageParser<T>) =>
    useStorage(sessionStorageStore, key, defaultValue, parse);

/** Warn once per mounted workspace, without coupling imperative storage access to the UI. */
export const useStorageWarning = (failed: boolean, message: string) => {
    const warned = useRef(false);
    useEffect(() => {
        if (failed && !warned.current) {
            warned.current = true;
            toast.info(message);
        }
    }, [failed, message]);
};
