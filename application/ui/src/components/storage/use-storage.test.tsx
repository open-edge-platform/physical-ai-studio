// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { startTransition, StrictMode, Suspense, useState } from 'react';

import { toast } from '@geti-ui/ui';
import { rs } from '@rstest/core';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';

import { render, renderHook } from '../../test-utils/render';
import { parseString } from './browser-storage';
import { useLocalStorage, useSessionStorage, useStorageWarning } from './use-storage';

const parseNumber = (value: unknown) => (typeof value === 'number' ? value : undefined);
const blocked = () => {
    throw new DOMException('blocked', 'SecurityError');
};

describe.each([
    ['localStorage', useLocalStorage],
    ['sessionStorage', useSessionStorage],
] as const)('%s hook', (type, useStoredValue) => {
    afterEach(() => {
        rs.restoreAllMocks();
        window.localStorage.clear();
        window.sessionStorage.clear();
    });

    it('uses the default without persisting it and reads saved state on remount', () => {
        const first = renderHook(() => useStoredValue('test', 30, parseNumber));
        expect(first.result.current[0]).toBe(30);
        expect(window[type].length).toBe(0);
        act(() => first.result.current[1](40));
        expect(first.result.current[0]).toBe(40);
        expect(window[type].getItem('physicalai:test')).toBe('40');
        first.unmount();
        const second = renderHook(() => useStoredValue('test', 30, parseNumber));
        expect(second.result.current[0]).toBe(40);
    });

    it('persists batched functional updates once, outside state updaters', () => {
        const setItem = rs.spyOn(Storage.prototype, 'setItem');
        const { result } = renderHook(() => useStoredValue('test', 0, parseNumber), { wrapper: StrictMode });
        act(() => {
            result.current[1]((value) => value + 1);
            result.current[1]((value) => value + 1);
        });
        expect(result.current[0]).toBe(2);
        expect(window[type].getItem('physicalai:test')).toBe('2');
        expect(setItem).toHaveBeenCalledTimes(1);
    });

    it('reads a new key immediately and ignores callbacks retained by the old key', () => {
        window[type].setItem('physicalai:project-1', '10');
        window[type].setItem('physicalai:project-2', '20');
        let key = 'project-1';
        const { result, rerender } = renderHook(() => useStoredValue(key, 0, parseNumber));
        const oldSetter = result.current[1];
        key = 'project-2';
        rerender();
        expect(result.current[0]).toBe(20);
        act(() => oldSetter(99));
        expect(result.current[0]).toBe(20);
        act(() => result.current[1](25));
        expect(window[type].getItem('physicalai:project-1')).toBe('10');
        expect(window[type].getItem('physicalai:project-2')).toBe('25');
        key = 'project-1';
        rerender();
        expect(result.current[0]).toBe(10);
    });

    it('uses null for an unset preference without overloads or special serialization', () => {
        const { result } = renderHook(() => useStoredValue<string | null>('test', null, parseString));
        act(() => result.current[1]('camera'));
        act(() => result.current[1](null));
        expect(result.current[0]).toBeNull();
        expect(window[type].getItem('physicalai:test')).toBe('null');
    });

    it('does not re-read mounted state or synchronize independent consumers', () => {
        const first = renderHook(() => useStoredValue('test', 0, parseNumber));
        const second = renderHook(() => useStoredValue('test', 0, parseNumber));
        const setter = first.result.current[1];
        act(() => first.result.current[1](1));
        second.rerender();
        expect(second.result.current[0]).toBe(0);
        window[type].setItem('physicalai:test', '99');
        first.rerender();
        expect(first.result.current[0]).toBe(1);
        expect(first.result.current[1]).toBe(setter);
    });

    it('keeps state usable when reads and writes fail', () => {
        rs.spyOn(Storage.prototype, 'getItem').mockImplementation(blocked);
        rs.spyOn(Storage.prototype, 'setItem').mockImplementation(blocked);
        rs.spyOn(Storage.prototype, 'removeItem').mockImplementation(blocked);
        const { result } = renderHook(() => useStoredValue<string | null>('test', null, parseString));
        expect(result.current[2]).toBe(true);
        act(() => result.current[1]('new value'));
        expect(result.current[0]).toBe('new value');
        act(() => result.current[1](null));
        expect(result.current[0]).toBeNull();
    });

    it('warns once after a failed write, not once per update or Strict Mode effect', () => {
        const notify = rs.spyOn(toast, 'info').mockReturnValue(rs.fn() as never);
        const { result } = renderHook(
            () => {
                const state = useStoredValue('test', 0, parseNumber);
                useStorageWarning(state[2], 'Storage unavailable');
                return state;
            },
            { wrapper: StrictMode }
        );
        expect(notify).not.toHaveBeenCalled();
        rs.spyOn(Storage.prototype, 'setItem').mockImplementation(blocked);
        act(() => result.current[1](1));
        act(() => result.current[1](2));
        expect(result.current[0]).toBe(2);
        expect(notify).toHaveBeenCalledTimes(1);
    });

    it('keeps the visible project editable while the next project is suspended', async () => {
        let finish = () => {};
        let attempted = false;
        let loading = true;
        const pending = new Promise<void>((resolve) => {
            finish = resolve;
        });
        const Draft = ({ project }: { project: string }) => {
            const [value, setValue] = useStoredValue(project, 0, parseNumber);
            if (project === 'next' && loading) {
                attempted = true;
                throw pending;
            }
            return (
                <button onClick={() => setValue((current) => current + 1)}>
                    {project}: {value}
                </button>
            );
        };
        const App = () => {
            const [project, setProject] = useState('current');
            return (
                <>
                    <button onClick={() => startTransition(() => setProject('next'))}>Switch</button>
                    <Suspense fallback='Loading'>
                        <Draft project={project} />
                    </Suspense>
                </>
            );
        };
        render(<App />);
        fireEvent.click(screen.getByText('Switch'));
        await waitFor(() => expect(attempted).toBe(true));
        fireEvent.click(screen.getByRole('button', { name: 'current: 0' }));
        expect(screen.getByRole('button', { name: 'current: 1' })).toBeInTheDocument();
        expect(window[type].getItem('physicalai:current')).toBe('1');
        expect(window[type].getItem('physicalai:next')).toBeNull();
        await act(async () => {
            loading = false;
            finish();
        });
        expect(await screen.findByRole('button', { name: 'next: 0' })).toBeInTheDocument();
    });

    it('does not persist an edit from a suspended render that never commits', async () => {
        let attempted = false;
        const pending = new Promise<void>(() => {});
        const Draft = () => {
            const [value, setValue] = useStoredValue('test', 0, parseNumber);
            if (value === 1) {
                attempted = true;
                throw pending;
            }
            return (
                <>
                    <button onClick={() => startTransition(() => setValue(1))}>Suspend</button>
                    <button onClick={() => setValue(2)}>Commit {value}</button>
                </>
            );
        };
        render(
            <Suspense fallback='Loading'>
                <Draft />
            </Suspense>
        );
        fireEvent.click(screen.getByText('Suspend'));
        await waitFor(() => expect(attempted).toBe(true));
        expect(window[type].getItem('physicalai:test')).toBeNull();
        fireEvent.click(screen.getByText('Commit 0'));
        expect(window[type].getItem('physicalai:test')).toBe('2');
    });
});
