// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { act, renderHook } from '@testing-library/react';

import { DEFAULT_SETTINGS, resetAlignmentMemory, useCameraAlignment } from './alignment-settings';
import { sobelEdges } from './reference-image';

describe('camera alignment settings', () => {
    beforeEach(() => {
        window.localStorage.clear();
        resetAlignmentMemory();
    });

    it('keeps the reference and opacity per camera across a reload, but never the overlay being shown', () => {
        const first = renderHook(() => useCameraAlignment('p1', 'overview'));
        expect(first.result.current.visible).toBe(false);
        act(() => {
            first.result.current.update({ reference: 'data:image/jpeg;base64,xx', opacity: 0.3, mode: 'edges' });
            first.result.current.setVisible(true);
        });
        expect(first.result.current.visible).toBe(true);
        first.unmount();

        resetAlignmentMemory(); // a page reload: only local storage is left
        const reloaded = renderHook(() => useCameraAlignment('p1', 'overview'));
        expect(reloaded.result.current.settings).toMatchObject({ opacity: 0.3, mode: 'edges' });
        expect(reloaded.result.current.settings.reference).toBe('data:image/jpeg;base64,xx');
        expect(reloaded.result.current.visible).toBe(false);

        const other = renderHook(() => useCameraAlignment('p1', 'gripper'));
        expect(other.result.current.settings.reference).toBeNull();
    });

    it('keeps projects apart and falls back to the defaults on unreadable storage', () => {
        window.localStorage.setItem('studio.camera-alignment.p2.overview', '{not json');
        const broken = renderHook(() => useCameraAlignment('p2', 'overview'));
        expect(broken.result.current.settings).toEqual(DEFAULT_SETTINGS);

        const p1 = renderHook(() => useCameraAlignment('p1', 'overview'));
        act(() => p1.result.current.update({ opacity: 0.9 }));
        expect(broken.result.current.settings.opacity).toBe(DEFAULT_SETTINGS.opacity);
    });

    it('shares one camera’s settings between its views', () => {
        const a = renderHook(() => useCameraAlignment('p1', 'overview'));
        const b = renderHook(() => useCameraAlignment('p1', 'overview'));
        act(() => a.result.current.update({ opacity: 0.8 }));
        expect(b.result.current.settings.opacity).toBe(0.8);
    });
});

describe('sobelEdges', () => {
    it('finds a vertical step edge and nothing in flat areas', () => {
        const width = 8;
        const height = 5;
        const gray = Array.from({ length: width * height }, (_, i) => (i % width < 4 ? 0 : 200));
        const edges = sobelEdges(gray, width, height);
        const at = (x: number, y: number) => edges[y * width + x];
        expect(at(3, 2)).toBeCloseTo(1);
        expect(at(4, 2)).toBeCloseTo(1);
        expect(at(1, 2)).toBe(0);
        expect(at(6, 2)).toBe(0);
    });
});
