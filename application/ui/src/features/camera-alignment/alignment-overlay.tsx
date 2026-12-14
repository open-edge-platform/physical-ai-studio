// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from 'react';

import type { AlignmentSettings } from './alignment-settings';
import { edgeImage } from './reference-image';

/** Magenta: stands out on light, dark and most coloured scenes. */
const EDGE_RGB: [number, number, number] = [255, 43, 214];

const cover = { position: 'absolute', inset: 0, width: '100%', height: '100%' } as const;

/** A centre cross and a rule-of-thirds grid, the same on every camera, to place landmarks by. */
const Guides = () => (
    <svg viewBox='0 0 300 300' preserveAspectRatio='none' style={{ ...cover, pointerEvents: 'none' }} aria-hidden>
        <g stroke='rgba(255,255,255,0.55)' strokeWidth='0.6' vectorEffect='non-scaling-stroke' fill='none'>
            <line x1='100' y1='0' x2='100' y2='300' vectorEffect='non-scaling-stroke' />
            <line x1='200' y1='0' x2='200' y2='300' vectorEffect='non-scaling-stroke' />
            <line x1='0' y1='100' x2='300' y2='100' vectorEffect='non-scaling-stroke' />
            <line x1='0' y1='200' x2='300' y2='200' vectorEffect='non-scaling-stroke' />
        </g>
        <g stroke='#ffd400' strokeWidth='1.5' vectorEffect='non-scaling-stroke'>
            <line x1='135' y1='150' x2='165' y2='150' vectorEffect='non-scaling-stroke' />
            <line x1='150' y1='135' x2='150' y2='165' vectorEffect='non-scaling-stroke' />
        </g>
    </svg>
);

/**
 * The reference over the live camera image: blended at the chosen opacity, as a difference (lined up = black), or
 * as its edges. It covers the live image exactly (the parent is the image's box) and never takes clicks.
 */
export const AlignmentOverlay = ({ settings }: { settings: AlignmentSettings }) => {
    const { reference, mode, opacity, guides } = settings;
    const [edges, setEdges] = useState<string | null>(null);

    useEffect(() => {
        setEdges(null);
        if (reference === null || mode !== 'edges') {
            return;
        }
        let cancelled = false;
        edgeImage(reference, EDGE_RGB)
            .then((url) => !cancelled && setEdges(url))
            .catch((error) => console.error('Edges of the reference failed:', error));
        return () => {
            cancelled = true;
        };
    }, [reference, mode]);

    const image = mode === 'edges' ? edges : reference;
    return (
        <div style={{ ...cover, pointerEvents: 'none', overflow: 'hidden' }} data-testid='camera-alignment-overlay'>
            {image !== null && (
                <img
                    src={image}
                    alt='Alignment reference'
                    style={{
                        ...cover,
                        objectFit: 'fill',
                        // A difference at part strength only greys the image: it is always full strength.
                        opacity: mode === 'difference' ? 1 : opacity,
                        // Difference: where live and reference agree the image goes black, so misalignment glows.
                        mixBlendMode: mode === 'difference' ? 'difference' : 'normal',
                    }}
                />
            )}
            {guides && <Guides />}
        </div>
    );
};
