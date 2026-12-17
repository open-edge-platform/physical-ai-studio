import { useEffect } from 'react';

import { keyboardEventToCombo } from './key-combo';

const isTypingTarget = (target: EventTarget | null): boolean => {
    if (!(target instanceof HTMLElement)) {
        return false;
    }

    return (
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement ||
        target.isContentEditable
    );
};

/**
 * Fires `handler` when `combo` (a canonical string from `keyboardEventToCombo`) is
 * pressed anywhere in the document, while `enabled`. Ignores keystrokes into text
 * inputs/content-editable elements and key-repeat events.
 */
export const useHotkey = (combo: string | undefined, handler: () => void, enabled = true): void => {
    useEffect(() => {
        if (!enabled || !combo) {
            return;
        }

        const onKeyDown = (e: KeyboardEvent) => {
            if (e.repeat || e.defaultPrevented || e.isComposing || isTypingTarget(e.target)) {
                return;
            }

            // Space belongs to the focused control, not a second action in the workspace.
            if (e.key === ' ' && e.target instanceof Element && e.target.closest('button, a, [role], [tabindex]')) {
                return;
            }

            if (keyboardEventToCombo(e) === combo) {
                e.preventDefault();
                handler();
            }
        };

        window.addEventListener('keydown', onKeyDown);
        return () => window.removeEventListener('keydown', onKeyDown);
    }, [combo, enabled, handler]);
};
