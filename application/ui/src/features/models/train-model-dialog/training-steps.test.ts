import { describe, expect, it } from '@rstest/core';

import { getEstimatedTrainingEpochs, getEstimatedTrainingSteps } from './training-steps';

describe('getEstimatedTrainingSteps', () => {
    it('estimates steps from the expected training samples', () => {
        expect(getEstimatedTrainingSteps([100, 100], 8, 5)).toBe(60);
        expect(getEstimatedTrainingSteps([10, 100], 8, 5)).toBe(30);
    });

    it('uses the selected recipe validation split, including disabled validation', () => {
        expect(getEstimatedTrainingSteps([100, 100, 100, 100], 8, 5, 0.5)).toBe(125);
        expect(getEstimatedTrainingSteps([100], 8, 5, 0)).toBe(60);
    });
});

describe('getEstimatedTrainingEpochs', () => {
    it('estimates fractional epochs using the batch size and validation split', () => {
        expect(getEstimatedTrainingEpochs([100, 100], 8, 18)).toBe(1.5);
        expect(getEstimatedTrainingEpochs([100, 100], 8, 18, 0)).toBe(0.72);
    });

    it('does not estimate epochs when no complete training batch is expected', () => {
        expect(getEstimatedTrainingEpochs([], 8, 100)).toBeUndefined();
        expect(getEstimatedTrainingEpochs([3, 3], 8, 100)).toBeUndefined();
    });
});
