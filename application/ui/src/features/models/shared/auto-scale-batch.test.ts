import { supportsAutoScaleBatch } from './auto-scale-batch';

describe('supportsAutoScaleBatch', () => {
    it('rejects Patch Policy case-insensitively', () => {
        expect(supportsAutoScaleBatch('patch_policy')).toBe(false);
        expect(supportsAutoScaleBatch('Patch_Policy')).toBe(false);
    });

    it('supports other policies by default', () => {
        expect(supportsAutoScaleBatch('act')).toBe(true);
        expect(supportsAutoScaleBatch('future_policy')).toBe(true);
    });
});
