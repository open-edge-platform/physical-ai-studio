import { getMockedPolicyTrainingConfiguration } from '../../../test-utils/mocks/mock-policy-training-configuration';
import { createInitialTrainingConfig, isTrainingConfigDirty, trainingConfigReducer } from './training-config';

describe('trainingConfigReducer', () => {
    it('applies policy defaults and marks precision touched only when specified by defaults', () => {
        const initial = createInitialTrainingConfig('cuda');
        const { defaults } = getMockedPolicyTrainingConfiguration({
            defaults: {
                max_epochs: null,
                max_steps: 15_000,
                batch_size: 16,
                num_workers: 4,
                auto_scale_batch_size: true,
                precision: 'bf16-true',
                compile_model: true,
                augment_images: true,
                validation: { split: 0.2 },
                lora: { rank: 64, alpha: 128, dropout: 0.1, use_dora: true },
                snapflow: { distill_epochs: null, distill_steps: 2_500 },
            },
        });

        const next = trainingConfigReducer(initial, {
            type: 'applyPolicyDefaults',
            policy: 'pi05',
            defaults,
            deviceType: 'cuda',
        });

        expect(next.appliedPolicy).toBe('pi05');
        expect(next.limitUnit).toBe('steps');
        expect(next.maxSteps).toBe(15_000);
        expect(next.batchSize).toBe(16);
        expect(next.numWorkers).toBe('4');
        expect(next.autoScaleBatchSizeRequested).toBe(true);
        expect(next.precision).toBe('bf16-true');
        expect(next.precisionTouched).toBe(true);
        expect(next.compileModel).toBe(true);
        expect(next.augmentImages).toBe(true);
        expect(next.valSplit).toBe(0.2);
        expect(next.lora).toEqual({ enabled: true, rank: 64, alpha: 128, dropout: 0.1, useDora: true });
        expect(next.snapflow).toMatchObject({ enabled: true, distillSteps: 2_500 });
        expect(isTrainingConfigDirty(next, defaults, 'cuda')).toBe(false);
    });

    it('syncs precision to device type until the user explicitly changes it', () => {
        const initial = createInitialTrainingConfig('cpu');
        expect(initial.precision).toBe('32-true');

        const onCuda = trainingConfigReducer(initial, { type: 'syncDevicePrecision', deviceType: 'cuda' });
        expect(onCuda.precision).toBe('bf16-mixed');

        const userChoice = trainingConfigReducer(onCuda, { type: 'setPrecision', value: 'bf16-true' });
        expect(userChoice.precisionTouched).toBe(true);

        const backToCpu = trainingConfigReducer(userChoice, { type: 'syncDevicePrecision', deviceType: 'cpu' });
        expect(backToCpu.precision).toBe('bf16-true');
    });

    it('preserves separate epoch and step drafts when switching limit units', () => {
        let state = createInitialTrainingConfig('cuda');
        state = trainingConfigReducer(state, { type: 'setTeacherCount', value: 12 });
        state = trainingConfigReducer(state, { type: 'setDistillCount', value: 4 });
        state = trainingConfigReducer(state, { type: 'setLimitUnit', value: 'steps' });
        state = trainingConfigReducer(state, { type: 'setTeacherCount', value: 8_000 });
        state = trainingConfigReducer(state, { type: 'setDistillCount', value: 1_500 });

        expect(state.maxEpochs).toBe(12);
        expect(state.snapflow.distillEpochs).toBe(4);
        expect(state.maxSteps).toBe(8_000);
        expect(state.snapflow.distillSteps).toBe(1_500);
    });

    it('detects dirty state when any editable training setting diverges from policy defaults', () => {
        const { defaults } = getMockedPolicyTrainingConfiguration();
        const applied = trainingConfigReducer(createInitialTrainingConfig('cuda'), {
            type: 'applyPolicyDefaults',
            policy: 'act',
            defaults,
            deviceType: 'cuda',
        });

        expect(isTrainingConfigDirty(applied, defaults, 'cuda')).toBe(false);

        const edited = trainingConfigReducer(applied, { type: 'setBatchSize', value: 64 });
        expect(isTrainingConfigDirty(edited, defaults, 'cuda')).toBe(true);
    });
});
