import { Key } from '@geti-ui/ui';

import { SchemaPolicyTrainingDefaults } from '../../../api/openapi-spec';

/** Mirrors `_DEFAULT_SNAPFLOW_DISTILL_EPOCHS` in the backend payload schema. */
export const DEFAULT_SNAPFLOW_DISTILL_EPOCHS = 3;
export const DEFAULT_MAX_STEPS = 20_000;
export const DEFAULT_SNAPFLOW_DISTILL_STEPS = 5_000;

/**
 * Distillation needs at least one epoch to train the policy it distils, plus
 * one to distil it, so a single-epoch run cannot use SnapFlow at all.
 */
export const MIN_EPOCHS_FOR_SNAPFLOW = 2;

export type TrainingLimitUnit = 'epochs' | 'steps';

export interface LoraConfigState {
    enabled: boolean;
    rank: number;
    alpha: number | null;
    dropout: number;
    useDora: boolean;
}

export interface SnapflowConfigState {
    enabled: boolean;
    distillEpochs: number;
    distillSteps: number;
}

export interface TrainingConfigState {
    appliedPolicy: string | null;
    limitUnit: TrainingLimitUnit;
    maxEpochs: number;
    maxSteps: number;
    batchSize: number;
    numWorkers: Key | null;
    autoScaleBatchSizeRequested: boolean;
    precision: Key | null;
    /** Once the user picks a precision (or a policy specifies one), device changes must not reset it. */
    precisionTouched: boolean;
    compileModel: boolean;
    augmentImages: boolean;
    valSplit: number;
    lora: LoraConfigState;
    snapflow: SnapflowConfigState;
}

export type TrainingConfigAction =
    | {
          type: 'applyPolicyDefaults';
          policy: string;
          defaults: SchemaPolicyTrainingDefaults;
          deviceType: string | undefined;
          defaultMaxEpochs?: number;
      }
    | { type: 'clearAppliedPolicy' }
    | { type: 'syncDevicePrecision'; deviceType: string | undefined }
    | { type: 'setLimitUnit'; value: TrainingLimitUnit }
    | { type: 'setTeacherCount'; value: number }
    | { type: 'setDistillCount'; value: number }
    | { type: 'setBatchSize'; value: number }
    | { type: 'setNumWorkers'; value: Key | null }
    | { type: 'setAutoScaleBatchSizeRequested'; value: boolean }
    | { type: 'setPrecision'; value: Key | null }
    | { type: 'setCompileModel'; value: boolean }
    | { type: 'setAugmentImages'; value: boolean }
    | { type: 'updateLora'; patch: Partial<LoraConfigState> }
    | { type: 'setSnapflowEnabled'; value: boolean };

export const getDefaultPrecision = (deviceType: string | undefined): string =>
    deviceType === 'cuda' ? 'bf16-mixed' : '32-true';

export const createInitialTrainingConfig = (
    deviceType: string | undefined,
    defaultMaxEpochs?: number
): TrainingConfigState => ({
    appliedPolicy: null,
    limitUnit: 'epochs',
    maxEpochs: defaultMaxEpochs ?? 5,
    maxSteps: DEFAULT_MAX_STEPS,
    batchSize: 8,
    numWorkers: 'auto',
    autoScaleBatchSizeRequested: false,
    precision: getDefaultPrecision(deviceType),
    precisionTouched: false,
    compileModel: false,
    augmentImages: false,
    valSplit: 0.1,
    lora: {
        enabled: false,
        rank: 32,
        alpha: null,
        dropout: 0.05,
        useDora: false,
    },
    snapflow: {
        enabled: false,
        distillEpochs: DEFAULT_SNAPFLOW_DISTILL_EPOCHS,
        distillSteps: DEFAULT_SNAPFLOW_DISTILL_STEPS,
    },
});

export const createStateFromPolicyDefaults = (
    policy: string,
    defaults: SchemaPolicyTrainingDefaults,
    deviceType: string | undefined,
    defaultMaxEpochs?: number
): TrainingConfigState => ({
    appliedPolicy: policy,
    limitUnit: defaultMaxEpochs !== undefined || defaults.max_epochs !== null ? 'epochs' : 'steps',
    maxEpochs: defaultMaxEpochs ?? defaults.max_epochs ?? 5,
    maxSteps: defaults.max_steps ?? DEFAULT_MAX_STEPS,
    batchSize: defaults.batch_size,
    numWorkers: String(defaults.num_workers),
    autoScaleBatchSizeRequested: defaults.auto_scale_batch_size,
    precision: defaults.precision ?? getDefaultPrecision(deviceType),
    precisionTouched: defaults.precision !== null,
    compileModel: defaults.compile_model,
    augmentImages: defaults.augment_images,
    valSplit: defaults.validation.split,
    lora: {
        enabled: defaults.lora !== null,
        rank: defaults.lora?.rank ?? 32,
        alpha: defaults.lora?.alpha ?? null,
        dropout: defaults.lora?.dropout ?? 0.05,
        useDora: defaults.lora?.use_dora ?? false,
    },
    snapflow: {
        enabled: defaults.snapflow !== null,
        distillEpochs: defaults.snapflow?.distill_epochs ?? DEFAULT_SNAPFLOW_DISTILL_EPOCHS,
        distillSteps: defaults.snapflow?.distill_steps ?? DEFAULT_SNAPFLOW_DISTILL_STEPS,
    },
});

export const isTrainingConfigDirty = (
    state: TrainingConfigState,
    defaults: SchemaPolicyTrainingDefaults | undefined,
    deviceType: string | undefined,
    defaultMaxEpochs?: number
): boolean => {
    if (defaults === undefined || state.appliedPolicy === null) {
        return false;
    }

    const baseline = createStateFromPolicyDefaults(state.appliedPolicy, defaults, deviceType, defaultMaxEpochs);

    return (
        state.limitUnit !== baseline.limitUnit ||
        state.maxEpochs !== baseline.maxEpochs ||
        state.maxSteps !== baseline.maxSteps ||
        state.batchSize !== baseline.batchSize ||
        state.numWorkers !== baseline.numWorkers ||
        state.autoScaleBatchSizeRequested !== baseline.autoScaleBatchSizeRequested ||
        state.precision !== baseline.precision ||
        state.compileModel !== baseline.compileModel ||
        state.augmentImages !== baseline.augmentImages ||
        state.lora.enabled !== baseline.lora.enabled ||
        state.lora.rank !== baseline.lora.rank ||
        state.lora.alpha !== baseline.lora.alpha ||
        state.lora.dropout !== baseline.lora.dropout ||
        state.lora.useDora !== baseline.lora.useDora ||
        state.snapflow.enabled !== baseline.snapflow.enabled ||
        state.snapflow.distillEpochs !== baseline.snapflow.distillEpochs ||
        state.snapflow.distillSteps !== baseline.snapflow.distillSteps
    );
};

export const trainingConfigReducer = (
    state: TrainingConfigState,
    action: TrainingConfigAction
): TrainingConfigState => {
    switch (action.type) {
        case 'applyPolicyDefaults':
            return createStateFromPolicyDefaults(
                action.policy,
                action.defaults,
                action.deviceType,
                action.defaultMaxEpochs
            );
        case 'clearAppliedPolicy':
            return { ...state, appliedPolicy: null };
        case 'syncDevicePrecision':
            if (state.precisionTouched) {
                return state;
            }
            return { ...state, precision: getDefaultPrecision(action.deviceType) };
        case 'setLimitUnit':
            return { ...state, limitUnit: action.value };
        case 'setTeacherCount':
            return state.limitUnit === 'epochs'
                ? { ...state, maxEpochs: action.value }
                : { ...state, maxSteps: action.value };
        case 'setDistillCount':
            return state.limitUnit === 'epochs'
                ? { ...state, snapflow: { ...state.snapflow, distillEpochs: action.value } }
                : { ...state, snapflow: { ...state.snapflow, distillSteps: action.value } };
        case 'setBatchSize':
            return { ...state, batchSize: action.value };
        case 'setNumWorkers':
            return { ...state, numWorkers: action.value };
        case 'setAutoScaleBatchSizeRequested':
            return { ...state, autoScaleBatchSizeRequested: action.value };
        case 'setPrecision':
            return { ...state, precision: action.value, precisionTouched: true };
        case 'setCompileModel':
            return { ...state, compileModel: action.value };
        case 'setAugmentImages':
            return { ...state, augmentImages: action.value };
        case 'updateLora':
            return { ...state, lora: { ...state.lora, ...action.patch } };
        case 'setSnapflowEnabled':
            return { ...state, snapflow: { ...state.snapflow, enabled: action.value } };
    }
};
