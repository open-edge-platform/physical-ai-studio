import { useEffect, useMemo, useReducer } from 'react';

import { $api } from '../../../api/client';
import { SchemaPolicyCameraSlot, SchemaPolicyTrainingConfiguration } from '../../../api/openapi-spec';
import { supportsAutoScaleBatch } from '../shared/auto-scale-batch';
import { supportsLora } from '../shared/peft';
import { supportsSnapflow } from '../shared/snapflow';
import {
    createInitialTrainingConfig,
    isTrainingConfigDirty,
    MIN_EPOCHS_FOR_SNAPFLOW,
    TrainingConfigAction,
    trainingConfigReducer,
    TrainingConfigState,
} from './training-config';
import { getEstimatedTrainingEpochs, getEstimatedTrainingSteps } from './training-steps';

const EMPTY_CAMERA_SLOTS: SchemaPolicyCameraSlot[] = [];

interface UseTrainingConfigOptions {
    selectedPolicy: string;
    deviceType: string | undefined;
    defaultMaxEpochs?: number;
    episodeLengths?: readonly number[];
}

export interface TrainingConfig {
    state: TrainingConfigState;
    dispatch: (action: TrainingConfigAction) => void;
    help: SchemaPolicyTrainingConfiguration['help'];
    recommendedPrecision: string | null | undefined;
    cameraSlots: SchemaPolicyCameraSlot[];
    configurationReady: boolean;
    configurationFailed: boolean;
    refetchConfiguration: () => Promise<unknown>;
    resetPolicyApplication: () => void;
    resetToDefaults: () => void;
    isDirty: boolean;
    deviceType: string | undefined;
    isAutoScaleBatchSupported: boolean;
    autoScaleBatchSize: boolean;
    isLoraSupported: boolean;
    isLoraRequested: boolean;
    isSnapflowSupported: boolean;
    isSnapflowRequested: boolean;
    activeLimit: number;
    distillLimit: number;
    totalBudget: number;
    isBudgetValid: boolean;
    estimatedTrainingCount: number | undefined;
}

export const useTrainingConfig = ({
    selectedPolicy,
    deviceType,
    defaultMaxEpochs,
    episodeLengths,
}: UseTrainingConfigOptions): TrainingConfig => {
    const [state, dispatch] = useReducer(trainingConfigReducer, undefined, () =>
        createInitialTrainingConfig(deviceType, defaultMaxEpochs)
    );

    const {
        data: policyConfiguration,
        isError: configurationFailed,
        refetch: refetchConfiguration,
    } = $api.useQuery('get', '/api/policies/{policy}/default-training-config', {
        params: { path: { policy: selectedPolicy } },
    });

    const configurationReady = policyConfiguration !== undefined && state.appliedPolicy === selectedPolicy;

    useEffect(() => {
        // A cached refetch must not reset edits. Each policy selection starts a new draft.
        if (policyConfiguration === undefined || state.appliedPolicy === selectedPolicy) {
            return;
        }
        dispatch({
            type: 'applyPolicyDefaults',
            policy: selectedPolicy,
            defaults: policyConfiguration.defaults,
            deviceType,
            defaultMaxEpochs,
        });
    }, [policyConfiguration, state.appliedPolicy, selectedPolicy, defaultMaxEpochs, deviceType]);

    useEffect(() => {
        dispatch({ type: 'syncDevicePrecision', deviceType });
    }, [deviceType]);

    const isAutoScaleBatchSupported = deviceType === 'cuda' && supportsAutoScaleBatch(selectedPolicy);
    const autoScaleBatchSize = isAutoScaleBatchSupported && state.autoScaleBatchSizeRequested;

    const isLoraSupported = supportsLora(selectedPolicy);
    const isLoraRequested = isLoraSupported && state.lora.enabled;

    const isSnapflowSupported = supportsSnapflow(selectedPolicy);
    const activeLimit = state.limitUnit === 'epochs' ? state.maxEpochs : state.maxSteps;
    const distillLimit = state.limitUnit === 'epochs' ? state.snapflow.distillEpochs : state.snapflow.distillSteps;
    const isSnapflowRequested =
        isSnapflowSupported &&
        state.snapflow.enabled &&
        (state.limitUnit === 'steps' || activeLimit >= MIN_EPOCHS_FOR_SNAPFLOW);
    const totalBudget = activeLimit + (isSnapflowRequested ? distillLimit : 0);
    const limitMaximum = state.limitUnit === 'epochs' ? 10_000 : 100_000;
    const isBudgetValid =
        Number.isInteger(activeLimit) &&
        activeLimit >= 1 &&
        activeLimit <= limitMaximum &&
        (!isSnapflowRequested || (Number.isInteger(distillLimit) && distillLimit >= 1 && distillLimit <= limitMaximum));

    const estimatedTrainingCount = useMemo(() => {
        if (episodeLengths === undefined) {
            return undefined;
        }
        return state.limitUnit === 'steps'
            ? getEstimatedTrainingEpochs(episodeLengths, state.batchSize, totalBudget, state.valSplit)
            : getEstimatedTrainingSteps(episodeLengths, state.batchSize, totalBudget, state.valSplit);
    }, [state.limitUnit, totalBudget, episodeLengths, state.batchSize, state.valSplit]);

    const isDirty = isTrainingConfigDirty(state, policyConfiguration?.defaults, deviceType, defaultMaxEpochs);

    const resetPolicyApplication = () => {
        dispatch({ type: 'clearAppliedPolicy' });
    };

    const resetToDefaults = () => {
        if (policyConfiguration === undefined) {
            return;
        }
        dispatch({
            type: 'applyPolicyDefaults',
            policy: selectedPolicy,
            defaults: policyConfiguration.defaults,
            deviceType,
            defaultMaxEpochs,
        });
    };

    return {
        state,
        dispatch,
        help: policyConfiguration?.help ?? {},
        recommendedPrecision: policyConfiguration?.defaults.precision,
        cameraSlots: policyConfiguration?.camera_slots ?? EMPTY_CAMERA_SLOTS,
        configurationReady,
        configurationFailed,
        refetchConfiguration,
        resetPolicyApplication,
        resetToDefaults,
        isDirty,
        deviceType,
        isAutoScaleBatchSupported,
        autoScaleBatchSize,
        isLoraSupported,
        isLoraRequested,
        isSnapflowSupported,
        isSnapflowRequested,
        activeLimit,
        distillLimit,
        totalBudget,
        isBudgetValid,
        estimatedTrainingCount,
    };
};
