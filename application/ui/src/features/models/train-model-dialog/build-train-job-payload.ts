import { Key } from '@geti-ui/ui';

import {
    SchemaDeviceInfo,
    SchemaExportBackendOutput,
    SchemaLocalTrainJobRequest,
    SchemaModalTrainingOptions,
    SchemaRemoteTrainJobRequest,
} from '../../../api/openapi-spec';
import { supportsAutoScaleBatch } from '../shared/auto-scale-batch';
import { TrainingConfigState } from './training-config';
import { DEFAULT_MODAL_GPU } from './use-training-target';

type TrainJobRequest = SchemaLocalTrainJobRequest | SchemaRemoteTrainJobRequest;

export interface BuildTrainJobPayloadInput {
    datasetId: string;
    projectId: string;
    modelName: string;
    policy: string;
    config: TrainingConfigState;
    activeLimit: number;
    distillLimit: number;
    isLoraRequested: boolean;
    isSnapflowRequested: boolean;
    hasFeatureMapping: boolean;
    imageKeyReorderMap: Record<string, number>;
    exportBackends: SchemaExportBackendOutput[] | null;
    isRemoteTarget: boolean;
    remoteTrainerId: string | undefined;
    isModalTarget: boolean;
    modalGpu: Key;
    submissionDevice: SchemaDeviceInfo | null;
}

export const buildTrainJobPayload = ({
    datasetId,
    projectId,
    modelName,
    policy,
    config,
    activeLimit,
    distillLimit,
    isLoraRequested,
    isSnapflowRequested,
    hasFeatureMapping,
    imageKeyReorderMap,
    exportBackends,
    isRemoteTarget,
    remoteTrainerId,
    isModalTarget,
    modalGpu,
    submissionDevice,
}: BuildTrainJobPayloadInput): TrainJobRequest => {
    const commonPayload = {
        dataset_id: datasetId,
        project_id: projectId,
        model_name: modelName,
        policy,
        max_epochs: config.limitUnit === 'epochs' ? activeLimit : null,
        max_steps: config.limitUnit === 'steps' ? activeLimit : null,
        batch_size: config.batchSize,
        num_workers: config.numWorkers === 'auto' ? ('auto' as const) : Number(config.numWorkers),
        auto_scale_batch_size:
            (isModalTarget || submissionDevice?.type === 'cuda') &&
            supportsAutoScaleBatch(policy) &&
            config.autoScaleBatchSizeRequested,
        precision: (config.precision?.toString() ?? 'bf16-mixed') as TrainJobRequest['precision'],
        compile_model: config.compileModel,
        // Empty for policies without a fixed camera order,
        // which the training side reads as "keep the order it already has".
        image_key_reorder_map: hasFeatureMapping ? imageKeyReorderMap : {},
        // Not a camera count: it pads the slots with masked blank images, which only
        // cost memory and compute. 0 means no padding; the map above sets the order.
        num_cameras: 0,
        export_backends: exportBackends,
        lora_enabled: isLoraRequested,
        lora_rank: config.lora.rank,
        lora_alpha: config.lora.alpha,
        lora_dropout: config.lora.dropout,
        lora_use_dora: isLoraRequested && config.lora.useDora,
        snapflow_enabled: isSnapflowRequested,
        snapflow_distill_epochs: config.limitUnit === 'epochs' ? distillLimit : null,
        snapflow_distill_steps: config.limitUnit === 'steps' && isSnapflowRequested ? distillLimit : null,
        augment_images: config.augmentImages,
        val_split: config.valSplit,
        ...(submissionDevice ? { device: { type: submissionDevice.type, index: submissionDevice.index } } : {}),
    } as const;

    // Built as an explicit per-branch literal (rather than a single object with
    // a computed `training_target`) so each branch narrows to the matching
    // member of the request discriminated union - a computed
    // `training_target` value can't be narrowed to one member by TypeScript.
    if (isRemoteTarget && remoteTrainerId !== undefined) {
        return {
            ...commonPayload,
            training_target: 'remote',
            remote_trainer_id: remoteTrainerId,
            ...(isModalTarget && modalGpu !== DEFAULT_MODAL_GPU
                ? {
                      backend_options: {
                          type: 'modal' as const,
                          gpu: modalGpu as SchemaModalTrainingOptions['gpu'],
                      },
                  }
                : {}),
        };
    }

    return { ...commonPayload, training_target: 'local' };
};
