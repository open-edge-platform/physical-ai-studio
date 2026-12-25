import { getMockedDeviceInfo } from '../../../test-utils/mocks/mock-device-info';
import { buildTrainJobPayload } from './build-train-job-payload';
import { createInitialTrainingConfig, trainingConfigReducer } from './training-config';
import { DEFAULT_MODAL_GPU } from './use-training-target';

describe('buildTrainJobPayload', () => {
    it('builds a local training payload and disables auto batch scaling on non-CUDA devices', () => {
        const config = trainingConfigReducer(createInitialTrainingConfig('xpu'), {
            type: 'setAutoScaleBatchSizeRequested',
            value: true,
        });
        const xpuDevice = getMockedDeviceInfo({ type: 'xpu', index: 0, name: 'Intel Arc' });

        const payload = buildTrainJobPayload({
            datasetId: 'ds-1',
            projectId: 'proj-1',
            modelName: 'ACT',
            policy: 'act',
            config,
            activeLimit: 5,
            distillLimit: 3,
            isLoraRequested: false,
            isSnapflowRequested: false,
            hasFeatureMapping: false,
            imageKeyReorderMap: { top: 0 },
            exportBackends: ['onnx'],
            isRemoteTarget: false,
            remoteTrainerId: undefined,
            isModalTarget: false,
            modalGpu: DEFAULT_MODAL_GPU,
            submissionDevice: xpuDevice,
        });

        expect(payload).toMatchObject({
            training_target: 'local',
            dataset_id: 'ds-1',
            project_id: 'proj-1',
            model_name: 'ACT',
            policy: 'act',
            max_epochs: 5,
            max_steps: null,
            auto_scale_batch_size: false,
            image_key_reorder_map: {},
            export_backends: ['onnx'],
            device: { type: 'xpu', index: 0 },
        });
    });

    it('disables auto batch scaling for policies without support', () => {
        const config = trainingConfigReducer(createInitialTrainingConfig('cuda'), {
            type: 'setAutoScaleBatchSizeRequested',
            value: true,
        });

        const payload = buildTrainJobPayload({
            datasetId: 'ds-1',
            projectId: 'proj-1',
            modelName: 'Patch Policy',
            policy: 'patch_policy',
            config,
            activeLimit: 5,
            distillLimit: 3,
            isLoraRequested: false,
            isSnapflowRequested: false,
            hasFeatureMapping: false,
            imageKeyReorderMap: {},
            exportBackends: ['torch'],
            isRemoteTarget: false,
            remoteTrainerId: undefined,
            isModalTarget: false,
            modalGpu: DEFAULT_MODAL_GPU,
            submissionDevice: getMockedDeviceInfo({ type: 'cuda', index: 0 }),
        });

        expect(payload.auto_scale_batch_size).toBe(false);
    });

    it('builds a remote Modal payload with GPU override and camera mapping when present', () => {
        let config = createInitialTrainingConfig('cuda');
        config = trainingConfigReducer(config, { type: 'setLimitUnit', value: 'steps' });
        config = trainingConfigReducer(config, { type: 'setAutoScaleBatchSizeRequested', value: true });

        const payload = buildTrainJobPayload({
            datasetId: 'ds-1',
            projectId: 'proj-1',
            modelName: 'SmolVLA',
            policy: 'smolvla',
            config,
            activeLimit: 10_000,
            distillLimit: 2_000,
            isLoraRequested: false,
            isSnapflowRequested: true,
            hasFeatureMapping: true,
            imageKeyReorderMap: { wrist: 1, scene: 0 },
            exportBackends: null,
            isRemoteTarget: true,
            remoteTrainerId: 'trainer-1',
            isModalTarget: true,
            modalGpu: 'A100',
            submissionDevice: null,
        });

        expect(payload).toMatchObject({
            training_target: 'remote',
            remote_trainer_id: 'trainer-1',
            max_epochs: null,
            max_steps: 10_000,
            auto_scale_batch_size: true,
            image_key_reorder_map: { wrist: 1, scene: 0 },
            snapflow_enabled: true,
            snapflow_distill_epochs: null,
            snapflow_distill_steps: 2_000,
            backend_options: { type: 'modal', gpu: 'A100' },
        });
    });
});
