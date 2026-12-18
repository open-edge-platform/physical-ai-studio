import { SchemaPolicyCameraSlot, SchemaPolicyTrainingConfiguration } from '../../api/openapi-spec';

export const getMockedPolicyCameraSlots = (policy: string): SchemaPolicyCameraSlot[] =>
    policy === 'smolvla'
        ? [
              { id: 'camera1', name: 'Overview', description: 'Scene view', is_required: true },
              { id: 'camera2', name: 'Gripper', description: 'Wrist view', is_required: false },
              { id: 'camera3', name: 'Extra', description: 'Additional view', is_required: false },
          ]
        : [];

export const getMockedPolicyTrainingConfiguration = (
    overrides: Partial<SchemaPolicyTrainingConfiguration> = {}
): SchemaPolicyTrainingConfiguration => ({
    defaults: {
        batch_size: 8,
        max_epochs: 5,
        max_steps: null,
        num_workers: 'auto',
        precision: null,
        compile_model: false,
        auto_scale_batch_size: false,
        augment_images: false,
        validation: { split: 0.1 },
        lora: null,
        snapflow: null,
    },
    help: {},
    camera_slots: [],
    ...overrides,
});
