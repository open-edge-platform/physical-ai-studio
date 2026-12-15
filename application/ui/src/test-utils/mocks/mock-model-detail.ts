import {
    SchemaBackendExportDetail,
    SchemaModelCheckpointDetail,
    SchemaModelDetailResponse,
} from '../../api/openapi-spec';
import { getMockedExportVariant } from './mock-export-variant';
import { getMockedModel } from './mock-model';

export const getMockedBackendExportDetail = (
    overrides: Partial<SchemaBackendExportDetail> = {}
): SchemaBackendExportDetail => {
    const defaults = { type: 'torch', size_bytes: 1024, file_count: 1, variants: [getMockedExportVariant()] };
    return { ...defaults, ...overrides };
};

export const getMockedCheckpoint = (
    overrides: Partial<SchemaModelCheckpointDetail> = {}
): SchemaModelCheckpointDetail => ({
    id: 'step-150',
    label: '50% (epoch 3, step 150)',
    kind: 'milestone',
    method: 'original',
    is_default: false,
    can_distill: false,
    epoch: 3,
    step: 150,
    percentage: 50,
    size_bytes: 50 * 1024 ** 2,
    created_at: '2026-04-01T12:00:00Z',
    exports: [],
    available_actions: [{ backend: 'torch', operation: 'export' }],
    ...overrides,
});

export const getMockedModelDetail = (
    overrides: Partial<SchemaModelDetailResponse> = {}
): SchemaModelDetailResponse => ({
    model: getMockedModel({ available_backends: overrides.exports?.map(({ type }) => type) ?? [] }),
    exports: [],
    available_actions: [
        { backend: 'torch', operation: 'export' },
        { backend: 'onnx', operation: 'export' },
        { backend: 'openvino', operation: 'export' },
    ],
    ...overrides,
});
