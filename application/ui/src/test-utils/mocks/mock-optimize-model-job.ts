import { SchemaModelExportJob } from '../../api/openapi-spec';
import { ModelExportJobOverrides } from './mock-model-export-job';
import { getMockedTrainJob } from './mock-train-job';

export const getMockedOptimizeModelJob = (overrides: ModelExportJobOverrides = {}): SchemaModelExportJob => ({
    ...getMockedTrainJob(),
    type: 'model_export',
    status: 'pending',
    message: 'Creating INT8 export',
    ...overrides,
    payload: {
        model_id: 'model-1',
        cancellation_requested: false,
        backend: 'openvino',
        operation: 'int8_sym',
        source_variant: 'original',
        ...overrides.payload,
    },
});
