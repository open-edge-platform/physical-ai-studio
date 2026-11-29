import { SchemaModelExportJob } from '../../api/openapi-spec';
import { getMockedTrainJob } from './mock-train-job';

export type ModelExportJobOverrides = Partial<Omit<SchemaModelExportJob, 'payload'>> & {
    payload?: Partial<SchemaModelExportJob['payload']>;
};

export const getMockedModelExportJob = (overrides: ModelExportJobOverrides = {}): SchemaModelExportJob => ({
    ...getMockedTrainJob(),
    id: 'export-job-1',
    type: 'model_export',
    status: 'pending',
    progress: 0,
    ...overrides,
    payload: {
        model_id: 'model-1',
        backend: 'torch',
        operation: 'export',
        source_variant: 'original',
        cancellation_requested: false,
        ...overrides.payload,
    },
});
