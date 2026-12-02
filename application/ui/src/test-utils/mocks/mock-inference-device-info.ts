import { SchemaInferenceDeviceInfo } from '../../api/openapi-spec';

export const getMockedInferenceDeviceInfo = (
    overrides: Partial<SchemaInferenceDeviceInfo> = {}
): SchemaInferenceDeviceInfo => ({
    backend: 'torch',
    device: 'cpu',
    type: 'cpu',
    name: 'CPU',
    index: null,
    ...overrides,
});
