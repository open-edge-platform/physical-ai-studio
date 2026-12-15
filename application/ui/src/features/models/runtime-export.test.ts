import { describe, expect, it } from '@rstest/core';

import { runtimeExportUrl } from './runtime-export';

describe('runtimeExportUrl', () => {
    it('omits an empty task', () => {
        expect(
            runtimeExportUrl({
                modelId: 'model-1',
                environmentId: 'env-1',
                backend: 'openvino',
                device: 'cpu',
                task: '  ',
            })
        ).toBe('/api/models/model-1/exports/openvino/download?environment_id=env-1&device=cpu');
    });

    it('includes a non-empty task', () => {
        expect(
            runtimeExportUrl({
                modelId: 'model-1',
                environmentId: 'env-1',
                backend: 'openvino',
                device: 'GPU',
                task: 'pick up the cube',
            })
        ).toBe('/api/models/model-1/exports/openvino/download?environment_id=env-1&device=GPU&task=pick+up+the+cube');
    });

    it('includes checkpoint_id when provided', () => {
        expect(
            runtimeExportUrl({
                modelId: 'model-1',
                environmentId: 'env-1',
                backend: 'openvino',
                device: 'CPU',
                checkpointId: 'pct-50-epoch-3-step-150',
            })
        ).toBe(
            '/api/models/model-1/exports/openvino/download?environment_id=env-1&device=CPU&checkpoint_id=pct-50-epoch-3-step-150'
        );
    });
});
