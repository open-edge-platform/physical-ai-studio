import { rs } from '@rstest/core';
import { screen } from '@testing-library/react';
import { HttpResponse } from 'msw';

import { SchemaInferenceDeviceInfo } from '../../../api/openapi-spec';
import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { getMockedModel } from '../../../test-utils/mocks/mock-model';
import { render } from '../../../test-utils/render';
import { BackendSelection, getDefaultInferenceDevice, getSupportedInferenceDevices } from './backend-selection';

it('offers existing exports when the training policy is absent from the catalog', async () => {
    server.use(http.get('/api/policies/backends', () => HttpResponse.json({})));
    render(
        <BackendSelection
            model={getMockedModel({ policy: 'removed_policy', available_backends: ['openvino', 'onnx'] })}
            inferenceDevice={undefined}
            inferenceDevices={[]}
            setInferenceDevice={rs.fn()}
        />
    );
    expect(await screen.findByText('OpenVINO')).toBeInTheDocument();
    expect(screen.getByRole('radio')).toBeEnabled();
});

describe('getSupportedInferenceDevices', () => {
    const devices = [
        { backend: 'openvino', device: 'CPU', type: 'cpu', name: 'CPU', index: null },
        { backend: 'openvino', device: 'GPU', type: 'xpu', name: 'Intel Arc', index: 0 },
        { backend: 'openvino', device: 'NPU', type: 'npu', name: 'Intel AI Boost', index: null },
    ] as SchemaInferenceDeviceInfo[];
    const names = (list: SchemaInferenceDeviceInfo[]) => list.map((device) => device.device);

    it('offers the NPU for ACT on OpenVINO', () => {
        expect(names(getSupportedInferenceDevices(devices, 'openvino', 'act'))).toEqual(['GPU', 'NPU', 'CPU']);
    });

    it('hides the NPU for policies not verified on it, or without a policy', () => {
        expect(names(getSupportedInferenceDevices(devices, 'openvino', 'smolvla'))).toEqual(['GPU', 'CPU']);
        expect(names(getSupportedInferenceDevices(devices, 'openvino'))).toEqual(['GPU', 'CPU']);
    });

    it('keeps the GPU as the default device for ACT', () => {
        expect(getDefaultInferenceDevice(devices, 'openvino', 'act')?.device).toBe('GPU');
    });
});
