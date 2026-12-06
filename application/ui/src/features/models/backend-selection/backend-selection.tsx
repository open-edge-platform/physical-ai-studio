import { Flex, Item, Picker, RadioGroup, Text } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { SchemaInferenceDeviceInfo, SchemaModel } from '../../../api/openapi-spec';
import { BackendOption } from './backend-option';

export const defaultBackend = 'openvino';

export type InferenceDevice = Pick<SchemaInferenceDeviceInfo, 'backend' | 'device'>;

const deviceTypeOrder: Record<SchemaInferenceDeviceInfo['type'], number> = {
    xpu: 0,
    npu: 1,
    cuda: 2,
    cpu: 3,
};

const getDeviceKey = ({ backend, device }: InferenceDevice) => `${backend}:${device}`;

const sortInferenceDevices = (a: SchemaInferenceDeviceInfo, b: SchemaInferenceDeviceInfo) => {
    const typeSort = deviceTypeOrder[a.type] - deviceTypeOrder[b.type];
    if (typeSort !== 0) {
        return typeSort;
    }

    return (a.index ?? Number.MAX_SAFE_INTEGER) - (b.index ?? Number.MAX_SAFE_INTEGER);
};

// Policies whose OpenVINO export is verified to compile and run on the NPU.
// SmolVLA, for one, does not compile there.
const NPU_VERIFIED_POLICIES = new Set(['act']);

export const getSupportedInferenceDevices = (
    devices: SchemaInferenceDeviceInfo[],
    backend: string,
    policy?: string
) => {
    return devices
        .filter((device) => {
            if (device.backend !== backend) {
                return false;
            }

            // Only offer the NPU for policies verified to run there
            if (device.type === 'npu') {
                return backend === 'openvino' && policy !== undefined && NPU_VERIFIED_POLICIES.has(policy);
            }

            // Using NVIDIA GPU in OpenVINO is not supported
            if (device.type === 'xpu' && device.name.includes('NVIDIA')) {
                return false;
            }

            return true;
        })
        .toSorted(sortInferenceDevices);
};

export const getDefaultInferenceDevice = (devices: SchemaInferenceDeviceInfo[], backend: string, policy?: string) => {
    const supportedDevices = getSupportedInferenceDevices(devices, backend, policy);

    // Prefer hardware acceleration
    return supportedDevices.find((device) => device.type !== 'cpu') ?? supportedDevices.at(0);
};

interface BackendSelectionProps {
    model: SchemaModel;
    inferenceDevice: InferenceDevice | undefined;
    inferenceDevices: SchemaInferenceDeviceInfo[];
    setInferenceDevice: (inferenceDevice: InferenceDevice | undefined) => void;
}

export const BackendSelection = ({
    model,
    inferenceDevice,
    inferenceDevices,
    setInferenceDevice,
}: BackendSelectionProps) => {
    const { data: policyBackends } = $api.useSuspenseQuery('get', '/api/policies/backends');
    const backend = inferenceDevice?.backend ?? defaultBackend;
    const device = inferenceDevice?.device;

    // An export's runtime does not require its training policy to be installed.
    const backends = [...new Set([...model.available_backends, ...(policyBackends?.[model.policy] ?? [])])].filter(
        (modelBackend) => ['openvino', 'torch'].includes(modelBackend)
    );
    const devices = getSupportedInferenceDevices(inferenceDevices, backend, model.policy);
    const selectedDevice =
        devices.find((availableDevice) => availableDevice.device === device) ??
        getDefaultInferenceDevice(inferenceDevices, backend, model.policy);

    const onBackendChange = (value: string) => {
        const defaultDevice = getDefaultInferenceDevice(inferenceDevices, value, model.policy);
        setInferenceDevice(defaultDevice);
    };

    return (
        <Flex gap='size-200' direction='column'>
            <RadioGroup value={backend} onChange={onBackendChange} isEmphasized width='100%'>
                <Flex gap='size-200' direction='column'>
                    {backends.map((backendId) => {
                        const isSelected = backendId === backend;
                        const isDisabled = !model.available_backends.includes(backendId);

                        return (
                            <BackendOption
                                key={backendId}
                                id={backendId}
                                isSelected={isSelected}
                                isDisabled={isDisabled}
                            />
                        );
                    })}
                </Flex>
            </RadioGroup>
            <Picker
                width='100%'
                label='Inference device'
                selectedKey={selectedDevice === undefined ? undefined : getDeviceKey(selectedDevice)}
                onSelectionChange={(key) => {
                    const selected = devices.find((availableDevice) => getDeviceKey(availableDevice) === key);
                    if (selected !== undefined) {
                        setInferenceDevice(selected);
                    }
                }}
                isDisabled={devices.length === 0}
            >
                {devices.map((availableDevice) => (
                    <Item key={getDeviceKey(availableDevice)} textValue={availableDevice.name}>
                        <Text>{availableDevice.name}</Text>
                    </Item>
                ))}
            </Picker>
        </Flex>
    );
};
