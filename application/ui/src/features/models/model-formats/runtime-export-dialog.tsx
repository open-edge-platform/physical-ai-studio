import { useState } from 'react';

import { Button, ButtonGroup, Content, Dialog, Divider, Heading, Item, Picker, Slider } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { SchemaExecutionConfig, SchemaModel } from '../../../api/openapi-spec';
import { getDefaultInferenceDevice, getSupportedInferenceDevices } from '../backend-selection/backend-selection';
import { runtimeExportUrl } from '../runtime-export';
import { ModelFormatId } from './model-format-selection';

interface RuntimeExportDialogProps {
    close: () => void;
    model: SchemaModel;
    backend: string;
    variant?: ModelFormatId;
}

export const RuntimeExportDialog = ({ close, model, backend, variant = 'original' }: RuntimeExportDialogProps) => {
    const { data: environments = [] } = $api.useQuery('get', '/api/projects/{project_id}/environments', {
        params: { path: { project_id: model.project_id } },
    });
    const { data: dataset } = $api.useQuery(
        'get',
        '/api/dataset/{dataset_id}',
        { params: { path: { dataset_id: model.dataset_id! } } },
        { enabled: model.dataset_id != null }
    );
    const { data: tasks = [] } = $api.useQuery(
        'get',
        '/api/models/{model_id}/tasks',
        { params: { path: { model_id: model.id! } } },
        { enabled: model.dataset_id != null }
    );
    const { data: inferenceDevices = [] } = $api.useQuery('get', '/api/system/devices/inference');
    const { data: detail } = $api.useQuery('get', '/api/models/{model_id}', {
        params: { path: { model_id: model.id! } },
    });
    const selectedFormat = detail?.exports
        .find(({ type }) => type === backend)
        ?.variants.find(({ id }) => id === variant);
    const chunkSize = selectedFormat?.io_spec?.output_features.find(({ name }) => name === 'action')?.shape?.[0] ?? 0;
    const rtcAvailable = selectedFormat?.rtc_enabled === true && chunkSize >= 2;
    const [mode, setMode] = useState<SchemaExecutionConfig['mode']>('sync');
    const selectedMode = mode === 'rtc' && !rtcAvailable ? 'sync' : mode;
    const [horizon, setHorizon] = useState(1);
    const [guidance, setGuidance] = useState(5);
    const selectedHorizon = Math.min(horizon, Math.max(1, Math.floor(chunkSize / 2)));
    const executionModes = [
        { id: 'sync', label: 'Synchronous' },
        { id: 'async', label: 'Asynchronous' },
        ...(rtcAvailable ? [{ id: 'rtc', label: 'Real-time chunking' }] : []),
    ];

    const defaultEnvironmentId = dataset?.environment_id ?? environments[0]?.id;
    const [environmentId, setEnvironmentId] = useState<string | undefined>(defaultEnvironmentId);
    const selectedEnvironmentId = environmentId ?? defaultEnvironmentId;

    const devices = getSupportedInferenceDevices(inferenceDevices, backend);
    const defaultDevice = getDefaultInferenceDevice(inferenceDevices, backend);
    const [device, setDevice] = useState<string | undefined>(defaultDevice?.device);
    const selectedDevice = device ?? defaultDevice?.device;

    const [task, setTask] = useState<string | undefined>(tasks[0]);
    const selectedTask = task ?? tasks[0];

    const downloadUrl =
        model.id !== undefined && selectedEnvironmentId !== undefined && selectedDevice !== undefined
            ? runtimeExportUrl({
                  modelId: model.id,
                  environmentId: selectedEnvironmentId,
                  backend,
                  device: selectedDevice,
                  task: selectedTask,
                  variant,
                  executionMode: selectedMode,
                  executionHorizon: selectedMode === 'rtc' ? selectedHorizon : undefined,
                  maxGuidanceWeight: selectedMode === 'rtc' ? guidance : undefined,
              })
            : undefined;

    return (
        <Dialog>
            <Heading>Download runtime export</Heading>
            <Divider />
            <Content>
                <Picker
                    label='Execution'
                    items={executionModes}
                    selectedKey={selectedMode}
                    onSelectionChange={(key) => key !== null && setMode(key as SchemaExecutionConfig['mode'])}
                >
                    {(item) => <Item key={item.id}>{item.label}</Item>}
                </Picker>
                {selectedMode === 'rtc' && (
                    <>
                        <Slider
                            label='RTC execution horizon'
                            minValue={1}
                            maxValue={Math.floor(chunkSize / 2)}
                            step={1}
                            value={selectedHorizon}
                            onChange={setHorizon}
                        />
                        <Slider
                            label='RTC guidance weight'
                            minValue={0}
                            maxValue={20}
                            step={0.5}
                            value={guidance}
                            onChange={setGuidance}
                        />
                    </>
                )}
                <Picker
                    isRequired
                    label='Environment'
                    items={environments}
                    selectedKey={selectedEnvironmentId}
                    onSelectionChange={(key) => setEnvironmentId(key === null ? undefined : String(key))}
                >
                    {(item) => <Item key={item.id}>{item.name}</Item>}
                </Picker>
                <Picker
                    isRequired
                    label='Device'
                    items={devices}
                    selectedKey={selectedDevice}
                    onSelectionChange={(key) => setDevice(key === null ? undefined : String(key))}
                >
                    {(item) => <Item key={item.device}>{item.name}</Item>}
                </Picker>
                {tasks.length > 0 && (
                    <Picker
                        label='Task'
                        items={tasks.map((value) => ({ id: value, name: value }))}
                        selectedKey={selectedTask}
                        onSelectionChange={(key) => setTask(key === null ? undefined : String(key))}
                    >
                        {(item) => <Item key={item.id}>{item.name}</Item>}
                    </Picker>
                )}
            </Content>
            <ButtonGroup>
                <Button variant='secondary' onPress={close}>
                    Cancel
                </Button>
                <Button
                    variant='accent'
                    href={downloadUrl}
                    isDisabled={downloadUrl === undefined}
                    onPress={close}
                    target='_blank'
                    rel='noopener noreferrer'
                >
                    Download
                </Button>
            </ButtonGroup>
        </Dialog>
    );
};
