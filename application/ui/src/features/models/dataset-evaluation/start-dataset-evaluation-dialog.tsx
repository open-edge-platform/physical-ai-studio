import { Suspense, useMemo, useState } from 'react';

import {
    Button,
    ButtonGroup,
    Checkbox,
    Content,
    Dialog,
    Divider,
    Flex,
    Heading,
    Item,
    NumberField,
    Picker,
    ProgressCircle,
    Text,
    toast,
} from '@geti-ui/ui';
import { useNavigate } from 'react-router';

import { $api } from '../../../api/client';
import { SchemaEpisodeInfo, SchemaModel } from '../../../api/openapi-spec';
import { paths } from '../../../paths';
import {
    BackendSelection,
    defaultBackend,
    getDefaultInferenceDevice,
    getSupportedInferenceDevices,
    InferenceDevice,
} from '../backend-selection/backend-selection';

const MAX_FRAMES = 2000;
const PRESET_STRIDES = [1, 5, 10, 30];

const getDefaultBackend = (model: SchemaModel) =>
    model.available_backends.includes(defaultBackend)
        ? defaultBackend
        : (model.available_backends.at(0) ?? defaultBackend);

function estimateBytesPerFrame(policy: string): number {
    // Quantized uint8 + compressed attention + predicted action chunk.
    const normalized = policy.toLowerCase();
    if (normalized.includes('pi0')) return 45_000;
    if (normalized.includes('smolvla') || normalized.includes('molmo')) return 25_000;
    return 4_000;
}

function formatBytes(bytes: number): string {
    if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function sampledCount(length: number, stride: number): number {
    if (length <= 0) return 0;
    const base = Math.ceil(length / Math.max(1, stride));
    const lastIncluded = (base - 1) * stride === length - 1;
    return length > 1 && !lastIncluded ? base + 1 : base;
}

interface StartDatasetEvaluationDialogProps {
    close: () => void;
    model: SchemaModel;
}

export const StartDatasetEvaluationDialog = ({ close, model }: StartDatasetEvaluationDialogProps) => {
    const navigate = useNavigate();
    const { data: project } = $api.useQuery('get', '/api/projects/{project_id}', {
        params: { path: { project_id: model.project_id } },
    });
    const datasets = project?.datasets ?? [];
    const [datasetId, setDatasetId] = useState<string>(model.dataset_id ?? datasets[0]?.id ?? '');
    const effectiveDatasetId = datasetId || model.dataset_id || datasets[0]?.id || '';

    const { data: episodes = [], isLoading: loadingEpisodes } = $api.useQuery(
        'get',
        '/api/dataset/{dataset_id}/episodes',
        { params: { path: { dataset_id: effectiveDatasetId } } },
        { enabled: Boolean(effectiveDatasetId) }
    );

    const [selectedEpisodes, setSelectedEpisodes] = useState<number[]>([]);
    const [stride, setStride] = useState<number>(10);
    const [selectedInferenceDevice, setSelectedInferenceDevice] = useState<InferenceDevice | undefined>();
    const [searchText, setSearchText] = useState('');

    const { data: inferenceDevices = [], isLoading: loadingDevices } = $api.useQuery(
        'get',
        '/api/system/devices/inference'
    );
    const backend = selectedInferenceDevice?.backend ?? getDefaultBackend(model);
    const selectedDevice = getSupportedInferenceDevices(inferenceDevices, backend).find(
        (d) => d.device === selectedInferenceDevice?.device
    );
    const inferenceDevice = selectedDevice ?? getDefaultInferenceDevice(inferenceDevices, backend);

    const createEval = $api.useMutation('post', '/api/models/{model_id}/evaluations', {
        meta: {
            invalidates: [['get', '/api/models/{model_id}/evaluations', { params: { path: { model_id: model.id! } } }]],
        },
    });

    const filteredEpisodes = useMemo(() => {
        const q = searchText.trim().toLowerCase();
        const base = q
            ? episodes.filter(
                  (ep) => String(ep.episode_index).includes(q) || ep.tasks.some((t) => t.toLowerCase().includes(q))
              )
            : episodes;
        return base.slice(0, 100);
    }, [episodes, searchText]);

    const episodesByIndex = useMemo(() => {
        const map = new Map<number, SchemaEpisodeInfo>();
        for (const ep of episodes) map.set(ep.episode_index, ep);
        return map;
    }, [episodes]);

    const totalSampledFrames = useMemo(
        () =>
            selectedEpisodes.reduce((sum, idx) => {
                const ep = episodesByIndex.get(idx);
                return sum + (ep ? sampledCount(ep.length, stride) : 0);
            }, 0),
        [selectedEpisodes, episodesByIndex, stride]
    );

    const estimatedDisk = totalSampledFrames * estimateBytesPerFrame(model.policy);
    const exceedsCap = totalSampledFrames > MAX_FRAMES;

    const toggleEpisode = (idx: number) => {
        setSelectedEpisodes((prev) => (prev.includes(idx) ? prev.filter((x) => x !== idx) : [...prev, idx]));
    };

    const selectFirstN = (count: number) => {
        setSelectedEpisodes(filteredEpisodes.slice(0, count).map((ep) => ep.episode_index));
    };

    const onStart = async () => {
        if (!effectiveDatasetId || selectedEpisodes.length === 0 || !inferenceDevice) return;
        try {
            const run = await createEval.mutateAsync({
                params: { path: { model_id: model.id! } },
                body: {
                    dataset_id: effectiveDatasetId,
                    episode_indices: selectedEpisodes.toSorted((a, b) => a - b),
                    frame_stride: stride,
                    backend,
                    device: inferenceDevice.device,
                },
            });
            close();
            navigate(
                paths.project.models.evaluation({
                    project_id: model.project_id,
                    model_id: model.id!,
                    run_id: run.id,
                })
            );
        } catch (error) {
            toast.negative(error instanceof Error ? error.message : 'Could not start dataset evaluation.');
        }
    };

    return (
        <Dialog width='size-6000'>
            <Heading>Inspect model on dataset episodes</Heading>
            <Divider />
            <Content>
                <Flex direction='column' gap='size-200'>
                    <Picker
                        label='Dataset'
                        width='100%'
                        selectedKey={effectiveDatasetId || undefined}
                        onSelectionChange={(key) => {
                            if (key !== null) {
                                setDatasetId(String(key));
                                setSelectedEpisodes([]);
                            }
                        }}
                    >
                        {datasets.map((ds) => (
                            <Item key={ds.id!}>{ds.name}</Item>
                        ))}
                    </Picker>

                    <Flex direction='column' gap='size-100'>
                        <Flex alignItems='center' justifyContent='space-between' gap='size-100'>
                            <Text>
                                Episodes ({selectedEpisodes.length} selected of {episodes.length})
                            </Text>
                            <Flex gap='size-75'>
                                <Button variant='secondary' isQuiet onPress={() => selectFirstN(1)}>
                                    First 1
                                </Button>
                                <Button variant='secondary' isQuiet onPress={() => selectFirstN(5)}>
                                    First 5
                                </Button>
                                <Button variant='secondary' isQuiet onPress={() => setSelectedEpisodes([])}>
                                    Clear
                                </Button>
                            </Flex>
                        </Flex>
                        <input
                            type='search'
                            placeholder='Filter episodes by index or prompt…'
                            value={searchText}
                            onChange={(e) => setSearchText(e.target.value)}
                            style={{
                                padding: '6px 10px',
                                borderRadius: 4,
                                border: '1px solid var(--spectrum-global-color-gray-400)',
                                background: 'var(--spectrum-global-color-gray-75)',
                                color: 'inherit',
                                fontSize: 13,
                            }}
                        />
                        <div
                            style={{
                                maxHeight: 190,
                                overflowY: 'auto',
                                border: '1px solid var(--spectrum-global-color-gray-300)',
                                borderRadius: 6,
                                padding: 8,
                                display: 'flex',
                                flexDirection: 'column',
                                gap: 4,
                            }}
                        >
                            {loadingEpisodes ? (
                                <ProgressCircle aria-label='Loading episodes' isIndeterminate size='S' />
                            ) : filteredEpisodes.length === 0 ? (
                                <Text>No episodes found.</Text>
                            ) : (
                                filteredEpisodes.map((ep) => (
                                    <Checkbox
                                        key={ep.episode_index}
                                        isSelected={selectedEpisodes.includes(ep.episode_index)}
                                        onChange={() => toggleEpisode(ep.episode_index)}
                                    >
                                        #{ep.episode_index} ({ep.length} frames)
                                        {ep.tasks[0] ? ` — ${ep.tasks[0]}` : ''}
                                    </Checkbox>
                                ))
                            )}
                            {episodes.length > 100 && !searchText && (
                                <Text UNSAFE_style={{ opacity: 0.7, fontSize: 12 }}>
                                    Showing first 100 of {episodes.length} episodes. Use filter to find others.
                                </Text>
                            )}
                        </div>
                    </Flex>

                    <Flex alignItems='end' gap='size-150' wrap>
                        <NumberField
                            label='Evaluate every N frames'
                            value={stride}
                            minValue={1}
                            maxValue={300}
                            step={1}
                            width='size-2000'
                            onChange={(val) => {
                                if (Number.isInteger(val) && val >= 1) setStride(val);
                            }}
                        />
                        <Flex gap='size-75' alignItems='center'>
                            {PRESET_STRIDES.map((preset) => (
                                <Button
                                    key={preset}
                                    variant={stride === preset ? 'accent' : 'secondary'}
                                    isQuiet={stride !== preset}
                                    onPress={() => setStride(preset)}
                                >
                                    {preset === 1 ? 'Every frame' : `1/${preset}`}
                                </Button>
                            ))}
                        </Flex>
                    </Flex>

                    <div
                        style={{
                            padding: '8px 12px',
                            borderRadius: 6,
                            background: exceedsCap
                                ? 'rgba(215, 55, 63, 0.14)'
                                : 'var(--spectrum-global-color-gray-100)',
                            fontSize: 13,
                        }}
                    >
                        <strong>{totalSampledFrames}</strong> evaluated frames • est.{' '}
                        <strong>~{formatBytes(estimatedDisk)}</strong> cached on disk
                        {exceedsCap && (
                            <div style={{ color: 'var(--spectrum-global-color-red-600)', marginTop: 4 }}>
                                Exceeds the {MAX_FRAMES}-frame limit per run. Increase frame stride or pick fewer
                                episodes.
                            </div>
                        )}
                    </div>

                    <Suspense fallback={<ProgressCircle aria-label='Loading backends' isIndeterminate size='S' />}>
                        <BackendSelection
                            model={model}
                            inferenceDevice={inferenceDevice}
                            inferenceDevices={inferenceDevices}
                            setInferenceDevice={setSelectedInferenceDevice}
                        />
                    </Suspense>
                </Flex>
            </Content>
            <ButtonGroup>
                <Button variant='secondary' onPress={close}>
                    Cancel
                </Button>
                <Button
                    variant='accent'
                    isPending={createEval.isPending}
                    isDisabled={
                        loadingDevices ||
                        !effectiveDatasetId ||
                        selectedEpisodes.length === 0 ||
                        inferenceDevice === undefined ||
                        exceedsCap
                    }
                    onPress={() => void onStart()}
                >
                    Run inspection
                </Button>
            </ButtonGroup>
        </Dialog>
    );
};
