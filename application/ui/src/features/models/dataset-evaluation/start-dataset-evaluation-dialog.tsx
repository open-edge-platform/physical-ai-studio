import { Suspense, useEffect, useMemo, useState } from 'react';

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
    SearchField,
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
import { ModelFormatSelection, useModelFormatSelection } from '../model-formats/model-format-selection';

import classes from './dataset-evaluation.module.css';

const MAX_FRAMES = 2000;
const MAX_EPISODES = 50;
const PRESET_STRIDES = [1, 5, 10, 30];

const SUPPORTED_BACKENDS = ['openvino', 'torch'] as const;

const getDefaultBackend = (model: SchemaModel) => {
    const supported = model.available_backends.filter((b) => (SUPPORTED_BACKENDS as readonly string[]).includes(b));
    if (supported.includes(defaultBackend)) return defaultBackend;
    return supported.at(0) ?? defaultBackend;
};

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
    const [hasEditedSelection, setHasEditedSelection] = useState(false);
    const [stride, setStride] = useState<number>(10);
    const [selectedInferenceDevice, setSelectedInferenceDevice] = useState<InferenceDevice | undefined>();
    const [searchText, setSearchText] = useState('');

    // Pre-select the first episode so the common single-episode inspection path is one click.
    useEffect(() => {
        if (!hasEditedSelection && selectedEpisodes.length === 0 && episodes.length > 0) {
            setSelectedEpisodes([episodes[0].episode_index]);
        }
    }, [episodes, hasEditedSelection, selectedEpisodes.length]);

    const { data: inferenceDevices = [], isLoading: loadingDevices } = $api.useQuery(
        'get',
        '/api/system/devices/inference'
    );
    const backend = selectedInferenceDevice?.backend ?? getDefaultBackend(model);
    const formatSelection = useModelFormatSelection(model.id, backend);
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
    const exceedsFrames = totalSampledFrames > MAX_FRAMES;
    const exceedsEpisodes = selectedEpisodes.length > MAX_EPISODES;
    const exceedsCap = exceedsFrames || exceedsEpisodes;

    const toggleEpisode = (idx: number) => {
        setHasEditedSelection(true);
        setSelectedEpisodes((prev) => (prev.includes(idx) ? prev.filter((x) => x !== idx) : [...prev, idx]));
    };

    const selectFirstN = (count: number) => {
        setHasEditedSelection(true);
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
                    variant: formatSelection.formatId,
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
            const detail =
                error && typeof error === 'object' && 'detail' in error && typeof error.detail === 'string'
                    ? error.detail
                    : error instanceof Error
                      ? error.message
                      : 'Could not start dataset inspection.';
            toast.negative(detail);
        }
    };

    return (
        <Dialog width='size-6000'>
            <Heading>Dataset inspection</Heading>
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
                                setHasEditedSelection(false);
                            }
                        }}
                    >
                        {datasets.map((ds) => (
                            <Item key={ds.id!}>{ds.name}</Item>
                        ))}
                    </Picker>

                    <Flex direction='column' gap='size-100'>
                        <Flex alignItems='center' justifyContent='space-between' gap='size-100' wrap>
                            <Text>
                                Episodes ({selectedEpisodes.length} selected of {episodes.length})
                            </Text>
                            <Flex gap='size-75' UNSAFE_style={{ flexShrink: 0 }}>
                                <Button variant='secondary' isQuiet onPress={() => selectFirstN(1)}>
                                    First 1
                                </Button>
                                <Button variant='secondary' isQuiet onPress={() => selectFirstN(5)}>
                                    First 5
                                </Button>
                                <Button
                                    variant='secondary'
                                    isQuiet
                                    onPress={() => {
                                        setHasEditedSelection(true);
                                        setSelectedEpisodes([]);
                                    }}
                                >
                                    Clear
                                </Button>
                            </Flex>
                        </Flex>
                        <SearchField
                            aria-label='Filter episodes by index or prompt'
                            placeholder='Filter episodes by index or prompt…'
                            width='100%'
                            value={searchText}
                            onChange={setSearchText}
                        />
                        <div className={classes.episodeList}>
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
                                <Text UNSAFE_className={classes.mutedSmall}>
                                    Showing first 100 of {episodes.length} episodes. Use filter to find others.
                                </Text>
                            )}
                        </div>
                    </Flex>

                    <Flex alignItems='end' gap='size-150' wrap>
                        <NumberField
                            label='Inspect every N frames'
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

                    <div className={`${classes.estimateBox} ${exceedsCap ? classes.estimateBoxError : ''}`}>
                        <strong>{totalSampledFrames}</strong> sampled frames • est.{' '}
                        <strong>~{formatBytes(estimatedDisk)}</strong> cached on disk
                        {exceedsEpisodes && (
                            <div className={classes.errorText}>
                                Exceeds the {MAX_EPISODES}-episode limit per run. Select fewer episodes.
                            </div>
                        )}
                        {exceedsFrames && (
                            <div className={classes.errorText}>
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
                        {formatSelection.formats.length > 1 && (
                            <ModelFormatSelection
                                formats={formatSelection.formats}
                                formatId={formatSelection.formatId}
                                onChange={formatSelection.setFormatId}
                            />
                        )}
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
                        formatSelection.isPending ||
                        formatSelection.isError ||
                        formatSelection.selected === undefined ||
                        !effectiveDatasetId ||
                        selectedEpisodes.length === 0 ||
                        inferenceDevice === undefined ||
                        exceedsCap
                    }
                    onPress={() => void onStart()}
                >
                    Start inspection
                </Button>
            </ButtonGroup>
        </Dialog>
    );
};
