// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useMemo, useState } from 'react';

import {
    ActionButton,
    Button,
    Content,
    Dialog,
    DialogTrigger,
    Disclosure,
    DisclosurePanel,
    DisclosureTitle,
    Divider,
    FileTrigger,
    Flex,
    Heading,
    Item,
    NumberField,
    Picker,
    Slider,
    Switch,
    Text,
    ToggleButton,
    Tooltip,
    TooltipTrigger,
} from '@geti-ui/ui';

import { $api, fetchClient } from '../../api/client';
import { IMAGE_KEY_PREFIX } from '../datasets/use-dataset-cameras';
import { AlignmentMode, CameraAlignment, ReferenceSource } from './alignment-settings';
import { captureVideoFrame, readImageFile } from './reference-image';

const MODES: { mode: AlignmentMode; label: string; tooltip: string }[] = [
    { mode: 'blend', label: 'Blend', tooltip: 'Reference over the live image' },
    { mode: 'difference', label: 'Difference', tooltip: 'Dark where the images line up' },
    { mode: 'edges', label: 'Edges', tooltip: 'Outlines of the reference' },
];

const describeReference = (source: ReferenceSource) =>
    source.kind === 'file'
        ? source.name
        : `${source.datasetName} · ${source.camera} · episode ${source.episode} · frame ${source.frame}`;

/** Pick a frame of an episode of one of the project's datasets, for this camera (its backend key). */
const DatasetFramePicker = ({
    projectId,
    cameraKey,
    onPicked,
}: {
    projectId: string;
    cameraKey: string;
    onPicked: (reference: string, source: ReferenceSource) => void;
}) => {
    const { data: project } = $api.useQuery('get', '/api/projects/{project_id}', {
        params: { path: { project_id: projectId } },
    });
    const datasets = useMemo(() => project?.datasets ?? [], [project]);
    const [datasetId, setDatasetId] = useState<string | null>(null);
    useEffect(() => {
        if (datasetId === null && datasets.length > 0) {
            setDatasetId(datasets[0].id ?? null);
        }
    }, [datasetId, datasets]);

    const { data: episodes = [] } = $api.useQuery(
        'get',
        '/api/dataset/{dataset_id}/episodes',
        { params: { path: { dataset_id: datasetId ?? '' } } },
        { enabled: datasetId !== null }
    );
    const [episodeIndex, setEpisodeIndex] = useState(0);
    const [frame, setFrame] = useState(0);
    const episode = episodes.find((candidate) => candidate.episode_index === episodeIndex) ?? episodes[0];
    const videoKeys = Object.keys(episode?.videos ?? {});
    // The same camera in the dataset, else let the user choose (a camera may have been renamed since). The match wins
    // over an earlier choice: the chooser is hidden then.
    const [videoKey, setVideoKey] = useState<string | null>(null);
    const matching = videoKeys.find((key) => key === `${IMAGE_KEY_PREFIX}${cameraKey}` || key === cameraKey);
    const key = matching ?? (videoKey !== null && videoKeys.includes(videoKey) ? videoKey : (videoKeys[0] ?? null));
    // Forget a choice the dataset shown now does not have, so it does not come back with an earlier dataset.
    useEffect(() => {
        if (videoKey !== null && videoKeys.length > 0 && !videoKeys.includes(videoKey)) {
            setVideoKey(null);
        }
    }, [videoKey, videoKeys]);
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState<string | null>(null);

    const use = async () => {
        if (datasetId === null || episode === undefined || key === null) {
            return;
        }
        const video = episode.videos[key];
        const url = fetchClient.PATH('/api/dataset/{dataset_id}/video/{video_path}', {
            params: { path: { dataset_id: datasetId, video_path: video.path } },
        });
        const at = Math.min(frame, episode.length - 1);
        setBusy(true);
        setError(null);
        try {
            // Half a frame in, so the seek lands on this frame and not on the end of the one before.
            const reference = await captureVideoFrame(url, video.start + (at + 0.5) / episode.fps);
            const name = datasets.find((candidate) => candidate.id === datasetId)?.name ?? datasetId;
            const shortKey = key.startsWith(IMAGE_KEY_PREFIX) ? key.slice(IMAGE_KEY_PREFIX.length) : key;
            onPicked(reference, {
                kind: 'dataset',
                datasetId,
                datasetName: name,
                camera: shortKey,
                episode: episode.episode_index,
                frame: at,
            });
        } catch (failure) {
            setError((failure as Error).message);
        } finally {
            setBusy(false);
        }
    };

    if (datasets.length === 0) {
        return null;
    }
    return (
        <Flex direction='column' gap='size-100'>
            <Picker
                label='Dataset'
                width='100%'
                selectedKey={datasetId}
                onSelectionChange={(selected) => setDatasetId(selected === null ? null : String(selected))}
                items={datasets.map((dataset) => ({ id: dataset.id ?? '', name: dataset.name }))}
            >
                {(dataset) => <Item key={dataset.id}>{dataset.name}</Item>}
            </Picker>
            {videoKeys.length > 0 && matching === undefined && (
                <Picker
                    label='Dataset camera'
                    width='100%'
                    selectedKey={key}
                    onSelectionChange={(selected) => setVideoKey(selected === null ? null : String(selected))}
                    items={videoKeys.map((videoKeyName) => ({ id: videoKeyName }))}
                >
                    {(item) => <Item key={item.id}>{item.id}</Item>}
                </Picker>
            )}
            <Flex gap='size-100'>
                <NumberField
                    label={`Episode (${episodes.length})`}
                    value={episodeIndex}
                    onChange={(value) => setEpisodeIndex(Number.isFinite(value) ? value : 0)}
                    minValue={0}
                    maxValue={Math.max(0, episodes.length - 1)}
                    width='size-1600'
                />
                <NumberField
                    label={`Frame (${episode?.length ?? 0})`}
                    value={frame}
                    onChange={(value) => setFrame(Number.isFinite(value) ? value : 0)}
                    minValue={0}
                    maxValue={Math.max(0, (episode?.length ?? 1) - 1)}
                    width='size-1600'
                />
            </Flex>
            <Button variant='secondary' onPress={() => void use()} isDisabled={busy || key === null}>
                {busy ? 'Loading…' : 'Use frame'}
            </Button>
            {error && <Text UNSAFE_style={{ color: 'var(--spectrum-negative-visual-color)' }}>{error}</Text>}
        </Flex>
    );
};

/** Line a camera up with the view it was recorded from: a button on the camera view that opens the settings. */
export const AlignmentControls = ({
    projectId,
    camera,
    cameraKey,
    alignment,
}: {
    projectId: string;
    /** As shown to the user. */
    camera: string;
    /** The backend's key for `camera`, to find it in datasets. */
    cameraKey: string;
    alignment: CameraAlignment;
}) => {
    const { settings, update, visible, setVisible } = alignment;
    const [fileError, setFileError] = useState<string | null>(null);

    const picked = (reference: string, source: ReferenceSource) => {
        update({ reference, source });
        setVisible(true);
    };

    const upload = async (files: FileList | null) => {
        const file = files?.[0];
        if (!file) {
            return;
        }
        setFileError(null);
        try {
            picked(await readImageFile(file), { kind: 'file', name: file.name });
        } catch (error) {
            setFileError(`Not an image: ${(error as Error).message}`);
        }
    };

    return (
        <DialogTrigger type='popover' placement='bottom end'>
            <TooltipTrigger delay={300}>
                <ActionButton aria-label={`Align ${camera}`} isQuiet={!visible}>
                    <Text>Align</Text>
                </ActionButton>
                <Tooltip>Line the camera up with a reference image</Tooltip>
            </TooltipTrigger>
            <Dialog width='size-5000'>
                <Heading>Align {camera}</Heading>
                <Divider />
                <Content>
                    <Flex direction='column' gap='size-150'>
                        <Switch
                            isSelected={visible}
                            onChange={setVisible}
                            isDisabled={settings.reference === null}
                            isEmphasized
                        >
                            Show overlay
                        </Switch>
                        <div role='group' aria-label='Mode' style={{ display: 'flex', gap: 4 }}>
                            {MODES.map(({ mode, label, tooltip }) => (
                                <TooltipTrigger key={mode} delay={300}>
                                    <ToggleButton
                                        isSelected={settings.mode === mode}
                                        onChange={() => update({ mode })}
                                        isEmphasized
                                    >
                                        {label}
                                    </ToggleButton>
                                    <Tooltip>{tooltip}</Tooltip>
                                </TooltipTrigger>
                            ))}
                        </div>
                        <Slider
                            label='Opacity'
                            isDisabled={settings.mode === 'difference'}
                            width='100%'
                            value={Math.round(settings.opacity * 100)}
                            onChange={(value) => update({ opacity: value / 100 })}
                            minValue={0}
                            maxValue={100}
                            formatOptions={{ style: 'unit', unit: 'percent' }}
                        />
                        <Switch isSelected={settings.guides} onChange={(guides) => update({ guides })}>
                            Centre cross and grid
                        </Switch>
                        <Disclosure isQuiet defaultExpanded={settings.reference === null}>
                            <DisclosureTitle>
                                {settings.source === null ? 'Reference' : describeReference(settings.source)}
                            </DisclosureTitle>
                            <DisclosurePanel>
                                <Flex direction='column' gap='size-100'>
                                    <DatasetFramePicker projectId={projectId} cameraKey={cameraKey} onPicked={picked} />
                                    <FileTrigger
                                        acceptedFileTypes={['image/*']}
                                        onSelect={(files) => void upload(files)}
                                    >
                                        <Button variant='secondary'>Upload image</Button>
                                    </FileTrigger>
                                    {fileError && (
                                        <Text UNSAFE_style={{ color: 'var(--spectrum-negative-visual-color)' }}>
                                            {fileError}
                                        </Text>
                                    )}
                                </Flex>
                            </DisclosurePanel>
                        </Disclosure>
                    </Flex>
                </Content>
            </Dialog>
        </DialogTrigger>
    );
};
