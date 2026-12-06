import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import {
    ActionButton,
    Button,
    Divider,
    Flex,
    Grid,
    Heading,
    Icon,
    Item,
    Link,
    Loading,
    minmax,
    Picker,
    ProgressBar,
    Text,
    toast,
    View,
} from '@geti-ui/ui';
import { ChevronLeft, ChevronRight, Invisible, Pause, Play, StepBackward, Visible } from '@geti-ui/ui/icons';
import { useQuery } from '@tanstack/react-query';
import { useParams } from 'react-router';
import {
    CartesianGrid,
    Legend,
    Line,
    LineChart,
    ReferenceLine,
    ResponsiveContainer,
    Tooltip,
    XAxis,
    YAxis,
    type MouseHandlerDataParam,
} from 'recharts';

import { $api, fetchClient } from '../../../api/client';
import {
    SchemaAttentionSnapshot,
    SchemaDatasetEvaluationRun,
    SchemaEpisode,
    SchemaEpisodeEvaluationDetail,
    SchemaEpisodeVideo,
    SchemaEvaluatedFramePrediction,
    SchemaIntrospectionCapabilities,
    SchemaVisionMapOptions,
} from '../../../api/openapi-spec';
import { AppFooter } from '../../../components/app-footer/app-footer';
import { paths } from '../../../paths';
import { toMMSS } from '../../../utils';
import { useFittedMediaSize } from '../../cameras/use-fitted-media-size';
import { InlineAlert } from '../../robots/setup-wizard/shared/inline-alert';
import {
    loadOverlayPrefs,
    OverlayPrefs,
    paintHeatmap,
    saveOverlayPrefs,
} from '../../runtime-session/attention-colormap';
import { AttentionInspectorPanel } from '../../runtime-session/cells/attention-inspector-cell';

import headerClasses from '../../../routes/datasets/record/index.module.css';
import classes from './dataset-evaluation.module.css';

const JOINT_COLORS = ['#ff7300', '#387908', '#8884d8', '#82ca9d', '#ffbb28', '#a83279', '#aaffff'];

function defaultVisionOptions(caps: SchemaIntrospectionCapabilities | undefined): SchemaVisionMapOptions | null {
    const sources = caps?.sources ?? [];
    const source = sources.includes('attention') ? 'attention' : sources[0];
    if (!source) return null;
    return {
        source,
        layers: caps?.default_layers ?? null,
        head: 'auto',
        include_self: false,
        include_head_gallery: false,
    };
}

function findNearestEvaluatedFrame(
    frames: SchemaEvaluatedFramePrediction[],
    targetFrameIndex: number
): SchemaEvaluatedFramePrediction | null {
    if (frames.length === 0) return null;
    let best = frames[0];
    let bestDist = Math.abs(best.frame_index - targetFrameIndex);
    for (const candidate of frames) {
        const dist = Math.abs(candidate.frame_index - targetFrameIndex);
        if (dist < bestDist) {
            best = candidate;
            bestDist = dist;
        }
    }
    return best;
}

const EvaluationVideoPanel = ({
    cameraName,
    url,
    episodeVideo,
    currentTime,
    maxTime,
    isPlaying,
    snapshot,
    overlayPrefs,
    updateOverlayPrefs,
}: {
    cameraName: string;
    url: string | undefined;
    episodeVideo: SchemaEpisodeVideo | undefined;
    currentTime: number;
    maxTime: number;
    isPlaying: boolean;
    snapshot: SchemaAttentionSnapshot | null;
    overlayPrefs: OverlayPrefs;
    updateOverlayPrefs: (patch: Partial<OverlayPrefs>) => void;
}) => {
    const videoRef = useRef<HTMLVideoElement>(null);
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const [mediaSize, setMediaSize] = useState<{ w?: number; h?: number }>({});

    const grid = snapshot?.vision_maps?.[cameraName];
    const share = snapshot?.modality_shares?.[`camera:${cameraName}`];
    const isHidden = Boolean(overlayPrefs.hiddenCameras[cameraName]);

    useEffect(() => {
        const video = videoRef.current;
        const start = episodeVideo?.start;
        if (!video || start === undefined || !Number.isFinite(start)) return;
        const clampedOffset = Math.max(0, Math.min(currentTime, maxTime));
        const desired = start + clampedOffset;
        if (!isPlaying || Math.abs(video.currentTime - desired) > 0.2) {
            video.currentTime = desired;
        }
        if (isPlaying) {
            void video.play().catch(() => undefined);
        } else {
            video.pause();
        }
    }, [currentTime, maxTime, isPlaying, episodeVideo?.start]);

    useEffect(() => {
        if (!canvasRef.current || !grid?.[0]?.length || isHidden) return;
        paintHeatmap(canvasRef.current, grid, overlayPrefs.colormap, overlayPrefs.opacity);
    }, [grid, isHidden, overlayPrefs.colormap, overlayPrefs.opacity]);

    const { containerRef, width, height } = useFittedMediaSize(mediaSize.w, mediaSize.h);

    return (
        <div className={classes.videoCard}>
            <div className={classes.videoHeader}>
                <span>{cameraName}</span>
                <Flex alignItems='center' gap='size-75'>
                    {share !== undefined && <span className={classes.shareBadge}>{Math.round(share * 100)}%</span>}
                    <ActionButton
                        isQuiet
                        aria-label={isHidden ? `Show overlay for ${cameraName}` : `Hide overlay for ${cameraName}`}
                        onPress={() =>
                            updateOverlayPrefs({
                                hiddenCameras: { ...overlayPrefs.hiddenCameras, [cameraName]: !isHidden },
                            })
                        }
                    >
                        {isHidden ? <Invisible /> : <Visible />}
                    </ActionButton>
                </Flex>
            </div>
            <div ref={containerRef} className={classes.videoViewport}>
                <div style={{ position: 'relative', width: width ?? '100%', height: height ?? '100%' }}>
                    {url !== undefined && (
                        <video
                            ref={videoRef}
                            src={url}
                            preload='auto'
                            muted
                            width={width}
                            height={height}
                            onLoadedMetadata={(e) => {
                                setMediaSize({
                                    w: e.currentTarget.videoWidth,
                                    h: e.currentTarget.videoHeight,
                                });
                            }}
                            className={classes.videoElement}
                        />
                    )}
                    {!isHidden && grid?.[0]?.length ? (
                        <canvas
                            ref={canvasRef}
                            width={grid[0].length}
                            height={grid.length}
                            className={classes.heatmapCanvas}
                            role='img'
                            aria-label={`Vision overlay: ${cameraName}`}
                        />
                    ) : null}
                </div>
            </div>
        </div>
    );
};

const EvaluationErrorChart = ({
    episode,
    detail,
    currentTime,
    selectedJoint,
    onSelectJoint,
    onSeek,
}: {
    episode: SchemaEpisode;
    detail: SchemaEpisodeEvaluationDetail;
    currentTime: number;
    selectedJoint: string;
    onSelectJoint: (joint: string) => void;
    onSeek: (timeS: number) => void;
}) => {
    const fps = episode.fps;
    const jointNames = episode.action_keys.length > 0 ? episode.action_keys : detail.action_keys;
    const jointIndex = Math.max(0, jointNames.indexOf(selectedJoint));
    const currentFrameIndex = Math.round(currentTime * fps);
    const activeFrame = useMemo(
        () => findNearestEvaluatedFrame(detail.frames, currentFrameIndex),
        [detail.frames, currentFrameIndex]
    );

    // Base series changes only on episode/joint selection, not on every playback tick.
    const baseData = useMemo(() => {
        const evalByFrame = new Map<number, SchemaEvaluatedFramePrediction>();
        for (const f of detail.frames) evalByFrame.set(f.frame_index, f);
        return episode.actions.map((row, idx) => {
            const ev = evalByFrame.get(idx);
            return {
                time: Number((idx / fps).toFixed(3)),
                gt: row[jointIndex],
                pred: ev ? ev.step0_action[jointIndex] : undefined,
                mae: ev ? ev.step0_mae : undefined,
            };
        });
    }, [episode.actions, detail.frames, jointIndex, fps]);

    // Overlay only the active frame's predicted chunk; changes only when activeFrame changes.
    const chartData = useMemo(() => {
        if (!activeFrame) return baseData;
        const chunkByFrame = new Map<number, number>();
        for (let step = 0; step < activeFrame.predicted_chunk.length; step++) {
            const targetIdx = activeFrame.frame_index + step;
            if (targetIdx < episode.actions.length) {
                chunkByFrame.set(targetIdx, activeFrame.predicted_chunk[step][jointIndex]);
            }
        }
        return baseData.map((point, idx) => {
            const chunk = chunkByFrame.get(idx);
            return chunk === undefined ? point : { ...point, chunk };
        });
    }, [baseData, activeFrame, episode.actions.length, jointIndex]);

    const handleClick = useCallback(
        (state: MouseHandlerDataParam) => {
            if (state.activeLabel !== undefined) {
                const t = Number(state.activeLabel);
                if (Number.isFinite(t)) onSeek(t);
            }
        },
        [onSeek]
    );

    const perJointRanked = useMemo(() => {
        if (!activeFrame || activeFrame.per_joint_abs_error.length === 0) return [];
        return activeFrame.per_joint_abs_error
            .map((err, idx) => ({ name: jointNames[idx] ?? `joint_${idx}`, err }))
            .toSorted((a, b) => b.err - a.err);
    }, [activeFrame, jointNames]);

    return (
        <Flex direction='column' gap='size-100'>
            <Flex alignItems='center' justifyContent='space-between' gap='size-200' wrap>
                <Flex alignItems='center' gap='size-150'>
                    <Heading level={5} margin={0}>
                        Predicted vs. recorded action &amp; error
                    </Heading>
                    {jointNames.length > 0 && (
                        <Picker
                            aria-label='Joint'
                            selectedKey={jointNames[jointIndex]}
                            onSelectionChange={(key) => key !== null && onSelectJoint(String(key))}
                            width='size-2400'
                        >
                            {jointNames.map((name) => (
                                <Item key={name}>{name}</Item>
                            ))}
                        </Picker>
                    )}
                </Flex>
                {activeFrame && (
                    <Text UNSAFE_className={classes.mutedSmall}>
                        Sampled frame #{activeFrame.frame_index} • step-0 MAE:{' '}
                        <strong>{activeFrame.step0_mae.toFixed(3)}</strong> • chunk MAE:{' '}
                        <strong>{activeFrame.chunk_mae.toFixed(3)}</strong>
                    </Text>
                )}
            </Flex>

            {perJointRanked.length > 0 && (
                <div className={classes.jointErrors} aria-label='Per-joint absolute error at sampled frame'>
                    {perJointRanked.map(({ name, err }) => (
                        <button
                            key={name}
                            type='button'
                            className={`${classes.jointErrorChip} ${
                                name === jointNames[jointIndex] ? classes.jointErrorChipActive : ''
                            }`}
                            onClick={() => onSelectJoint(name)}
                        >
                            {name}: {err.toFixed(3)}
                        </button>
                    ))}
                </div>
            )}

            <div className={classes.chartWrap}>
                <ResponsiveContainer width='100%' height={220}>
                    <LineChart
                        data={chartData}
                        margin={{ top: 8, right: 24, left: 10, bottom: 8 }}
                        onClick={handleClick}
                    >
                        <CartesianGrid opacity={0.2} />
                        <XAxis
                            dataKey='time'
                            type='number'
                            domain={[0, Number((episode.length / fps).toFixed(2))]}
                            tickFormatter={(v: number) => `${Number(v.toFixed(1))}s`}
                        />
                        <YAxis
                            yAxisId='action'
                            label={{ value: 'Action', angle: -90, position: 'insideLeft', style: { fontSize: 11 } }}
                        />
                        <YAxis
                            yAxisId='mae'
                            orientation='right'
                            label={{ value: 'MAE', angle: 90, position: 'insideRight', style: { fontSize: 11 } }}
                        />
                        <Tooltip />
                        <Legend />
                        <Line
                            yAxisId='action'
                            type='monotone'
                            dataKey='gt'
                            name='Recorded'
                            stroke={JOINT_COLORS[0]}
                            dot={false}
                            isAnimationActive={false}
                        />
                        <Line
                            yAxisId='action'
                            type='monotone'
                            dataKey='pred'
                            name='Predicted (step 0)'
                            stroke='#38bdf8'
                            dot={{ r: 3 }}
                            isAnimationActive={false}
                        />
                        <Line
                            yAxisId='action'
                            type='monotone'
                            dataKey='chunk'
                            name='Predicted chunk (at playhead)'
                            stroke='#a78bfa'
                            strokeDasharray='4 3'
                            dot={false}
                            isAnimationActive={false}
                        />
                        <Line
                            yAxisId='mae'
                            type='monotone'
                            dataKey='mae'
                            name='Frame MAE (all joints)'
                            stroke='#f43f5e'
                            connectNulls
                            dot={{ r: 2 }}
                            isAnimationActive={false}
                        />
                        <ReferenceLine
                            yAxisId='action'
                            x={Number(currentTime.toFixed(3))}
                            stroke='var(--spectrum-global-color-gray-800)'
                        />
                    </LineChart>
                </ResponsiveContainer>
            </div>
        </Flex>
    );
};

const DatasetEvaluationContent = ({
    projectId,
    modelId,
    run,
}: {
    projectId: string;
    modelId: string;
    run: SchemaDatasetEvaluationRun;
}) => {
    const evaluatedEpisodes = useMemo(() => run.episodes ?? [], [run.episodes]);
    const [selectedEpisodeIndex, setSelectedEpisodeIndex] = useState<number>(
        evaluatedEpisodes[0]?.episode_index ?? run.episode_indices[0] ?? 0
    );

    const activeEpisodeIndex = evaluatedEpisodes.some((ep) => ep.episode_index === selectedEpisodeIndex)
        ? selectedEpisodeIndex
        : (evaluatedEpisodes[0]?.episode_index ?? run.episode_indices[0] ?? 0);

    const episodeReady = evaluatedEpisodes.some((ep) => ep.episode_index === activeEpisodeIndex);

    const {
        data: episode,
        isPending: loadingEpisode,
        isError: episodeError,
    } = $api.useQuery(
        'get',
        '/api/dataset/{dataset_id}/episodes/{episode_index}',
        { params: { path: { dataset_id: run.dataset_id, episode_index: activeEpisodeIndex } } },
        { enabled: episodeReady }
    );

    const cancelRun = $api.useMutation('post', '/api/models/{model_id}/evaluations/{run_id}/cancel', {
        meta: {
            invalidates: [
                [
                    'get',
                    '/api/models/{model_id}/evaluations/{run_id}',
                    { params: { path: { model_id: modelId, run_id: run.id } } },
                ],
            ],
        },
        onError: () => {
            toast.negative('Could not cancel dataset inspection.');
        },
    });

    const [options, setOptions] = useState<SchemaVisionMapOptions | null>(() =>
        defaultVisionOptions(run.introspection)
    );
    const [overlayPrefs, setOverlayPrefs] = useState<OverlayPrefs>(loadOverlayPrefs);
    const [currentTime, setCurrentTime] = useState(0);
    const currentTimeRef = useRef(0);
    currentTimeRef.current = currentTime;
    const [isPlaying, setIsPlaying] = useState(false);
    const [selectedJoint, setSelectedJoint] = useState('');

    useEffect(() => {
        if (options === null && (run.introspection?.sources?.length ?? 0) > 0) {
            setOptions(defaultVisionOptions(run.introspection));
        }
    }, [options, run.introspection]);

    const updateOverlayPrefs = useCallback((patch: Partial<OverlayPrefs>) => {
        setOverlayPrefs((prev) => {
            const next = { ...prev, ...patch };
            saveOverlayPrefs(next);
            return next;
        });
    }, []);

    const effectiveOptions: SchemaVisionMapOptions = useMemo(
        () =>
            options ?? {
                source: 'attention',
                head: 'auto',
                include_self: false,
                include_head_gallery: false,
            },
        [options]
    );

    // Pause gallery refreshes during playback so playing with the head explorer open does not spam POSTs.
    const [settledGalleryFrame, setSettledGalleryFrame] = useState<number | null>(null);

    const episodeOptions: SchemaVisionMapOptions = useMemo(
        () => ({ ...effectiveOptions, include_head_gallery: false }),
        [effectiveOptions]
    );

    const {
        data: detail,
        isFetching: loadingDetail,
        isError: detailError,
    } = useQuery({
        queryKey: ['dataset-evaluation-episode', modelId, run.id, activeEpisodeIndex, episodeOptions],
        enabled: episodeReady,
        placeholderData: (previousData) =>
            previousData && previousData.run_id === run.id && previousData.episode_index === activeEpisodeIndex
                ? previousData
                : undefined,
        queryFn: async () => {
            const { data, error } = await fetchClient.POST(
                '/api/models/{model_id}/evaluations/{run_id}/episodes/{episode_index}',
                {
                    params: {
                        path: {
                            model_id: modelId,
                            run_id: run.id,
                            episode_index: activeEpisodeIndex,
                        },
                    },
                    body: {
                        options: episodeOptions,
                        gallery_frame_index: null,
                        gallery_only: false,
                    },
                }
            );
            if (error || !data) {
                throw new Error('Could not load episode inspection data.');
            }
            return data;
        },
    });

    const { data: galleryDetail } = useQuery({
        queryKey: [
            'dataset-evaluation-gallery',
            modelId,
            run.id,
            activeEpisodeIndex,
            effectiveOptions.source,
            effectiveOptions.layers,
            settledGalleryFrame,
        ],
        enabled: episodeReady && Boolean(effectiveOptions.include_head_gallery) && settledGalleryFrame !== null,
        placeholderData: (previousData) =>
            previousData && previousData.run_id === run.id && previousData.episode_index === activeEpisodeIndex
                ? previousData
                : undefined,
        queryFn: async () => {
            const { data, error } = await fetchClient.POST(
                '/api/models/{model_id}/evaluations/{run_id}/episodes/{episode_index}',
                {
                    params: {
                        path: {
                            model_id: modelId,
                            run_id: run.id,
                            episode_index: activeEpisodeIndex,
                        },
                    },
                    body: {
                        options: { ...effectiveOptions, include_head_gallery: true },
                        gallery_frame_index: settledGalleryFrame,
                        gallery_only: true,
                    },
                }
            );
            if (error || !data) {
                throw new Error('Could not load head gallery.');
            }
            return data;
        },
    });

    useEffect(() => {
        if (detail?.action_keys[0]) {
            setSelectedJoint((prev) => prev || detail.action_keys[0]);
        }
    }, [detail?.action_keys]);

    const fps = episode?.fps ?? detail?.fps ?? 30;
    const episodeLength = episode?.length ?? detail?.length ?? 0;
    const maxFrameIndex = Math.max(0, episodeLength - 1);
    const maxTime = episodeLength > 0 ? maxFrameIndex / fps : 0;
    const currentFrameIndex = Math.min(maxFrameIndex, Math.max(0, Math.round(currentTime * fps)));

    const nearestFrame = useMemo(
        () => (detail ? findNearestEvaluatedFrame(detail.frames, currentFrameIndex) : null),
        [detail, currentFrameIndex]
    );

    useEffect(() => {
        if (effectiveOptions.include_head_gallery && !isPlaying && nearestFrame) {
            setSettledGalleryFrame(nearestFrame.frame_index);
        }
    }, [effectiveOptions.include_head_gallery, isPlaying, nearestFrame]);

    useEffect(() => {
        setCurrentTime(0);
        setIsPlaying(false);
        setSettledGalleryFrame(null);
    }, [activeEpisodeIndex]);

    // Run playback off a ref start time so currentTime updates do not tear down and recreate the interval.
    useEffect(() => {
        if (!isPlaying || maxTime <= 0) return;
        const startWall = performance.now();
        const startMedia = currentTimeRef.current >= maxTime ? 0 : currentTimeRef.current;
        const id = window.setInterval(() => {
            const next = startMedia + (performance.now() - startWall) / 1000;
            if (next >= maxTime) {
                setCurrentTime(maxTime);
                setIsPlaying(false);
            } else {
                setCurrentTime(next);
            }
        }, 1000 / 30);
        return () => window.clearInterval(id);
    }, [isPlaying, maxTime]);

    const stepEvaluatedFrame = useCallback(
        (delta: -1 | 1) => {
            if (!detail || detail.frames.length === 0) return;
            setIsPlaying(false);
            const idx = detail.frames.findIndex((f) => f.frame_index === nearestFrame?.frame_index);
            const nextIdx = Math.max(0, Math.min(detail.frames.length - 1, (idx === -1 ? 0 : idx) + delta));
            setCurrentTime(detail.frames[nextIdx].frame_index / fps);
        },
        [detail, nearestFrame, fps]
    );

    useEffect(() => {
        const onKeyDown = (event: KeyboardEvent) => {
            const target = event.target as HTMLElement | null;
            if (target && ['INPUT', 'TEXTAREA', 'SELECT', 'BUTTON'].includes(target.tagName)) return;
            if (event.code === 'Space') {
                event.preventDefault();
                setIsPlaying((playing) => !playing);
            } else if (event.key === 'ArrowLeft') {
                event.preventDefault();
                stepEvaluatedFrame(-1);
            } else if (event.key === 'ArrowRight') {
                event.preventDefault();
                stepEvaluatedFrame(1);
            }
        };
        window.addEventListener('keydown', onKeyDown);
        return () => window.removeEventListener('keydown', onKeyDown);
    }, [stepEvaluatedFrame]);

    const activeSnapshot: SchemaAttentionSnapshot | null = useMemo(() => {
        if (!detail || !nearestFrame) return null;
        const base = detail.attention?.[String(nearestFrame.frame_index)] ?? null;
        const gallery =
            effectiveOptions.include_head_gallery && settledGalleryFrame !== null
                ? galleryDetail?.attention?.[String(settledGalleryFrame)]?.head_gallery
                : undefined;
        if (!base && !gallery) return null;
        return gallery ? { ...(base ?? {}), head_gallery: gallery } : base;
    }, [detail, nearestFrame, effectiveOptions.include_head_gallery, settledGalleryFrame, galleryDetail]);

    const modalityHistory = useMemo(() => {
        if (!detail) return [];
        return detail.frames.map((frame) => {
            const shares = detail.attention?.[String(frame.frame_index)]?.modality_shares ?? {};
            const vision = Object.entries(shares)
                .filter(([k]) => k.startsWith('camera:'))
                .reduce((acc, [, v]) => acc + v, 0);
            return {
                vision,
                state: shares.state ?? 0,
                prompt: (shares.prompt ?? 0) + (shares.task ?? 0),
            };
        });
    }, [detail]);

    const activeSummary = evaluatedEpisodes.find((ep) => ep.episode_index === activeEpisodeIndex);
    const isRunning = run.status === 'pending' || run.status === 'running';
    const variantLabel = run.variant && run.variant !== 'original' ? ` ${run.variant.toUpperCase()}` : '';

    return (
        <Grid
            areas={['header', 'content', 'footer']}
            UNSAFE_style={{
                // eslint-disable-next-line max-len
                gridTemplateRows: `var(--spectrum-global-dimension-size-800, 4rem) ${minmax(0, '1fr')} var(--spectrum-global-dimension-size-400)`,
            }}
            minHeight={0}
            height='100%'
        >
            <View backgroundColor='gray-300' gridArea='header'>
                <Flex height='100%' alignItems='center' justifyContent='space-between' marginX='1rem'>
                    <Link href={paths.project.models.index({ project_id: projectId })} isQuiet variant='overBackground'>
                        <div>
                            <Flex direction='row' gap='size-200' alignItems='center'>
                                <Icon>
                                    <ChevronLeft />
                                </Icon>
                                <Flex direction='column'>
                                    <Text UNSAFE_className={headerClasses.headerText}>
                                        Dataset inspection — {run.model_name}
                                    </Text>
                                    <Text UNSAFE_className={headerClasses.subHeaderText}>
                                        {run.dataset_name} • {run.backend.toUpperCase()}
                                        {variantLabel} ({run.device}) • stride {run.frame_stride}
                                    </Text>
                                </Flex>
                            </Flex>
                        </div>
                    </Link>

                    <Flex alignItems='center' gap='size-150'>
                        {isRunning && (
                            <Button
                                variant='secondary'
                                isPending={cancelRun.isPending}
                                onPress={() =>
                                    cancelRun.mutate({ params: { path: { model_id: modelId, run_id: run.id } } })
                                }
                            >
                                Cancel run
                            </Button>
                        )}
                        {evaluatedEpisodes.length > 0 && (
                            <Picker
                                aria-label='Episode'
                                selectedKey={String(activeEpisodeIndex)}
                                onSelectionChange={(key) => key !== null && setSelectedEpisodeIndex(Number(key))}
                                width='size-3600'
                            >
                                {evaluatedEpisodes.map((ep) => {
                                    const label =
                                        `Ep #${ep.episode_index} • MAE ${ep.mae.toFixed(3)}` +
                                        ` (${ep.evaluated_frames} pts)`;
                                    return <Item key={String(ep.episode_index)}>{label}</Item>;
                                })}
                            </Picker>
                        )}
                        {activeSummary && (
                            <Button
                                variant='secondary'
                                onPress={() => {
                                    setIsPlaying(false);
                                    setCurrentTime(activeSummary.worst_frame_index / activeSummary.fps);
                                }}
                            >
                                Jump to worst error (#{activeSummary.worst_frame_index})
                            </Button>
                        )}
                    </Flex>
                </Flex>
            </View>

            <View
                gridArea='content'
                minHeight={0}
                height='100%'
                padding='size-200'
                UNSAFE_style={{ overflowY: 'auto' }}
            >
                <Flex direction='column' gap='size-200' height='100%'>
                    {isRunning && (
                        <View padding='size-150' backgroundColor='gray-100' borderRadius='regular'>
                            <ProgressBar
                                label={
                                    run.frames_total > 0
                                        ? `Inspecting dataset frames (${run.frames_done} / ${run.frames_total})`
                                        : 'Loading model and preparing attention taps…'
                                }
                                value={Math.round(run.progress * 100)}
                                isIndeterminate={run.frames_total === 0}
                                width='100%'
                            />
                        </View>
                    )}

                    {run.status === 'failed' && (
                        <InlineAlert variant='error'>Inspection failed: {run.error ?? 'Unknown error.'}</InlineAlert>
                    )}

                    {run.status === 'cancelled' && !episodeReady && (
                        <InlineAlert variant='warning'>
                            Inspection was cancelled before any episode completed.
                        </InlineAlert>
                    )}

                    {!episodeReady ? (
                        isRunning ? (
                            <Flex flex alignItems='center' justifyContent='center'>
                                <Loading mode='inline' />
                            </Flex>
                        ) : null
                    ) : episodeError || detailError || (!loadingEpisode && episode === null) ? (
                        <InlineAlert variant='error'>
                            Could not load episode #{activeEpisodeIndex} inspection data.
                        </InlineAlert>
                    ) : !episode || !detail ? (
                        <Flex flex alignItems='center' justifyContent='center'>
                            <Loading mode='inline' />
                        </Flex>
                    ) : (
                        <>
                            {detail.dataset_stale && (
                                <InlineAlert variant='warning'>
                                    The dataset was modified after this inspection ran. Displayed footage or prompts may
                                    no longer match the cached predictions; re-run inspection for fresh results.
                                </InlineAlert>
                            )}
                            {episode.tasks.length > 0 && (
                                <Text UNSAFE_style={{ fontSize: 13, opacity: 0.9 }}>
                                    <strong>Task:</strong> {episode.tasks.join(', ')}
                                </Text>
                            )}

                            <div className={classes.workspaceGrid}>
                                <div
                                    className={`${classes.videoGrid} ${
                                        Object.keys(episode.videos).length > 1 ? classes.videoGridMulti : ''
                                    }`}
                                >
                                    {Object.entries(episode.videos).map(([videoId, epVideo]) => {
                                        const cameraName = videoId.replace('observation.images.', '');
                                        const url = fetchClient.PATH('/api/dataset/{dataset_id}/video/{video_path}', {
                                            params: {
                                                path: { dataset_id: run.dataset_id, video_path: epVideo.path },
                                            },
                                        });
                                        return (
                                            <EvaluationVideoPanel
                                                key={`${activeEpisodeIndex}-${videoId}`}
                                                cameraName={cameraName}
                                                url={url}
                                                episodeVideo={epVideo}
                                                currentTime={currentTime}
                                                maxTime={maxTime}
                                                isPlaying={isPlaying}
                                                snapshot={activeSnapshot}
                                                overlayPrefs={overlayPrefs}
                                                updateOverlayPrefs={updateOverlayPrefs}
                                            />
                                        );
                                    })}
                                </div>

                                <div
                                    className={`${classes.inspectorPanel} ${
                                        loadingDetail ? classes.inspectorPanelLoading : ''
                                    }`}
                                >
                                    <AttentionInspectorPanel
                                        caps={detail.introspection}
                                        options={options}
                                        snapshot={activeSnapshot}
                                        overlayPrefs={overlayPrefs}
                                        updateOverlayPrefs={updateOverlayPrefs}
                                        onChangeOptions={setOptions}
                                        history={modalityHistory}
                                        emptyText='No attention taps available for this model export.'
                                        waitingText='Scrub to a sampled frame to inspect attention.'
                                    />
                                </div>
                            </div>

                            <Flex alignItems='center' gap='size-100'>
                                <ActionButton
                                    aria-label='Rewind'
                                    isQuiet
                                    onPress={() => {
                                        setIsPlaying(false);
                                        setCurrentTime(0);
                                    }}
                                >
                                    <StepBackward />
                                </ActionButton>
                                <ActionButton
                                    aria-label='Previous sampled frame'
                                    isQuiet
                                    onPress={() => stepEvaluatedFrame(-1)}
                                >
                                    <ChevronLeft />
                                </ActionButton>
                                <ActionButton
                                    aria-label={isPlaying ? 'Pause' : 'Play'}
                                    isQuiet
                                    onPress={() => setIsPlaying((p) => !p)}
                                >
                                    {isPlaying ? <Pause /> : <Play />}
                                </ActionButton>
                                <ActionButton
                                    aria-label='Next sampled frame'
                                    isQuiet
                                    onPress={() => stepEvaluatedFrame(1)}
                                >
                                    <ChevronRight />
                                </ActionButton>
                                <div className={classes.scrubberWrap}>
                                    <input
                                        type='range'
                                        min={0}
                                        max={maxTime || 1}
                                        step={1 / fps}
                                        value={Math.min(currentTime, maxTime)}
                                        onChange={(e) => {
                                            setIsPlaying(false);
                                            setCurrentTime(Math.min(Number(e.target.value), maxTime));
                                        }}
                                        className={classes.scrubberInput}
                                        aria-label='Episode timeline'
                                    />
                                    {episode.length > 1 && (
                                        <div className={classes.scrubberTicks} aria-hidden='true'>
                                            {detail.frames.map((frame) => {
                                                const pct = (frame.frame_index / (episode.length - 1)) * 100;
                                                const isWorst = activeSummary?.worst_frame_index === frame.frame_index;
                                                return (
                                                    <span
                                                        key={frame.frame_index}
                                                        className={`${classes.scrubberTick} ${
                                                            isWorst ? classes.scrubberTickWorst : ''
                                                        }`}
                                                        style={{ left: `${pct}%` }}
                                                    />
                                                );
                                            })}
                                        </div>
                                    )}
                                </div>
                                <Text UNSAFE_className={classes.timeReadout}>
                                    {toMMSS(Math.min(currentTime, maxTime))} / {toMMSS(maxTime)} (f{currentFrameIndex}
                                    {nearestFrame && nearestFrame.frame_index !== currentFrameIndex
                                        ? ` → #${nearestFrame.frame_index}`
                                        : ''}
                                    )
                                </Text>
                            </Flex>

                            <Divider size='S' />

                            <EvaluationErrorChart
                                episode={episode}
                                detail={detail}
                                currentTime={currentTime}
                                selectedJoint={selectedJoint || detail.action_keys[0] || ''}
                                onSelectJoint={setSelectedJoint}
                                onSeek={(t) => {
                                    setIsPlaying(false);
                                    setCurrentTime(Math.max(0, Math.min(t, maxTime)));
                                }}
                            />
                        </>
                    )}
                </Flex>
            </View>
            <AppFooter />
        </Grid>
    );
};

export const DatasetEvaluationPage = () => {
    const {
        project_id = '',
        model_id = '',
        run_id = '',
    } = useParams<{
        project_id: string;
        model_id: string;
        run_id: string;
    }>();

    const {
        data: run,
        isError,
        error,
    } = $api.useQuery(
        'get',
        '/api/models/{model_id}/evaluations/{run_id}',
        { params: { path: { model_id, run_id } } },
        {
            enabled: Boolean(model_id && run_id),
            refetchInterval: (query) => {
                const status = query.state.data?.status;
                return status === 'pending' || status === 'running' ? 1500 : false;
            },
        }
    );

    if (isError) {
        return (
            <Flex direction='column' alignItems='center' justifyContent='center' height='100%' gap='size-200'>
                <InlineAlert variant='error'>
                    Could not load dataset inspection run.{' '}
                    {error instanceof Error ? error.message : 'It may have been deleted.'}
                </InlineAlert>
                <Link href={paths.project.models.index({ project_id })}>Back to models</Link>
            </Flex>
        );
    }

    if (!run) {
        return <Loading mode='fullscreen' />;
    }

    return <DatasetEvaluationContent projectId={project_id} modelId={model_id} run={run} />;
};
