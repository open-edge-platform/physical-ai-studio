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
    View,
} from '@geti-ui/ui';
import { ChevronLeft, Invisible, Pause, Play, StepBackward, Visible } from '@geti-ui/ui/icons';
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
import {
    loadOverlayPrefs,
    OverlayPrefs,
    paintHeatmap,
    saveOverlayPrefs,
} from '../../runtime-session/attention-colormap';
import { AttentionInspectorPanel } from '../../runtime-session/cells/attention-inspector-cell';

import headerClasses from '../../../routes/datasets/record/index.module.css';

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
    isPlaying,
    snapshot,
    overlayPrefs,
    updateOverlayPrefs,
}: {
    cameraName: string;
    url: string | undefined;
    episodeVideo: SchemaEpisodeVideo | undefined;
    currentTime: number;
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
        const desired = start + currentTime;
        if (Math.abs(video.currentTime - desired) > 0.08 || !isPlaying) {
            video.currentTime = desired;
        }
        if (isPlaying) {
            void video.play().catch(() => undefined);
        } else {
            video.pause();
        }
    }, [currentTime, isPlaying, episodeVideo?.start]);

    useEffect(() => {
        if (!canvasRef.current || !grid?.[0]?.length || isHidden) return;
        paintHeatmap(canvasRef.current, grid, overlayPrefs.colormap, overlayPrefs.opacity);
    }, [grid, isHidden, overlayPrefs.colormap, overlayPrefs.opacity]);

    const { containerRef, width, height } = useFittedMediaSize(mediaSize.w, mediaSize.h);

    return (
        <div
            style={{
                display: 'flex',
                flexDirection: 'column',
                background: 'var(--spectrum-global-color-gray-100)',
                borderRadius: 6,
                border: '1px solid var(--spectrum-global-color-gray-300)',
                overflow: 'hidden',
                minHeight: 240,
            }}
        >
            <div
                style={{
                    padding: '6px 10px',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    borderBottom: '1px solid var(--spectrum-global-color-gray-300)',
                    fontSize: 12,
                    fontWeight: 600,
                }}
            >
                <span>{cameraName}</span>
                <Flex alignItems='center' gap='size-75'>
                    {share !== undefined && (
                        <span
                            style={{
                                background: 'rgba(15, 17, 23, 0.78)',
                                color: '#eef1f7',
                                padding: '1px 7px',
                                borderRadius: 999,
                            }}
                        >
                            {Math.round(share * 100)}%
                        </span>
                    )}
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
            <div
                ref={containerRef}
                style={{
                    flex: 1,
                    position: 'relative',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    background: '#0d0f14',
                    minHeight: 200,
                }}
            >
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
                            style={{ display: 'block', width: '100%', height: '100%', objectFit: 'contain' }}
                        />
                    )}
                    {!isHidden && grid?.[0]?.length ? (
                        <canvas
                            ref={canvasRef}
                            width={grid[0].length}
                            height={grid.length}
                            style={{
                                position: 'absolute',
                                inset: 0,
                                width: '100%',
                                height: '100%',
                                pointerEvents: 'none',
                            }}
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

    const chartData = useMemo(() => {
        const evalByFrame = new Map<number, SchemaEvaluatedFramePrediction>();
        for (const f of detail.frames) evalByFrame.set(f.frame_index, f);

        const chunkByFrame = new Map<number, number>();
        if (activeFrame) {
            for (let step = 0; step < activeFrame.predicted_chunk.length; step++) {
                const targetIdx = activeFrame.frame_index + step;
                if (targetIdx < episode.actions.length) {
                    chunkByFrame.set(targetIdx, activeFrame.predicted_chunk[step][jointIndex]);
                }
            }
        }

        return episode.actions.map((row, idx) => {
            const ev = evalByFrame.get(idx);
            return {
                time: Number((idx / fps).toFixed(3)),
                gt: row[jointIndex],
                pred: ev ? ev.step0_action[jointIndex] : undefined,
                chunk: chunkByFrame.get(idx),
                mae: ev ? ev.step0_mae : undefined,
            };
        });
    }, [episode.actions, detail.frames, activeFrame, jointIndex, fps]);

    const handleClick = useCallback(
        (state: MouseHandlerDataParam) => {
            if (state.activeLabel !== undefined) {
                const t = Number(state.activeLabel);
                if (Number.isFinite(t)) onSeek(t);
            }
        },
        [onSeek]
    );

    return (
        <Flex direction='column' gap='size-100'>
            <Flex alignItems='center' justifyContent='space-between' gap='size-200' wrap>
                <Flex alignItems='center' gap='size-150'>
                    <Heading level={5} margin={0}>
                        Predicted vs. recorded action & error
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
                    <Text UNSAFE_style={{ fontSize: 12, opacity: 0.85 }}>
                        Evaluated frame #{activeFrame.frame_index} • step-0 MAE:{' '}
                        <strong>{activeFrame.step0_mae.toFixed(3)}</strong> • chunk MAE:{' '}
                        <strong>{activeFrame.chunk_mae.toFixed(3)}</strong>
                    </Text>
                )}
            </Flex>

            <ResponsiveContainer width='100%' height={220}>
                <LineChart data={chartData} margin={{ top: 8, right: 20, left: 10, bottom: 8 }} onClick={handleClick}>
                    <CartesianGrid opacity={0.2} />
                    <XAxis dataKey='time' type='number' domain={[0, episode.length / fps]} unit='s' />
                    <YAxis yAxisId='action' />
                    <YAxis yAxisId='mae' orientation='right' />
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
                        connectNulls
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
                    <ReferenceLine yAxisId='action' x={Number(currentTime.toFixed(3))} stroke='#ffffff' />
                </LineChart>
            </ResponsiveContainer>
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

    const { data: episode } = $api.useQuery(
        'get',
        '/api/dataset/{dataset_id}/episodes/{episode_index}',
        { params: { path: { dataset_id: run.dataset_id, episode_index: activeEpisodeIndex } } },
        { enabled: episodeReady }
    );

    const [options, setOptions] = useState<SchemaVisionMapOptions | null>(() =>
        defaultVisionOptions(run.introspection)
    );
    const [overlayPrefs, setOverlayPrefs] = useState<OverlayPrefs>(loadOverlayPrefs);
    const [currentTime, setCurrentTime] = useState(0);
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

    const [detail, setDetail] = useState<SchemaEpisodeEvaluationDetail | null>(null);
    const [loadingDetail, setLoadingDetail] = useState(false);

    const fps = episode?.fps ?? detail?.fps ?? 30;
    const duration = episode ? episode.length / episode.fps : detail ? detail.length / detail.fps : 0;
    const currentFrameIndex = Math.round(currentTime * fps);

    const nearestFrame = useMemo(
        () => (detail ? findNearestEvaluatedFrame(detail.frames, currentFrameIndex) : null),
        [detail, currentFrameIndex]
    );
    const galleryFrameIndex = options?.include_head_gallery ? (nearestFrame?.frame_index ?? null) : null;

    useEffect(() => {
        if (!episodeReady) {
            setDetail(null);
            return;
        }
        let cancelled = false;
        setLoadingDetail(true);
        void fetchClient
            .POST('/api/models/{model_id}/evaluations/{run_id}/episodes/{episode_index}', {
                params: {
                    path: {
                        model_id: modelId,
                        run_id: run.id,
                        episode_index: activeEpisodeIndex,
                    },
                },
                body: {
                    options: options ?? {
                        source: 'attention',
                        head: 'auto',
                        include_self: false,
                        include_head_gallery: false,
                    },
                    gallery_frame_index: galleryFrameIndex,
                },
            })
            .then(({ data }) => {
                if (!cancelled && data) {
                    setDetail(data);
                    setSelectedJoint((prev) => prev || data.action_keys[0] || '');
                }
            })
            .finally(() => {
                if (!cancelled) setLoadingDetail(false);
            });
        return () => {
            cancelled = true;
        };
    }, [episodeReady, modelId, run.id, activeEpisodeIndex, options, galleryFrameIndex]);

    useEffect(() => {
        setCurrentTime(0);
        setIsPlaying(false);
    }, [activeEpisodeIndex]);

    useEffect(() => {
        if (!isPlaying || duration <= 0) return;
        const startWall = performance.now();
        const startMedia = currentTime;
        const id = window.setInterval(() => {
            const next = startMedia + (performance.now() - startWall) / 1000;
            if (next >= duration) {
                setCurrentTime(duration);
                setIsPlaying(false);
            } else {
                setCurrentTime(next);
            }
        }, 1000 / 30);
        return () => window.clearInterval(id);
    }, [isPlaying, duration, currentTime]);

    const activeSnapshot: SchemaAttentionSnapshot | null = useMemo(() => {
        if (!detail || !nearestFrame) return null;
        return detail.attention?.[String(nearestFrame.frame_index)] ?? null;
    }, [detail, nearestFrame]);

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
                                        {run.dataset_name} • {run.backend.toUpperCase()} ({run.device}) • stride{' '}
                                        {run.frame_stride}
                                    </Text>
                                </Flex>
                            </Flex>
                        </div>
                    </Link>

                    <Flex alignItems='center' gap='size-150'>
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
                                        ? `Evaluating dataset frames (${run.frames_done} / ${run.frames_total})`
                                        : 'Loading model and preparing attention taps…'
                                }
                                value={Math.round(run.progress * 100)}
                                isIndeterminate={run.frames_total === 0}
                                width='100%'
                            />
                        </View>
                    )}

                    {run.status === 'failed' && run.error && (
                        <View padding='size-200' backgroundColor='gray-100' borderRadius='regular'>
                            <Text UNSAFE_style={{ color: 'var(--spectrum-global-color-red-600)' }}>
                                Evaluation failed: {run.error}
                            </Text>
                        </View>
                    )}

                    {!episodeReady ? (
                        <Flex flex alignItems='center' justifyContent='center'>
                            <Loading mode='inline' />
                        </Flex>
                    ) : !episode || !detail ? (
                        <Flex flex alignItems='center' justifyContent='center'>
                            <Loading mode='inline' />
                        </Flex>
                    ) : (
                        <>
                            {episode.tasks.length > 0 && (
                                <Text UNSAFE_style={{ fontSize: 13, opacity: 0.9 }}>
                                    <strong>Task:</strong> {episode.tasks.join(', ')}
                                </Text>
                            )}

                            <div
                                style={{
                                    display: 'grid',
                                    gridTemplateColumns: 'minmax(0, 1fr) 360px',
                                    gap: 16,
                                    minHeight: 360,
                                }}
                            >
                                <div
                                    style={{
                                        display: 'grid',
                                        gridTemplateColumns:
                                            Object.keys(episode.videos).length > 1
                                                ? 'repeat(2, minmax(0, 1fr))'
                                                : 'minmax(0, 1fr)',
                                        gap: 12,
                                    }}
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
                                                isPlaying={isPlaying}
                                                snapshot={activeSnapshot}
                                                overlayPrefs={overlayPrefs}
                                                updateOverlayPrefs={updateOverlayPrefs}
                                            />
                                        );
                                    })}
                                </div>

                                <div
                                    style={{
                                        background: 'var(--spectrum-global-color-gray-100)',
                                        borderRadius: 6,
                                        border: '1px solid var(--spectrum-global-color-gray-300)',
                                        overflow: 'hidden',
                                        opacity: loadingDetail ? 0.75 : 1,
                                    }}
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
                                        waitingText='Scrub to an evaluated frame to inspect attention.'
                                    />
                                </div>
                            </div>

                            <Flex alignItems='center' gap='size-150'>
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
                                    aria-label={isPlaying ? 'Pause' : 'Play'}
                                    isQuiet
                                    onPress={() => setIsPlaying((p) => !p)}
                                >
                                    {isPlaying ? <Pause /> : <Play />}
                                </ActionButton>
                                <input
                                    type='range'
                                    min={0}
                                    max={duration || 1}
                                    step={1 / fps}
                                    value={currentTime}
                                    onChange={(e) => {
                                        setIsPlaying(false);
                                        setCurrentTime(Number(e.target.value));
                                    }}
                                    style={{ flex: 1 }}
                                    aria-label='Episode timeline'
                                />
                                <Text UNSAFE_style={{ fontSize: 12, minWidth: 130, textAlign: 'right' }}>
                                    {toMMSS(currentTime)} / {toMMSS(duration)} (f{currentFrameIndex})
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
                                    setCurrentTime(t);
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

    const { data: run } = $api.useQuery(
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

    if (!run) {
        return <Loading mode='fullscreen' />;
    }

    return <DatasetEvaluationContent projectId={project_id} modelId={model_id} run={run} />;
};
