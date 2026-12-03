import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';

import {
    ActionButton,
    Checkbox,
    Content,
    ContextualHelp,
    Divider,
    Flex,
    Heading,
    Item,
    NumberField,
    Picker,
    RangeSlider,
    Slider,
    Text,
    toast,
} from '@geti-ui/ui';
import { GridSmall, Pin } from '@geti-ui/ui/icons';

import {
    SchemaAttentionSnapshot,
    SchemaHeadThumbnail,
    SchemaIntrospectionCapabilities,
    SchemaVisionMapOptions,
} from '../../../api/openapi-spec';
import { ColormapName, OverlayPrefs, paintHeatmap } from '../attention-colormap';
import { ERROR_TOAST, useRuntimeSession } from '../runtime-session-provider';

import classes from './attention-inspector-cell.module.css';

const SOURCE_LABELS: Record<SchemaVisionMapOptions['source'], string> = {
    attention: 'Action expert attention',
    activation: 'Vision encoder activation',
};

const CAMERA_COLORS = ['#5b9cf6', '#38bdf8', '#2dd4bf', '#60a5fa'];
const MODALITY_COLORS: Record<string, string> = {
    state: '#f59e0b',
    prompt: '#a78bfa',
    task: '#a78bfa',
    actions: '#94a3b8',
    latent: '#64748b',
};

const MAX_HISTORY = 40;

interface HistoryPoint {
    vision: number;
    state: number;
    prompt: number;
}

function modalityLabel(key: string): string {
    if (key.startsWith('camera:')) return key.slice('camera:'.length);
    if (key === 'state') return 'State';
    if (key === 'prompt' || key === 'task') return 'Prompt';
    if (key === 'actions') return 'Self';
    return key;
}

function modalityColor(key: string, cameraIndex: number): string {
    if (key.startsWith('camera:')) return CAMERA_COLORS[cameraIndex % CAMERA_COLORS.length];
    return MODALITY_COLORS[key] ?? '#94a3b8';
}

const MiniTimeline = ({ history }: { history: HistoryPoint[] }) => {
    if (history.length < 2) return null;
    const width = 280;
    const height = 44;
    // Scale across the full width once history exceeds MAX_HISTORY, otherwise right-align a rolling window.
    const slots = Math.max(MAX_HISTORY, history.length);
    const step = width / (slots - 1);
    const offset = (slots - history.length) * step;

    const line = (pick: (p: HistoryPoint) => number) =>
        history
            .map((p, i) => `${(offset + i * step).toFixed(1)},${(height - 3 - pick(p) * (height - 6)).toFixed(1)}`)
            .join(' ');

    return (
        <svg
            className={classes.timeline}
            viewBox={`0 0 ${width} ${height}`}
            preserveAspectRatio='none'
            aria-label='Attention modality timeline'
        >
            <polyline fill='none' stroke='#5b9cf6' strokeWidth='1.75' points={line((p) => p.vision)} />
            <polyline fill='none' stroke='#f59e0b' strokeWidth='1.75' points={line((p) => p.state)} />
            <polyline fill='none' stroke='#a78bfa' strokeWidth='1.75' points={line((p) => p.prompt)} />
        </svg>
    );
};

const ThumbnailCanvas = ({
    thumb,
    colormap,
    isActive,
    onSelect,
}: {
    thumb: SchemaHeadThumbnail;
    colormap: ColormapName;
    isActive: boolean;
    onSelect: () => void;
}) => {
    const ref = useRef<HTMLCanvasElement>(null);

    useEffect(() => {
        if (ref.current && thumb.grid[0]?.length) {
            paintHeatmap(ref.current, thumb.grid, colormap, 0.95);
        }
    }, [thumb.grid, colormap]);

    return (
        <button
            type='button'
            className={`${classes.galleryCard} ${isActive ? classes.galleryCardActive : ''}`}
            onClick={onSelect}
            aria-pressed={isActive}
            aria-label={`Select layer ${thumb.layer} head ${thumb.head}`}
        >
            <canvas
                ref={ref}
                width={thumb.grid[0]?.length ?? 1}
                height={thumb.grid.length || 1}
                style={{ width: '100%', height: 48, borderRadius: 4, background: '#11141c', display: 'block' }}
            />
            <span className={classes.galleryLabel}>
                <span>
                    L{thumb.layer}·H{thumb.head}
                </span>
                <span>{thumb.score.toFixed(2)}</span>
            </span>
        </button>
    );
};

export interface AttentionInspectorPanelProps {
    caps: SchemaIntrospectionCapabilities | undefined;
    options: SchemaVisionMapOptions | null;
    snapshot: SchemaAttentionSnapshot | null;
    overlayPrefs: OverlayPrefs;
    updateOverlayPrefs: (patch: Partial<OverlayPrefs>) => void;
    onChangeOptions: (next: SchemaVisionMapOptions) => void;
    liveEditBlocked?: boolean;
    history?: HistoryPoint[];
    emptyText?: string;
    waitingText?: string;
}

export const AttentionInspectorPanel = ({
    caps,
    options,
    snapshot,
    overlayPrefs,
    updateOverlayPrefs,
    onChangeOptions,
    liveEditBlocked = false,
    history = [],
    emptyText = 'Enable Inspect attention in the Inference sidebar to stream live maps.',
    waitingText = 'Waiting for next predicted chunk…',
}: AttentionInspectorPanelProps) => {
    const [galleryCamera, setGalleryCamera] = useState<string | null>(null);
    const [draftLayers, setDraftLayers] = useState<{ start: number; end: number } | null>(null);
    const optLayerStart = options?.layers?.[0];
    const optLayerEnd = options?.layers?.[1];

    useEffect(() => {
        setDraftLayers(null);
    }, [optLayerStart, optLayerEnd]);

    const entries = useMemo(() => {
        const shares = snapshot?.modality_shares ?? {};
        let camIdx = 0;
        return Object.entries(shares)
            .filter(([, value]) => value > 0.001)
            .map(([key, value]) => ({
                key,
                label: modalityLabel(key),
                value,
                color: modalityColor(key, key.startsWith('camera:') ? camIdx++ : 0),
            }));
    }, [snapshot?.modality_shares]);

    const sources = caps?.sources ?? [];
    if (!caps || sources.length === 0) {
        return (
            <Flex alignItems='center' justifyContent='center' height='100%'>
                <Text>Load a supported model to inspect attention.</Text>
            </Flex>
        );
    }

    if (options === null) {
        return (
            <Flex alignItems='center' justifyContent='center' height='100%'>
                <Text>{emptyText}</Text>
            </Flex>
        );
    }

    const maxLayer = Math.max(0, caps.num_layers - 1);
    const maxHead = Math.max(0, caps.num_heads - 1);
    const [firstLayer, lastLayer] = options.layers ?? caps.default_layers ?? [0, maxLayer];
    const headMode = typeof options.head === 'number' ? 'one' : options.head;
    const selectedHeads = snapshot?.selected_heads ?? {};
    const firstSelected = Object.entries(selectedHeads)[0];
    const galleryCameras = Object.keys(snapshot?.head_gallery ?? {});
    const activeGalleryCamera =
        galleryCamera && galleryCameras.includes(galleryCamera) ? galleryCamera : (galleryCameras[0] ?? null);
    const galleryThumbs = activeGalleryCamera ? (snapshot?.head_gallery?.[activeGalleryCamera] ?? []) : [];

    return (
        <div className={classes.root}>
            {caps.supports_modality && (
                <div className={classes.section}>
                    <div className={classes.sectionHeader}>
                        <Heading level={5} margin={0}>
                            Attention focus
                        </Heading>
                        <Flex alignItems='center' gap='size-50'>
                            <Checkbox
                                isSelected={Boolean(options.include_self)}
                                onChange={(include_self) => onChangeOptions({ ...options, include_self })}
                            >
                                Include self
                            </Checkbox>
                            <ContextualHelp variant='info' aria-label='Include self information'>
                                <Heading>Include self</Heading>
                                <Content>
                                    <Text>
                                        Include attention the model pays to its own action tokens in the breakdown. When
                                        off, percentages are normalized across inputs (cameras, state, prompt) only.
                                        Does not affect the camera heatmap or robot actions.
                                    </Text>
                                </Content>
                            </ContextualHelp>
                        </Flex>
                    </div>
                    {entries.length > 0 ? (
                        <>
                            <div className={classes.stackedBar} role='img' aria-label='Attention modality breakdown'>
                                {entries.map((entry) => (
                                    <div
                                        key={entry.key}
                                        className={classes.segment}
                                        style={{ width: `${(entry.value * 100).toFixed(1)}%`, background: entry.color }}
                                        title={`${entry.label}: ${Math.round(entry.value * 100)}%`}
                                    >
                                        {entry.value >= 0.12 ? `${entry.label} ${Math.round(entry.value * 100)}%` : ''}
                                    </div>
                                ))}
                            </div>
                            <div className={classes.legend}>
                                {entries.map((entry) => (
                                    <span key={entry.key} className={classes.legendItem}>
                                        <span className={classes.swatch} style={{ background: entry.color }} />
                                        {entry.label} {Math.round(entry.value * 100)}%
                                    </span>
                                ))}
                            </div>
                            <MiniTimeline history={history} />
                        </>
                    ) : (
                        <Text>{waitingText}</Text>
                    )}
                </div>
            )}

            {caps.supports_tokens && (snapshot?.token_attention?.length ?? 0) > 0 && (
                <>
                    <Divider size='S' />
                    <div className={classes.section}>
                        <Heading level={5} margin={0}>
                            Prompt focus
                        </Heading>
                        <div className={classes.words} aria-label='Prompt word attention'>
                            {snapshot?.token_attention?.map((token, idx) => (
                                <span
                                    key={`${token.text}-${idx}`}
                                    className={classes.word}
                                    title={`${token.text}: ${Math.round(token.share * 100)}% of prompt attention`}
                                    style={{
                                        backgroundColor: `rgba(167, 139, 250, ${(0.06 + token.weight * 0.62).toFixed(
                                            2
                                        )})`,
                                        fontWeight: token.weight >= 0.65 ? 700 : 400,
                                    }}
                                >
                                    {token.text}
                                </span>
                            ))}
                        </div>
                    </div>
                </>
            )}

            <Divider size='S' />

            <div className={classes.section}>
                <div className={classes.sectionHeader}>
                    <Heading level={5} margin={0}>
                        Controls
                    </Heading>
                    {options.source === 'attention' && firstSelected && options.head === 'auto' && (
                        <Flex alignItems='center' gap='size-75'>
                            <Text>
                                Auto:{' '}
                                {Object.entries(selectedHeads)
                                    .map(([cam, head]) =>
                                        Object.keys(selectedHeads).length > 1
                                            ? `${cam} L${head.layer}·H${head.head}`
                                            : `L${head.layer}·H${head.head}`
                                    )
                                    .join(', ')}
                            </Text>
                            <ActionButton
                                isQuiet
                                aria-label='Pin auto-selected head'
                                onPress={() =>
                                    onChangeOptions({
                                        ...options,
                                        layers: [firstSelected[1].layer, firstSelected[1].layer],
                                        head: firstSelected[1].head,
                                    })
                                }
                            >
                                <Pin />
                            </ActionButton>
                        </Flex>
                    )}
                    {options.source === 'attention' &&
                        (options.head !== 'auto' ||
                            (caps.default_layers != null &&
                                (firstLayer !== caps.default_layers[0] || lastLayer !== caps.default_layers[1]))) && (
                            <ActionButton
                                isQuiet
                                onPress={() =>
                                    onChangeOptions({
                                        ...options,
                                        head: 'auto',
                                        layers: caps.default_layers ?? null,
                                    })
                                }
                            >
                                Reset
                            </ActionButton>
                        )}
                </div>

                <div className={classes.controlsGrid}>
                    {sources.length > 1 && (
                        <Picker
                            label='Map source'
                            selectedKey={options.source}
                            isDisabled={liveEditBlocked}
                            onSelectionChange={(key) => {
                                if (key === 'attention' || key === 'activation') {
                                    onChangeOptions({ ...options, source: key });
                                }
                            }}
                            contextualHelp={
                                <ContextualHelp variant='info'>
                                    <Heading>Map source</Heading>
                                    <Content>
                                        <Text>
                                            Action expert attention shows which image patches the action-prediction
                                            layers attend to. Vision encoder activation shows where the vision encoder
                                            produces strong visual features.
                                        </Text>
                                    </Content>
                                </ContextualHelp>
                            }
                        >
                            {sources.map((source) => (
                                <Item key={source}>{SOURCE_LABELS[source]}</Item>
                            ))}
                        </Picker>
                    )}

                    {options.source === 'attention' && caps.num_heads > 0 && (
                        <Picker
                            label='Head mode'
                            selectedKey={headMode}
                            onSelectionChange={(key) => {
                                if (key === 'auto' || key === 'mean') onChangeOptions({ ...options, head: key });
                                else if (key === 'one') onChangeOptions({ ...options, head: 0 });
                            }}
                            contextualHelp={
                                <ContextualHelp variant='info'>
                                    <Heading>Head mode</Heading>
                                    <Content>
                                        <Text>
                                            Auto selects and blends the most spatially focused heads while filtering out
                                            single-patch attention sinks. Average of all heads averages across every
                                            head in the selected layers. Single head inspects one head index.
                                        </Text>
                                    </Content>
                                </ContextualHelp>
                            }
                        >
                            <Item key='auto'>Auto (sink-safe focus)</Item>
                            <Item key='mean'>Average of all heads</Item>
                            <Item key='one'>Single head</Item>
                        </Picker>
                    )}

                    {options.source === 'attention' && typeof options.head === 'number' && caps.num_heads > 0 && (
                        <NumberField
                            label='Head'
                            value={options.head}
                            minValue={0}
                            maxValue={maxHead}
                            step={1}
                            width='size-1200'
                            onChange={(head) => {
                                if (Number.isInteger(head)) onChangeOptions({ ...options, head });
                            }}
                        />
                    )}

                    <Picker
                        label='Colormap'
                        selectedKey={overlayPrefs.colormap}
                        onSelectionChange={(key) => {
                            if (key === 'turbo' || key === 'inferno') {
                                updateOverlayPrefs({ colormap: key });
                            }
                        }}
                    >
                        <Item key='turbo'>Turbo</Item>
                        <Item key='inferno'>Inferno</Item>
                    </Picker>
                </div>

                {options.source === 'attention' && caps.num_layers > 1 && (
                    <RangeSlider
                        label='Attention layers'
                        minValue={0}
                        maxValue={maxLayer}
                        step={1}
                        value={
                            draftLayers ?? {
                                start: Math.min(firstLayer, maxLayer),
                                end: Math.min(lastLayer, maxLayer),
                            }
                        }
                        onChange={setDraftLayers}
                        onChangeEnd={({ start, end }) => {
                            setDraftLayers(null);
                            if (start !== firstLayer || end !== lastLayer) {
                                onChangeOptions({ ...options, layers: [start, end] });
                            }
                        }}
                        width='100%'
                    />
                )}

                <Slider
                    label='Overlay opacity'
                    minValue={0.1}
                    maxValue={1}
                    step={0.05}
                    value={overlayPrefs.opacity}
                    onChange={(opacity) => updateOverlayPrefs({ opacity })}
                    formatOptions={{ style: 'percent' }}
                    width='100%'
                />

                {options.source === 'attention' && caps.num_heads > 0 && (
                    <Flex alignItems='center' justifyContent='space-between' gap='size-100'>
                        <ActionButton
                            onPress={() =>
                                onChangeOptions({ ...options, include_head_gallery: !options.include_head_gallery })
                            }
                        >
                            <GridSmall />
                            <Text>{options.include_head_gallery ? 'Hide head explorer' : 'Explore heads'}</Text>
                        </ActionButton>
                        {options.include_head_gallery && galleryCameras.length > 1 && (
                            <Picker
                                aria-label='Gallery camera'
                                selectedKey={activeGalleryCamera ?? undefined}
                                onSelectionChange={(key) => key !== null && setGalleryCamera(String(key))}
                            >
                                {galleryCameras.map((cam) => (
                                    <Item key={cam}>{cam}</Item>
                                ))}
                            </Picker>
                        )}
                    </Flex>
                )}

                {options.include_head_gallery && galleryThumbs.length > 0 && (
                    <div className={classes.galleryGrid} aria-label='Attention head explorer'>
                        {galleryThumbs.map((thumb) => (
                            <ThumbnailCanvas
                                key={`${thumb.layer}-${thumb.head}`}
                                thumb={thumb}
                                colormap={overlayPrefs.colormap}
                                isActive={
                                    typeof options.head === 'number' &&
                                    options.head === thumb.head &&
                                    firstLayer === thumb.layer &&
                                    lastLayer === thumb.layer
                                }
                                onSelect={() =>
                                    onChangeOptions({
                                        ...options,
                                        layers: [thumb.layer, thumb.layer],
                                        head: thumb.head,
                                    })
                                }
                            />
                        ))}
                    </div>
                )}
            </div>
        </div>
    );
};

export const AttentionInspectorCell = () => {
    const { state, attention, overlayPrefs, updateOverlayPrefs, send } = useRuntimeSession();
    const model = state?.model;
    const caps = model?.introspection;
    const options = model?.vision_maps ?? null;

    const snapshot = useSyncExternalStore(
        (onChange) => attention.subscribe(onChange),
        () => attention.value
    );

    const [history, setHistory] = useState<HistoryPoint[]>([]);
    const [optimisticOptions, setOptimisticOptions] = useState<SchemaVisionMapOptions | null>(null);
    const pendingCountRef = useRef(0);

    useEffect(() => {
        if (pendingCountRef.current === 0) {
            setOptimisticOptions(null);
        }
    }, [options]);

    useEffect(() => {
        const shares = snapshot?.modality_shares;
        if (!shares || Object.keys(shares).length === 0) return;
        const vision = Object.entries(shares)
            .filter(([k]) => k.startsWith('camera:'))
            .reduce((acc, [, v]) => acc + v, 0);
        const stateShare = shares.state ?? 0;
        const promptShare = (shares.prompt ?? 0) + (shares.task ?? 0);
        setHistory((prev) => [...prev.slice(-(MAX_HISTORY - 1)), { vision, state: stateShare, prompt: promptShare }]);
    }, [snapshot]);

    const hasOptions = options !== null;
    useEffect(() => {
        // Clear timeline when model changes or overlays turn off.
        setHistory([]);
    }, [model?.model_id, hasOptions]);

    const applyOptions = (next: SchemaVisionMapOptions) => {
        pendingCountRef.current += 1;
        setOptimisticOptions(next);
        void send({ command: 'set_vision_maps', vision_maps: next }).then((ack) => {
            pendingCountRef.current = Math.max(0, pendingCountRef.current - 1);
            if (!ack.ok) {
                toast.negative(ack.error?.message ?? 'Could not update attention inspector.', ERROR_TOAST);
                if (pendingCountRef.current === 0) {
                    setOptimisticOptions(null);
                }
            }
        });
    };

    const isRunning = state?.control?.type === 'model';
    const liveEditBlocked = isRunning && !caps?.supports_live_toggle;

    return (
        <AttentionInspectorPanel
            caps={model ? caps : undefined}
            options={optimisticOptions ?? options}
            snapshot={snapshot ?? null}
            overlayPrefs={overlayPrefs}
            updateOverlayPrefs={updateOverlayPrefs}
            onChangeOptions={applyOptions}
            liveEditBlocked={liveEditBlocked}
            history={history}
        />
    );
};
