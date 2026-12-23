import {
    createContext,
    ReactNode,
    useCallback,
    useContext,
    useEffect,
    useMemo,
    useRef,
    useState,
    useSyncExternalStore,
} from 'react';

import { toast } from '@geti-ui/ui';
import useWebSocket from 'react-use-websocket';
import { v4 as uuidv4 } from 'uuid';

import { fetchClient } from '../../api/client';
import {
    SchemaAckMessage,
    SchemaDiscardEpisodeCommand,
    SchemaEnvironmentDraft,
    SchemaEnvironmentOutput,
    SchemaEnvironmentWithRelations,
    SchemaErrorMessage,
    SchemaLeaderPose,
    SchemaLoadDatasetCommand,
    SchemaLoadEnvironmentCommand,
    SchemaLoadModelCommand,
    SchemaObservationMessage,
    SchemaReloadEnvironmentCommand,
    SchemaSaveEpisodeCommand,
    SchemaSessionState,
    SchemaSetControlCommand,
    SchemaStartAutopilotRecordingCommand,
    SchemaStartEpisodeCommand,
    SchemaStateMessage,
    SchemaStatusMessage,
    SchemaStopAutopilotRecordingCommand,
    SchemaUnloadDatasetCommand,
    SchemaUnloadEnvironmentCommand,
    SchemaUnloadModelCommand,
} from '../../api/openapi-spec';
import { toTeleoperator } from '../robots/environment-form/provider';
import { JointsState } from '../robots/use-robot-observations';

/** Session errors go away by themselves; the parts panel keeps showing what is still failed. */
export const ERROR_TOAST = { timeout: 10_000 };

type JsonServerMessage = SchemaAckMessage | SchemaStateMessage | SchemaErrorMessage | SchemaStatusMessage;
/** The last status of each part and device, by component: ``environment``, ``environment/cam 0``, ``control``. */
export type Statuses = Record<string, SchemaStatusMessage>;
type Command =
    | Omit<SchemaLoadEnvironmentCommand, 'request_id'>
    | Omit<SchemaUnloadEnvironmentCommand, 'request_id'>
    | Omit<SchemaReloadEnvironmentCommand, 'request_id'>
    | Omit<SchemaSetControlCommand, 'request_id'>
    | Omit<SchemaLoadDatasetCommand, 'request_id'>
    | Omit<SchemaUnloadDatasetCommand, 'request_id'>
    | Omit<SchemaLoadModelCommand, 'request_id'>
    | Omit<SchemaUnloadModelCommand, 'request_id'>
    | Omit<SchemaStartEpisodeCommand, 'request_id'>
    | Omit<SchemaSaveEpisodeCommand, 'request_id'>
    | Omit<SchemaDiscardEpisodeCommand, 'request_id'>
    | Omit<SchemaStartAutopilotRecordingCommand, 'request_id'>
    | Omit<SchemaStopAutopilotRecordingCommand, 'request_id'>;

/** A model export to load: which model, and the backend and device it runs on. */
export type SessionModelToLoad = Omit<SchemaLoadModelCommand, 'request_id' | 'command'>;

/** The draft a session loads, from a saved environment; its id lets the session load it again (Reload). */
export const environmentDraft = (environment: SchemaEnvironmentWithRelations): SchemaEnvironmentDraft => ({
    id: environment.id,
    name: environment.name,
    robots: (environment.robots ?? []).map(({ robot, tele_operator }) => ({
        robot_id: robot.id,
        tele_operator: toTeleoperator(tele_operator),
    })),
    cameras: (environment.cameras ?? []).flatMap((camera) => (camera.id ? [{ camera_id: camera.id }] : [])),
});

/**
 * The draft a session loads, from a saved environment as the environments list gives it. With
 * ``autopilot``, the simulation's autopilot leads its follower instead of the saved teleoperator.
 */
export const savedEnvironmentDraft = (saved: SchemaEnvironmentOutput, autopilot = false): SchemaEnvironmentDraft => ({
    id: saved.id,
    name: saved.name,
    robots: (saved.robots ?? []).map((robot) =>
        autopilot ? { ...robot, tele_operator: { type: 'autopilot' } } : robot
    ),
    cameras: saved.cameras ?? [],
});

/** Why ``component`` failed, while it is failed. */
export const failureOf = (statuses: Statuses, component: string): string | null => {
    const status = statuses[component];
    return status?.state === 'failed' ? (status.error ?? 'Failed') : null;
};

/** A part that starts or stops takes its devices with it, so their earlier statuses are dropped. */
const withStatus = (statuses: Statuses, status: SchemaStatusMessage): Statuses => {
    const kept =
        status.state === 'starting' || status.state === 'stopped'
            ? Object.fromEntries(
                  Object.entries(statuses).filter(([component]) => !component.startsWith(`${status.component}/`))
              )
            : statuses;
    return { ...kept, [status.component]: status };
};

type Listener<T> = (value: T) => void;

/** Latest value plus listeners, so 20 Hz data reaches its subscribers without React state. */
class Channel<T> {
    value: T | undefined = undefined;
    private listeners = new Set<Listener<T>>();

    publish(value: T) {
        this.value = value;
        this.listeners.forEach((listener) => listener(value));
    }

    subscribe(listener: Listener<T>) {
        this.listeners.add(listener);
        return () => {
            this.listeners.delete(listener);
        };
    }
}

/** The last environment the session was asked to load, by the page or the workspace, and why it failed if it did. */
export interface EnvironmentLoad {
    draft: SchemaEnvironmentDraft;
    error: SchemaErrorMessage | null;
}

/** The parts a session loads: the environment, and what records from it or runs on it. */
export type SessionPartName = 'environment' | 'dataset' | 'model';

interface RuntimeSessionContextValue {
    /** What the page asked the session to load, which ``retry`` loads again. */
    draft: SchemaEnvironmentDraft | null;
    environmentLoad: EnvironmentLoad | null;
    state: SchemaSessionState | null;
    /** The last command or worker error, until the next successful load. */
    error: SchemaErrorMessage | null;
    statuses: Statuses;
    /** What the provider is loading for the page: the environment, then the dataset and model it was given. */
    loading: SessionPartName | null;
    isLoading: boolean;
    observations: Channel<SchemaObservationMessage>;
    leaderPose: Channel<SchemaLeaderPose | null>;
    frame: (key: string) => Channel<Blob>;
    send: (command: Command) => Promise<SchemaAckMessage>;
    /** Load what the page asked for again, after it was refused (a device a closing session still held, say). */
    retry: () => void;
}

const RuntimeSessionContext = createContext<RuntimeSessionContextValue | null>(null);

const SESSION_HZ = 20;
const LEADER_POSE_TTL_MS = 750;
const POSE_TRANSITIONS = new Set(['load_environment', 'reload_environment', 'unload_environment', 'set_control']);

const poseScope = (state: SchemaSessionState | null) =>
    JSON.stringify([
        state?.session_id,
        state?.environment?.environment_id,
        state?.environment?.robot_id,
        state?.environment?.leader_id,
        state?.control?.type,
    ]);

const sessionSocketUrl = (project_id: string) =>
    fetchClient.PATH('/api/projects/{project_id}/runtime/ws', { params: { path: { project_id } } });

/** ``[u32 big-endian header length][header JSON][jpeg bytes, in the order of header.frames]``.
 *  The storage is all stored in one float array in shared memory in the backend.
 *  This data can then also be used for observation reporting.
 *  The parsing reads the data assuming a format based on _sample_store in api/runtime_ws.py
 *  */
export const parseObservation = async (
    blob: Blob
): Promise<{ observation: SchemaObservationMessage; frames: Map<string, Blob> }> => {
    const length = new DataView(await blob.slice(0, 4).arrayBuffer()).getUint32(0);
    const observation = JSON.parse(await blob.slice(4, 4 + length).text()) as SchemaObservationMessage;
    const frames = new Map<string, Blob>();
    let offset = 4 + length;
    for (const { key, size } of observation.frames) {
        frames.set(key, blob.slice(offset, offset + size, 'image/jpeg'));
        offset += size;
    }
    return { observation, frames };
};

const commandError = (ack: SchemaAckMessage): SchemaErrorMessage => ({
    type: 'error',
    component: 'session',
    message: ack.error?.message ?? 'The command failed.',
    error_code: ack.error?.error_code ?? 'unknown',
    session_alive: true,
});

interface RuntimeSessionProviderProps {
    project_id: string;
    environment: SchemaEnvironmentDraft | null;
    /** Recorded into once the environment is loaded. */
    dataset_id?: string;
    /** Loaded once the environment is, to run. */
    model?: SessionModelToLoad;
    children: ReactNode;
}

/**
 * One runtime session for as long as this provider is mounted, for one project.
 *
 * Loads ``environment`` into the session and reloads it whenever it changes. Pages
 * read joints and frames from here and never open their own device sockets.
 *
 * Another project opened in place gets a session of its own, from scratch: nothing of the last
 * project's session (its model, statuses, pending commands, late messages from its socket) is
 * seen in the new one.
 */
export const RuntimeSessionProvider = (props: RuntimeSessionProviderProps) => (
    <ProjectRuntimeSession key={props.project_id} {...props} />
);

const ProjectRuntimeSession = ({
    project_id,
    environment,
    dataset_id,
    model,
    children,
}: RuntimeSessionProviderProps) => {
    const [state, setState] = useState<SchemaSessionState | null>(null);
    const [error, setError] = useState<SchemaErrorMessage | null>(null);
    const [statuses, setStatuses] = useState<Statuses>({});
    const [loading, setLoading] = useState<SessionPartName | null>(null);
    const [environmentLoad, setEnvironmentLoad] = useState<EnvironmentLoad | null>(null);
    const latestLoad = useRef<string | null>(null);
    const [attempt, setAttempt] = useState(0);
    const retry = useCallback(() => setAttempt((previous) => previous + 1), []);
    const observations = useRef(new Channel<SchemaObservationMessage>()).current;
    const leaderPose = useRef(new Channel<SchemaLeaderPose | null>()).current;
    const poseUpdates = useRef({
        received: 0,
        applied: 0,
        pending: 0,
        expiry: undefined as ReturnType<typeof setTimeout> | undefined,
    });
    const clearLeaderPose = useCallback(() => {
        const updates = poseUpdates.current;
        // An older binary frame can finish decoding after a lifecycle message.
        updates.applied = ++updates.received;
        clearTimeout(updates.expiry);
        leaderPose.publish(null);
    }, [leaderPose]);
    useEffect(() => clearLeaderPose, [clearLeaderPose]);
    const frames = useRef(new Map<string, Channel<Blob>>()).current;
    const pending = useRef(new Map<string, (ack: SchemaAckMessage) => void>()).current;
    const sessionClosed = useRef(false);
    // The latest state, for the load effect to read without rerunning on every state.
    const latestState = useRef<SchemaSessionState | null>(null);
    const frame = useCallback(
        (key: string) => {
            let channel = frames.get(key);
            if (channel === undefined) {
                channel = new Channel<Blob>();
                frames.set(key, channel);
            }
            return channel;
        },
        [frames]
    );

    const { sendJsonMessage } = useWebSocket(sessionSocketUrl(project_id), {
        queryParams: { hz: SESSION_HZ },
        // A new socket is a new session; the load effect below loads it again.
        shouldReconnect: () => !sessionClosed.current,
        reconnectAttempts: 5,
        reconnectInterval: 3000,
        onClose: () => {
            clearLeaderPose();
            latestState.current = null;
            setState(null);
            setEnvironmentLoad(null);
            setStatuses({});
            pending.forEach((resolve, request_id) =>
                resolve({
                    type: 'ack',
                    request_id,
                    ok: false,
                    error: { message: 'Connection closed', error_code: 'connection_closed' },
                })
            );
            pending.clear();
        },
        onMessage: (event: MessageEvent) => {
            if (event.data instanceof Blob) {
                const updates = poseUpdates.current;
                const order = ++updates.received;
                const expiresAt = performance.now() + LEADER_POSE_TTL_MS;
                void parseObservation(event.data).then(({ observation, frames: jpegs }) => {
                    const pose = observation.leader_pose;
                    if (pose !== undefined && order > updates.applied) {
                        updates.applied = order;
                        clearTimeout(updates.expiry);
                        const current = latestState.current;
                        const remaining = expiresAt - performance.now();
                        if (
                            pose &&
                            remaining > 0 &&
                            !updates.pending &&
                            !current?.control &&
                            current?.session_id === pose.session_id &&
                            current.environment?.robot_id === pose.robot_id &&
                            current.environment?.leader_id === pose.leader_id
                        ) {
                            leaderPose.publish(pose);
                            updates.expiry = setTimeout(() => leaderPose.publish(null), remaining);
                        } else {
                            leaderPose.publish(null);
                        }
                    }
                    observations.publish(observation);
                    jpegs.forEach((jpeg, key) => frame(key).publish(jpeg));
                });
                return;
            }
            const message = JSON.parse(event.data) as JsonServerMessage;
            switch (message.type) {
                case 'state':
                    if (poseScope(latestState.current) !== poseScope(message.data)) clearLeaderPose();
                    latestState.current = message.data;
                    setState(message.data);
                    break;
                case 'error':
                    sessionClosed.current = !message.session_alive;
                    if (!message.session_alive) clearLeaderPose();
                    setError(message);
                    break;
                case 'status':
                    if (['environment', 'environment/leader', 'control'].includes(message.component)) clearLeaderPose();
                    setStatuses((previous) => withStatus(previous, message));
                    if (message.component === 'control' && message.state === 'failed') {
                        // The follower holds; nothing else shows a control.
                        toast.negative(`Control stopped: ${message.error ?? 'it failed'}`, ERROR_TOAST);
                    }
                    if (message.component === 'dataset' && message.error) {
                        toast.negative(message.error, ERROR_TOAST);
                    }
                    break;
                case 'ack':
                    pending.get(message.request_id)?.(message);
                    pending.delete(message.request_id);
                    break;
            }
        },
    });

    const send = useCallback(
        (command: Command) =>
            new Promise<SchemaAckMessage>((resolve) => {
                const request_id = uuidv4();
                const changesPose = POSE_TRANSITIONS.has(command.command);
                if (changesPose) {
                    poseUpdates.current.pending++;
                    clearLeaderPose();
                }
                if (command.command === 'load_environment') {
                    // A newer load replaces what an older one asked for, even before either answers. Loading the
                    // same environment again keeps why it failed until it answers, so what recovers it stays shown.
                    latestLoad.current = request_id;
                    const requested = command.environment;
                    setEnvironmentLoad((previous) => ({
                        draft: requested,
                        error:
                            previous !== null && JSON.stringify(previous.draft) === JSON.stringify(requested)
                                ? previous.error
                                : null,
                    }));
                }
                pending.set(request_id, (ack) => {
                    if (changesPose) {
                        poseUpdates.current.pending--;
                        clearLeaderPose();
                    }
                    if (command.command === 'load_environment' && latestLoad.current === request_id) {
                        setEnvironmentLoad({ draft: command.environment, error: ack.ok ? null : commandError(ack) });
                    }
                    resolve(ack);
                });
                sendJsonMessage({ ...command, request_id });
            }),
        [clearLeaderPose, pending, sendJsonMessage]
    );

    // Reload whenever the environment changes, and on every new socket (a new session).
    const environmentKey = JSON.stringify(environment);
    const modelKey = JSON.stringify(model ?? null);
    const hasSession = state !== null;
    useEffect(() => {
        if (!hasSession) {
            return;
        }
        let cancelled = false;
        const draft = JSON.parse(environmentKey) as SchemaEnvironmentDraft | null;
        // A load that replaces the environment keeps a dataset that still fits, and refuses
        // otherwise; loading it again would finish and reopen it.
        const loadDataset = dataset_id !== undefined && latestState.current?.dataset?.dataset_id !== dataset_id;
        // The same goes for a model: loading it again would restart its process.
        const toLoad = JSON.parse(modelKey) as SessionModelToLoad | null;
        const loaded = latestState.current?.model;
        const loadModel =
            toLoad !== null &&
            (loaded?.model_id !== toLoad.model_id ||
                loaded.backend !== toLoad.backend ||
                (loaded.variant ?? 'original') !== (toLoad.variant ?? 'original') ||
                loaded.device !== toLoad.device);
        const reload = async () => {
            setLoading('environment');
            await send({ command: 'unload_environment' });
            if (draft !== null && draft.robots.length > 0 && !cancelled) {
                const envAck = await send({
                    command: 'load_environment',
                    environment: draft,
                    unload_incompatible: false,
                });
                if (!envAck.ok) {
                    if (!cancelled) {
                        setError(commandError(envAck));
                    }
                } else {
                    if (!cancelled) {
                        setError(null);
                    }
                    if (loadDataset && dataset_id !== undefined && !cancelled) {
                        setLoading('dataset');
                        const datasetAck = await send({ command: 'load_dataset', dataset_id });
                        if (!datasetAck.ok && !cancelled) {
                            toast.negative(datasetAck.error?.message ?? 'Could not load the dataset.', ERROR_TOAST);
                        }
                    }
                    if (loadModel && toLoad !== null && !cancelled) {
                        setLoading('model');
                        const modelAck = await send({ command: 'load_model', ...toLoad });
                        if (!modelAck.ok && !cancelled) {
                            toast.negative(modelAck.error?.message ?? 'Could not load the model.', ERROR_TOAST);
                        }
                    }
                }
            }
            if (!cancelled) {
                setLoading(null);
            }
        };
        void reload();
        return () => {
            cancelled = true;
        };
    }, [environmentKey, dataset_id, modelKey, hasSession, send, attempt]);

    const draft = useMemo(() => JSON.parse(environmentKey) as SchemaEnvironmentDraft | null, [environmentKey]);
    const value = useMemo(
        () => ({
            draft,
            environmentLoad,
            state,
            error,
            statuses,
            loading,
            isLoading: loading !== null,
            observations,
            leaderPose,
            frame,
            send,
            retry,
        }),
        [draft, environmentLoad, state, error, statuses, loading, observations, leaderPose, frame, send, retry]
    );

    return <RuntimeSessionContext.Provider value={value}>{children}</RuntimeSessionContext.Provider>;
};

export const useRuntimeSession = () => {
    const context = useContext(RuntimeSessionContext);
    if (context === null) {
        throw new Error('useRuntimeSession must be used within a RuntimeSessionProvider');
    }
    return context;
};

export const useOptionalRuntimeSession = () => useContext(RuntimeSessionContext);

/** The session robot's measured joints, re-rendering the caller at the session rate. */
export const useSessionJoints = (): JointsState => {
    const { observations } = useRuntimeSession();
    const observation = useSyncExternalStore(
        (onChange) => observations.subscribe(onChange),
        () => observations.value
    );
    return useMemo(
        () => Object.entries(observation?.state ?? {}).map(([name, value]) => ({ name, value })),
        [observation]
    );
};
