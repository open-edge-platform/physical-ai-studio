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

/** The session's socket: ``open``, closed and trying again (``reconnecting``), or ``closed`` for good. */
export type SessionConnection = 'connecting' | 'open' | 'reconnecting' | 'closed';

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
    frame: (key: string) => Channel<Blob>;
    send: (command: Command) => Promise<SchemaAckMessage>;
    /** Load what the page asked for again, after it was refused (a device a closing session still held, say). */
    retry: () => void;
    connection: SessionConnection;
    /** True after a session socket dropped, until the user loads an environment again. */
    sessionLost: boolean;
    /** Open a new socket once ``connection`` is ``closed``. */
    reconnect: () => void;
}

const RuntimeSessionContext = createContext<RuntimeSessionContextValue | null>(null);

const SESSION_HZ = 20;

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

const closedAck = (request_id: string): SchemaAckMessage => ({
    type: 'ack',
    request_id,
    ok: false,
    error: { message: 'Connection closed', error_code: 'connection_closed' },
});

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
    const [connection, setConnection] = useState<SessionConnection>('connecting');
    const [connectAttempt, setConnectAttempt] = useState(0);
    const [sessionLost, setSessionLost] = useState(false);
    const environmentKey = JSON.stringify(environment);
    // Auto-load only on the first session; after a drop, skip auto-load until the environment changes or the user acts.
    const hadSession = useRef(false);
    const suppressedEnvironment = useRef<string | null>(null);
    // Tracks the open socket so commands are never queued for a later one; socketEpoch aborts in-flight loads on close.
    const socketOpen = useRef(false);
    const socketEpoch = useRef(0);
    const retry = useCallback(() => {
        setSessionLost(false);
        suppressedEnvironment.current = null;
        setAttempt((previous) => previous + 1);
    }, []);
    const reconnect = useCallback(() => {
        sessionClosed.current = false;
        setError(null);
        setConnection('reconnecting');
        // Another query string opens a fresh socket in react-use-websocket.
        setConnectAttempt((previous) => previous + 1);
    }, []);
    const observations = useRef(new Channel<SchemaObservationMessage>()).current;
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
        queryParams: connectAttempt > 0 ? { hz: SESSION_HZ, connect: connectAttempt } : { hz: SESSION_HZ },
        shouldReconnect: () => !sessionClosed.current,
        reconnectAttempts: 5,
        reconnectInterval: 3000,
        onOpen: () => {
            socketOpen.current = true;
            setConnection('open');
            setError(null);
        },
        onReconnectStop: () => {
            setConnection('closed');
            setError(null);
        },
        onClose: () => {
            socketOpen.current = false;
            socketEpoch.current += 1;
            setConnection(sessionClosed.current ? 'closed' : 'reconnecting');
            if (hadSession.current) {
                setSessionLost(true);
                suppressedEnvironment.current ??= environmentKey;
            }
            latestState.current = null;
            setState(null);
            setLoading(null);
            setEnvironmentLoad(null);
            setStatuses({});
            pending.forEach((resolve, request_id) => resolve(closedAck(request_id)));
            pending.clear();
        },
        onMessage: (event: MessageEvent) => {
            if (event.data instanceof Blob) {
                void parseObservation(event.data).then(({ observation, frames: jpegs }) => {
                    observations.publish(observation);
                    jpegs.forEach((jpeg, key) => frame(key).publish(jpeg));
                });
                return;
            }
            const message = JSON.parse(event.data) as JsonServerMessage;
            switch (message.type) {
                case 'state':
                    hadSession.current = true;
                    latestState.current = message.data;
                    setState(message.data);
                    if (message.data.environment != null) {
                        setSessionLost(false);
                    }
                    break;
                case 'error':
                    sessionClosed.current = !message.session_alive;
                    setError(message);
                    break;
                case 'status':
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
                if (!socketOpen.current) {
                    resolve(closedAck(request_id));
                    return;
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
                    if (command.command === 'load_environment' && latestLoad.current === request_id) {
                        setEnvironmentLoad({ draft: command.environment, error: ack.ok ? null : commandError(ack) });
                    }
                    resolve(ack);
                });
                sendJsonMessage({ ...command, request_id }, false);
            }),
        [pending, sendJsonMessage]
    );

    // Auto-load on the first session and when the page's environment changes; never by itself after a dropped socket.
    const modelKey = JSON.stringify(model ?? null);
    const hasSession = state !== null;
    useEffect(() => {
        if (!hasSession || suppressedEnvironment.current === environmentKey) {
            return;
        }
        suppressedEnvironment.current = null;
        let cancelled = false;
        const epoch = socketEpoch.current;
        const stale = () => cancelled || socketEpoch.current !== epoch;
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
            if (draft !== null && draft.robots.length > 0 && !stale()) {
                const envAck = await send({
                    command: 'load_environment',
                    environment: draft,
                    unload_incompatible: false,
                });
                if (!envAck.ok) {
                    if (!stale()) {
                        setError(commandError(envAck));
                    }
                } else {
                    if (!stale()) {
                        setError(null);
                    }
                    if (loadDataset && dataset_id !== undefined && !stale()) {
                        setLoading('dataset');
                        const datasetAck = await send({ command: 'load_dataset', dataset_id });
                        if (!datasetAck.ok && !stale()) {
                            toast.negative(datasetAck.error?.message ?? 'Could not load the dataset.', ERROR_TOAST);
                        }
                    }
                    if (loadModel && toLoad !== null && !stale()) {
                        setLoading('model');
                        const modelAck = await send({ command: 'load_model', ...toLoad });
                        if (!modelAck.ok && !stale()) {
                            toast.negative(modelAck.error?.message ?? 'Could not load the model.', ERROR_TOAST);
                        }
                    }
                }
            }
            if (!stale()) {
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
            frame,
            send,
            retry,
            connection,
            sessionLost,
            reconnect,
        }),
        [
            draft,
            environmentLoad,
            state,
            error,
            statuses,
            loading,
            observations,
            frame,
            send,
            retry,
            connection,
            sessionLost,
            reconnect,
        ]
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
