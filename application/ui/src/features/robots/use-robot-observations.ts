import { useCallback, useRef, useState } from 'react';

import useWebSocket, { ReadyState } from 'react-use-websocket';

import { fetchClient } from '../../api/client';

interface JointState {
    name: string;
    value: number;
}

export type JointsState = Array<JointState>;

const getNewJointState = (newJoints: Record<string, number>): JointsState => {
    return Object.keys(newJoints).map((joint_name) => {
        return {
            name: joint_name,
            value: Number(newJoints[joint_name]),
        };
    });
};

export type ParsedRobotObservationMessage =
    | { type: 'observation'; joints: JointsState }
    | { type: 'state'; control: boolean }
    | { type: 'error'; message: string; errorCode: string }
    | { type: 'ignored' };

export const parseRobotObservationMessage = (payload: unknown): ParsedRobotObservationMessage => {
    if (typeof payload !== 'object' || payload === null || !('event' in payload)) {
        return { type: 'ignored' };
    }

    const message = payload as { event?: unknown; data?: unknown; message?: unknown; error_code?: unknown };

    if (message.event === 'observation') {
        if (typeof message.data !== 'object' || message.data === null) {
            return { type: 'ignored' };
        }
        return { type: 'observation', joints: getNewJointState(message.data as Record<string, number>) };
    }

    if (message.event === 'state') {
        const data = message.data;
        return {
            type: 'state',
            control:
                typeof data === 'object' &&
                data !== null &&
                'connected' in data &&
                data.connected === true &&
                'control' in data &&
                data.control === true,
        };
    }

    if (message.event === 'error') {
        return {
            type: 'error',
            message: typeof message.message === 'string' ? message.message : 'Failed to connect to the robot.',
            errorCode: typeof message.error_code === 'string' ? message.error_code : 'robot_connection_failed',
        };
    }

    return { type: 'ignored' };
};

// Compose from the typed robot path; the observations socket is not in OpenAPI yet.
const observationSocketUrl = (project_id: string, robot_id: string): string =>
    `${fetchClient.PATH('/api/projects/{project_id}/robots/{robot_id}', {
        params: { path: { project_id, robot_id } },
    })}/observations/ws`;

/** Request `control`; `sendAction` is available only when the server grants it. */
export const useRobotObservations = (project_id: string, robot_id: string, { control = false } = {}) => {
    const [joints, setJoints] = useState<JointsState>([]);
    const [error, setError] = useState<string | null>(null);
    const [errorCode, setErrorCode] = useState<string | null>(null);
    const [controlGranted, setControlGranted] = useState(false);
    const hasErrorFrame = useRef(false);

    const handleMessage = useCallback((event: WebSocketEventMap['message']) => {
        try {
            const parsed = parseRobotObservationMessage(JSON.parse(event.data));
            if (parsed.type === 'observation') {
                setJoints(parsed.joints);
            } else if (parsed.type === 'state') {
                setControlGranted(parsed.control);
                hasErrorFrame.current = false;
                setError(null);
                setErrorCode(null);
            } else if (parsed.type === 'error') {
                setControlGranted(false);
                hasErrorFrame.current = true;
                setError(parsed.message);
                setErrorCode(parsed.errorCode);
            }
        } catch (parseError) {
            console.error('Failed to parse WebSocket message:', parseError);
        }
    }, []);

    const { sendJsonMessage, readyState } = useWebSocket(observationSocketUrl(project_id, robot_id), {
        queryParams: {
            fps: 30,
            control: String(control),
        },
        share: true,
        shouldReconnect: () => true,
        reconnectAttempts: 5,
        reconnectInterval: 3000,
        onMessage: handleMessage,
        onError: (wsError) => console.error('WebSocket error:', wsError),
        onClose: (event) => {
            setControlGranted(false);
            if (event.code !== 1000 && !hasErrorFrame.current) {
                setError(`Connection closed unexpectedly (code ${event.code})`);
                setErrorCode('connection_closed');
            }
        },
    });

    const sendAction = useCallback(
        (name: string, value: number) => sendJsonMessage({ event: 'action', data: { [name]: value } }, false),
        [sendJsonMessage]
    );

    return {
        joints,
        error,
        errorCode,
        sendAction: control && controlGranted && readyState === ReadyState.OPEN ? sendAction : undefined,
    };
};
