import { useCallback, useEffect, useRef } from 'react';

import { Button, Flex, Keyboard, ProgressCircle, Switch, toast, View } from '@geti-ui/ui';
import { useMutation, useQueryClient } from '@tanstack/react-query';

import { $api } from '../../../api/client';
import { getRobotConnectionErrorTitle } from '../../../api/errors';
import { SchemaErrorMessage, SchemaTeleopControlConfig } from '../../../api/openapi-spec';
import { formatKeyCombo } from '../../hotkeys/key-combo';
import { useHotkey } from '../../hotkeys/use-hotkey';
import { useProjectId } from '../../projects/use-project';
import { RobotViewer, UnavailableRobotViewer } from '../../robots/controller/robot-viewer';
import { RobotModelsProvider } from '../../robots/robot-models-context';
import { AvailableSchemaRobot, isUnavailableRobot } from '../../robots/robot-types';
import { InlineAlert } from '../../robots/setup-wizard/shared/inline-alert';
import { useSynchronizeModelJoints } from '../../robots/use-synchronize-model-joints';
import { useRobotSimulationLaunch } from '../../simulation/robot-simulation';
import { SimulationViewer } from '../../simulation/simulation-viewer';
import { useRobotSimulation } from '../../simulation/use-robot-simulation';
import {
    ERROR_TOAST,
    failureOf,
    savedEnvironmentDraft,
    useRuntimeSession,
    useSessionJoints,
} from '../runtime-session-provider';

import classes from '../workspace/record-mode.module.css';

/**
 * Teleoperation as the UI starts it. The leader is read at 100 Hz, each reading one command, and on every
 * start the follower takes 3 s to reach the leader instead of jumping to it.
 */
export const TELEOP_CONTROL = { type: 'teleop', hz: 100, grace_s: 2 } as const satisfies SchemaTeleopControlConfig;

const teleopKey = (robotId?: string) => ['teleop', robotId];

/** Drive the follower from the leader, or hold it where it is; with Auto-home on, switching off sends it home. */
export const TeleopSwitch = ({ hotkey }: { hotkey?: string }) => {
    const { state, statuses, send, autoHome } = useRuntimeSession();
    const { mutate: setTeleop, isPending } = useMutation({
        mutationKey: teleopKey(state?.environment?.robot_id),
        mutationFn: async (teleoperate: boolean) => {
            const ack = await send({
                command: 'set_control',
                control: teleoperate ? TELEOP_CONTROL : null,
                home: !teleoperate && autoHome && state?.environment?.can_home === true,
            });
            if (!ack.ok) {
                toast.negative(ack.error?.message ?? 'Could not switch teleoperation.', ERROR_TOAST);
            }
        },
    });

    const active = state?.control?.type === 'teleop';
    // Switching control mid-episode discards the episode.
    const disabled = isPending || failureOf(statuses, 'environment') !== null || !!state?.dataset?.is_recording;
    useHotkey(hotkey, () => setTeleop(!active), !disabled && (active || state?.control === null));

    return (
        <Switch isEmphasized isSelected={active} isDisabled={disabled} onChange={setTeleop}>
            Teleoperate
        </Switch>
    );
};

/** Whether switching teleoperation off sends the follower to its home pose. Only for a follower that has one. */
export const AutoHomeSwitch = () => {
    const { state, statuses, send, autoHome, setAutoHome } = useRuntimeSession();
    const queryClient = useQueryClient();

    if (state?.environment?.can_home !== true) {
        return null;
    }

    const onChange = (enabled: boolean) => {
        setAutoHome(enabled);
        // With nothing driving the follower, a hold also stops a move home that is under way.
        if (enabled) return;
        const stopping = queryClient.isMutating({
            mutationKey: teleopKey(state.environment?.robot_id),
            predicate: (mutation) => mutation.state.variables === false,
        });
        if (state.control == null || stopping > 0) {
            void send({ command: 'set_control', control: null, home: false }).then((ack) => {
                if (!ack.ok) {
                    toast.negative(ack.error?.message ?? 'Could not stop homing.', ERROR_TOAST);
                }
            });
        }
    };

    return (
        <Switch
            isEmphasized
            isSelected={autoHome}
            // A hold mid-episode discards the episode.
            isDisabled={failureOf(statuses, 'environment') !== null || state.dataset?.is_recording}
            onChange={onChange}
        >
            Auto-home
        </Switch>
    );
};

/** The Teleoperate switch, with Auto-home under it for a follower that has a home pose. */
export const TeleopSwitches = ({ hotkey }: { hotkey?: string }) => (
    <Flex direction='column' gap='size-50'>
        <Flex alignItems='center' gap='size-100'>
            <TeleopSwitch hotkey={hotkey} />
            {hotkey && <Keyboard UNSAFE_className={classes.hotkey}>{formatKeyCombo(hotkey)}</Keyboard>}
        </Flex>
        <AutoHomeSwitch />
    </Flex>
);

/** Send the follower to its home pose now, which also ends teleoperation. Only for a follower that has one. */
export const HomeButton = () => {
    const { state, statuses, send } = useRuntimeSession();
    const { mutate: sendHome, isPending } = useMutation({
        mutationFn: async () => {
            const ack = await send({ command: 'set_control', control: null, home: true });
            if (!ack.ok) {
                toast.negative(ack.error?.message ?? 'Could not send the robot to its home pose.', ERROR_TOAST);
            }
        },
    });

    if (state?.environment?.can_home !== true) {
        return null;
    }

    return (
        <Button
            variant='secondary'
            // A failed environment has nothing to move; switching the control mid-episode discards the episode.
            isDisabled={isPending || failureOf(statuses, 'environment') !== null || state.dataset?.is_recording}
            onPress={() => sendHome()}
        >
            Send To Home Pose
        </Button>
    );
};

const LiveRobot = ({ robot }: { robot: AvailableSchemaRobot }) => {
    const joints = useSessionJoints();
    useSynchronizeModelJoints(joints, robot);

    return <RobotViewer robot={robot} />;
};

const ConnectionError = ({ error }: { error: SchemaErrorMessage }) => (
    <Flex width='100%' height='100%' justifyContent='center' alignItems='center'>
        <InlineAlert variant='error'>
            <strong>{getRobotConnectionErrorTitle(error.error_code)}</strong>
            <br />
            {error.message}
        </InlineAlert>
    </Flex>
);

/**
 * Load the environment that is loaded now again. A new load resolves it again, which points a
 * leader at the simulation's port; a reload would reconnect to the addresses it was loaded with.
 * The workspace may have swapped the page's environment for a saved one, so a saved environment is
 * loaded by its id; an unsaved one is the page's own, which ``retry`` loads. Nothing is sent if,
 * by the time the environment is fetched, another one is loaded or it no longer failed.
 */
const useLoadEnvironmentAgain = (isFailed: boolean) => {
    const { project_id } = useProjectId();
    const queryClient = useQueryClient();
    const { state, send, retry } = useRuntimeSession();
    const environment_id = state?.environment?.environment_id ?? null;
    const autopilot = state?.environment?.autopilot ?? false;
    const latest = useRef({ environment_id, isFailed, isMounted: true });
    latest.current = { ...latest.current, environment_id, isFailed };
    useEffect(() => {
        latest.current.isMounted = true;
        return () => {
            latest.current.isMounted = false;
        };
    }, []);

    return useCallback(async () => {
        if (environment_id === null) {
            retry();
            return;
        }
        const environments = await queryClient.fetchQuery(
            $api.queryOptions('get', '/api/projects/{project_id}/environments', {
                params: { path: { project_id } },
            })
        );
        const now = latest.current;
        const saved = environments.find((candidate) => candidate.id === environment_id);
        if (saved === undefined || !now.isMounted || now.environment_id !== environment_id || !now.isFailed) {
            return;
        }
        // An autopilot chosen for this session only stays: the simulation's autopilot leads through the new port.
        await send({
            command: 'load_environment',
            environment: savedEnvironmentDraft(saved, autopilot),
            unload_incompatible: false,
        });
    }, [environment_id, autopilot, project_id, queryClient, retry, send]);
};

/**
 * When each robot's environment was last loaded again, outside the cell, which a load in progress may
 * unmount and mount again. Simulations have no run id, so instead of once per run it is once while it
 * runs, and at most every ``RECOVER_AGAIN_MS`` should the cell miss the simulation stopping.
 */
const recoveredAt = new Map<string, number>();
const RECOVER_AGAIN_MS = 30_000;

/**
 * Load the environment again once the follower's simulation runs, if its follower or leader failed: a
 * session loaded before the simulation started has nothing to connect to, and the simulation may have
 * started on another port. After the load in flight settles, and not again until the simulation stops
 * or the environment comes up, so a failure for another reason is not retried in a loop.
 */
const useRetryWhenSimulationRuns = (robot: AvailableSchemaRobot) => {
    const { project_id } = useProjectId();
    const { statuses, isLoading } = useRuntimeSession();
    const { data: simulation } = useRobotSimulation(project_id, robot.id);
    const isRunning = simulation?.running === true;
    const failed = failureOf(statuses, 'environment') !== null || failureOf(statuses, 'environment/leader') !== null;
    // Up, not merely not failed: the load again passes through connecting on its way.
    const isUp = statuses.environment?.state === 'running' && !failed;
    const loadAgain = useLoadEnvironmentAgain(failed);

    useEffect(() => {
        if (!isRunning || isUp) {
            recoveredAt.delete(robot.id);
            return;
        }
        const last = recoveredAt.get(robot.id);
        if (failed && !isLoading && (last === undefined || Date.now() - last > RECOVER_AGAIN_MS)) {
            recoveredAt.set(robot.id, Date.now());
            void loadAgain();
        }
    }, [isRunning, isUp, failed, isLoading, loadAgain, robot.id]);

    return isRunning;
};

/** Forget when environments were loaded again; for tests. */
export const resetRecoveredSimulationRuns = () => recoveredAt.clear();

/** A simulated follower shows the simulation's own viewer, which offers to start it while it does not run. */
const SimulatedRobot = ({ robot, showTeleop }: { robot: AvailableSchemaRobot; showTeleop: boolean }) => {
    const { state, error, isLoading } = useRuntimeSession();
    const isRunning = useRetryWhenSimulationRuns(robot);

    if (isRunning && error !== null && !isLoading) {
        return <ConnectionError error={error} />;
    }

    const hasLeader = state?.environment?.robot_id === robot.id && state.environment.leader_id !== null;

    return <SimulationViewer robot={robot} actions={showTeleop && hasLeader ? <TeleopSwitches /> : undefined} />;
};

/** The session's follower. ``showTeleop`` puts the teleoperation switches on it, for pages without a side bar. */
export const RobotCell = ({ follower_id, showTeleop = true }: { follower_id: string; showTeleop?: boolean }) => {
    const { project_id } = useProjectId();
    const { state, error, isLoading } = useRuntimeSession();

    const { data: robot } = $api.useSuspenseQuery('get', '/api/projects/{project_id}/robots/{robot_id}', {
        params: { path: { project_id, robot_id: follower_id } },
    });
    const isSimulated = useRobotSimulationLaunch(robot.type) !== null;
    if (isUnavailableRobot(robot)) {
        return <UnavailableRobotViewer robotType={robot.type} />;
    }

    if (isSimulated) {
        return <SimulatedRobot robot={robot} showTeleop={showTeleop} />;
    }

    if (error !== null && !isLoading) {
        return <ConnectionError error={error} />;
    }

    if (state?.environment?.robot_id !== follower_id) {
        return (
            <Flex width='100%' height='100%' justifyContent='center' alignItems='center'>
                <ProgressCircle isIndeterminate aria-label='Connecting robot' />
            </Flex>
        );
    }

    return (
        <RobotModelsProvider>
            <View
                minWidth='size-4000'
                minHeight='size-4000'
                width='100%'
                height='100%'
                backgroundColor={'gray-600'}
                position={'relative'}
            >
                <LiveRobot robot={robot} />
                {showTeleop && state.environment.leader_id !== null && (
                    <View position={'absolute'} right={0} top={0} padding='size-100'>
                        <TeleopSwitches />
                    </View>
                )}
            </View>
        </RobotModelsProvider>
    );
};
