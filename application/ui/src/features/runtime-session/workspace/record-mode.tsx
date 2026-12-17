import { FormEvent, useEffect, useState } from 'react';

import { Button, Flex, Form, Item, Keyboard, Picker, Slider, Text, TextArea, toast } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import {
    SchemaRobotSimulation,
    SchemaSessionDataset,
    SchemaSessionEnvironment,
    SchemaSessionState,
} from '../../../api/openapi-spec';
import { formatKeyCombo, getEffectiveBindings } from '../../hotkeys/key-combo';
import { useHotkey } from '../../hotkeys/use-hotkey';
import { useProjectId } from '../../projects/use-project';
import { AUTOPILOT_LABEL } from '../../robots/environment-form/robot-form';
import { AutomaticRecording, isAutopilotRecording } from '../../simulation/automatic-recording';
import { AutopilotStatus } from '../../simulation/autopilot-status';
import { useRobotSimulationLaunch } from '../../simulation/robot-simulation';
import { useRobotSimulation } from '../../simulation/use-robot-simulation';
import { HomeButton, TeleopSwitches } from '../cells/robot-cell';
import {
    ERROR_TOAST,
    failureOf,
    savedEnvironmentDraft,
    Statuses,
    useRuntimeSession,
} from '../runtime-session-provider';

import classes from './record-mode.module.css';

const RecordingTimer = () => {
    const [seconds, setSeconds] = useState(0);

    useEffect(() => {
        const timer = window.setInterval(() => setSeconds((value) => value + 1), 1000);
        return () => window.clearInterval(timer);
    }, []);

    const hours = Math.floor(seconds / 3600);
    const minutes = Math.floor((seconds % 3600) / 60)
        .toString()
        .padStart(2, '0');
    const remainingSeconds = (seconds % 60).toString().padStart(2, '0');

    return (
        <span className={classes.timer} aria-hidden='true'>
            {hours > 0
                ? hours.toString().padStart(2, '0') + ':' + minutes + ':' + remainingSeconds
                : minutes + ':' + remainingSeconds}
        </span>
    );
};

const RecordingStatus = () => (
    <div className={classes.toolbarStatus} role='status' aria-live='polite'>
        <span className={classes.recordingDot} aria-hidden='true' />
        <div className={classes.statusCopy}>
            <strong>Recording episode</strong>
        </div>
        <RecordingTimer />
    </div>
);

/** Send a recording command and report a failure; ``isPending`` while one is in flight. */
const useRecordingCommand = () => {
    const { send } = useRuntimeSession();
    const [isPending, setIsPending] = useState(false);

    const run = async (command: Parameters<typeof send>[0]) => {
        setIsPending(true);
        try {
            const ack = await send(command);
            if (!ack.ok) {
                toast.negative(ack.error?.message ?? 'The recording command failed.', ERROR_TOAST);
            }
        } finally {
            setIsPending(false);
        }
    };

    return { run, isPending };
};

/** The dataset's default task, as the task box starts with it; refetched when the dataset is swapped. */
const useDefaultTask = (dataset_id: string | undefined) => {
    const { data } = $api.useQuery(
        'get',
        '/api/dataset/{dataset_id}',
        { params: { path: { dataset_id: dataset_id ?? '' } } },
        { enabled: dataset_id !== undefined }
    );
    return data?.default_task ?? '';
};

/** The rate a dataset with nothing recorded yet is recorded at; changing it loads the dataset again at that rate. */
const RecordingRate = ({ dataset, isLocked = false }: { dataset: SchemaSessionDataset; isLocked?: boolean }) => {
    const [fps, setFps] = useState(dataset.fps);
    const { run, isPending } = useRecordingCommand();

    useEffect(() => setFps(dataset.fps), [dataset.fps]);

    // Once it has episodes, here or on disk, the dataset has its own rate.
    const isFixed = dataset.fps_fixed || dataset.episodes_recorded > 0 || dataset.is_recording;
    const reload = (value: number) => {
        if (value !== dataset.fps) {
            void run({ command: 'load_dataset', dataset_id: dataset.dataset_id, fps: value });
        }
    };

    return (
        <Slider
            label='Recording rate'
            value={fps}
            onChange={setFps}
            onChangeEnd={reload}
            minValue={10}
            maxValue={100}
            step={5}
            getValueLabel={(value) => `${value} fps`}
            isDisabled={isFixed || isPending || isLocked}
            width='100%'
        />
    );
};

/**
 * Why an episode cannot start now, or ``null`` when it can. The backend refuses a start without a dataset
 * or on a failed environment. Without an environment it still accepts one on a dataset kept loaded, as on
 * main; only the UI keeps Start off then, as there is nothing to record from.
 */
export const whyNotRecordable = (state: SchemaSessionState | null | undefined, statuses: Statuses): string | null => {
    if (state?.environment != null && state.environment.cameras.length === 0) {
        return (
            'This environment has no cameras, so episodes cannot be recorded. ' +
            'Add a camera to the environment first.'
        );
    }
    if (state?.dataset == null) {
        return 'Load a dataset to record into.';
    }
    if (state.environment == null) {
        return 'Load an environment to record.';
    }
    const failure = failureOf(statuses, 'environment');
    if (failure !== null) {
        return `The environment failed: ${failure}. Reload it to record.`;
    }
    return null;
};

/**
 * Who leads a simulated follower in this session: the saved environment's teleoperator, or the
 * simulation's autopilot, without editing the saved environment. Choosing loads the environment again.
 */
const TeleoperatorChoice = ({ environment }: { environment: SchemaSessionEnvironment }) => {
    const { project_id } = useProjectId();
    const { state, send } = useRuntimeSession();
    const [isPending, setIsPending] = useState(false);
    const { data: robots } = $api.useSuspenseQuery('get', '/api/projects/{project_id}/robots', {
        params: { path: { project_id } },
    });
    const { data: environments = [] } = $api.useQuery('get', '/api/projects/{project_id}/environments', {
        params: { path: { project_id } },
    });
    const follower = robots.find(({ id }) => id === environment.robot_id);
    const isSimulated = useRobotSimulationLaunch(follower?.type ?? '') !== null;
    const saved = environments.find(({ id }) => id === environment.environment_id);
    const savedTeleoperator = saved?.robots?.find(({ robot_id }) => robot_id === environment.robot_id)?.tele_operator;

    // An environment saved with the autopilot has nothing else to offer.
    if (
        !isSimulated ||
        saved === undefined ||
        savedTeleoperator === undefined ||
        savedTeleoperator.type === 'autopilot'
    ) {
        return null;
    }
    const savedLabel =
        savedTeleoperator.type === 'robot'
            ? (robots.find(({ id }) => id === savedTeleoperator.robot_id)?.name ?? 'Leader arm')
            : 'None';

    const choose = async (autopilot: boolean) => {
        setIsPending(true);
        try {
            const ack = await send({
                command: 'load_environment',
                environment: savedEnvironmentDraft(saved, autopilot),
                unload_incompatible: false,
            });
            if (!ack.ok) {
                toast.negative(ack.error?.message ?? 'Could not change the teleoperator.', ERROR_TOAST);
            }
        } finally {
            setIsPending(false);
        }
    };

    return (
        <Picker
            label='Teleoperator'
            width='100%'
            selectedKey={environment.autopilot ? 'autopilot' : 'saved'}
            onSelectionChange={(key) => {
                if (key !== null && (key === 'autopilot') !== environment.autopilot) {
                    void choose(key === 'autopilot');
                }
            }}
            // Loading the environment again stops teleop and automatic recording, and would discard the
            // episode being recorded.
            isDisabled={isPending || state?.dataset?.is_recording || isAutopilotRecording(state?.autopilot_recording)}
        >
            <Item key='saved'>{savedLabel}</Item>
            <Item key='autopilot'>{AUTOPILOT_LABEL}</Item>
        </Picker>
    );
};

/** Why the follower's simulation cannot record automatically now, as it last reported; '' while unknown. */
export const autopilotRecordingUnavailable = (simulation: SchemaRobotSimulation | undefined): string | null => {
    if (simulation === undefined) {
        return '';
    }
    if (!simulation.running) {
        return 'Start the simulation from Studio to record automatically.';
    }
    if (simulation.started_by !== 'studio') {
        return 'Automatic recording records only a simulation Studio started: start it from Studio.';
    }
    if (simulation.autopilot_support == null) {
        return 'This simulation cannot record automatically: update its plugin.';
    }
    if (!simulation.autopilot_support.supported) {
        return simulation.autopilot_support.reason ?? 'This scene cannot record automatically.';
    }
    return null;
};

/** With the autopilot leading, recording is automatic: the session asks the simulation for each episode. */
const AutopilotRecording = ({ robot_id, canRecord }: { robot_id: string; canRecord: boolean }) => {
    const { state, send } = useRuntimeSession();
    const { project_id } = useProjectId();
    const { data: simulation } = useRobotSimulation(project_id, robot_id);
    return (
        <AutomaticRecording
            state={state}
            send={send}
            canRecord={canRecord}
            options={simulation?.autopilot_support?.options ?? null}
            unavailable={autopilotRecordingUnavailable(simulation)}
        />
    );
};

/** Record mode's side bar: teleoperation, the task, and start / accept / discard with their hotkeys. */
export const RecordMode = () => {
    const { state, statuses } = useRuntimeSession();
    const dataset = state?.dataset ?? undefined;
    const defaultTask = useDefaultTask(dataset?.dataset_id);
    const [task, setTask] = useState(defaultTask);
    const { run, isPending } = useRecordingCommand();

    useEffect(() => setTask(defaultTask), [defaultTask]);

    const { data: settings } = $api.useSuspenseQuery('get', '/api/settings');
    const bindings = getEffectiveBindings(settings.hotkeys.bindings);
    const toggleKey = bindings['recording.toggle_teleop'];
    // Do not turn an existing custom Start shortcut into a robot command.
    const teleopKey = toggleKey === bindings['recording.start_episode'] ? undefined : toggleKey;

    const isRecording = dataset?.is_recording ?? false;
    const environment = state?.environment ?? null;
    // With the autopilot leading, the simulation starts and ends the episodes: no manual ones.
    const autopilot = environment?.autopilot === true;
    // The dataset stays loaded without a working environment, with nothing to record from.
    const canRecord =
        dataset !== undefined &&
        !isPending &&
        state?.environment != null &&
        state.environment.cameras.length > 0 &&
        failureOf(statuses, 'environment') === null;
    const notRecordable = whyNotRecordable(state, statuses);
    const canStart = notRecordable === null && !isPending;

    const start = () => void run({ command: 'start_episode', task });
    const save = () => void run({ command: 'save_episode' });
    const discard = () => void run({ command: 'discard_episode' });

    const manual = canRecord && !autopilot;
    useHotkey(bindings['recording.start_episode'], start, canStart && !autopilot && !isRecording && task !== '');
    useHotkey(bindings['recording.accept_episode'], save, manual && isRecording);
    useHotkey(bindings['recording.discard_episode'], discard, manual && isRecording);

    const onStart = (event: FormEvent) => {
        event.preventDefault();
        if (task !== '' && canStart) {
            start();
        }
    };

    if (environment !== null && autopilot) {
        return (
            <Flex direction='column' gap='size-200'>
                <TeleoperatorChoice environment={environment} />
                <AutopilotStatus recording={state?.autopilot_recording} />
                {/* Loading the dataset at another rate would stop an automatic recording. */}
                {dataset !== undefined && (
                    <RecordingRate dataset={dataset} isLocked={isAutopilotRecording(state?.autopilot_recording)} />
                )}
                <AutopilotRecording robot_id={environment.robot_id} canRecord={canRecord} />
            </Flex>
        );
    }

    return (
        <Flex direction='column' gap='size-200'>
            {environment !== null && <TeleoperatorChoice environment={environment} />}
            {environment?.leader_id != null && <TeleopSwitches hotkey={isPending ? undefined : teleopKey} />}
            <Form validationBehavior='native' onSubmit={onStart}>
                <Flex direction='column' gap='size-150'>
                    <TextArea
                        label='Task'
                        isReadOnly={isRecording}
                        errorMessage={'A task is required in order to record.'}
                        name='Task'
                        width='100%'
                        isRequired
                        value={task}
                        onChange={setTask}
                    />
                    {dataset !== undefined && <RecordingRate dataset={dataset} />}
                    {isRecording && <RecordingStatus />}
                    {isRecording ? (
                        <Flex gap='size-100'>
                            <Button flex isDisabled={isPending} variant={'negative'} onPress={discard}>
                                <Text>Discard</Text>
                                <Keyboard UNSAFE_className={classes.hotkey}>
                                    {formatKeyCombo(bindings['recording.discard_episode'])}
                                </Keyboard>
                            </Button>
                            <Button flex isPending={isPending} onPress={save}>
                                <Text>Accept</Text>
                                <Keyboard UNSAFE_className={classes.hotkey}>
                                    {formatKeyCombo(bindings['recording.accept_episode'])}
                                </Keyboard>
                            </Button>
                        </Flex>
                    ) : (
                        <>
                            <Button
                                type={'submit'}
                                isPending={isPending}
                                isDisabled={notRecordable !== null}
                                aria-describedby={notRecordable !== null ? 'why-not-recordable' : undefined}
                            >
                                <Text>Start episode</Text>
                                <Keyboard UNSAFE_className={classes.hotkey}>
                                    {formatKeyCombo(bindings['recording.start_episode'])}
                                </Keyboard>
                            </Button>
                            {notRecordable !== null && (
                                <Text id='why-not-recordable' UNSAFE_className={classes.notRecordable}>
                                    {notRecordable}
                                </Text>
                            )}
                        </>
                    )}
                    <HomeButton />
                </Flex>
            </Form>
        </Flex>
    );
};
