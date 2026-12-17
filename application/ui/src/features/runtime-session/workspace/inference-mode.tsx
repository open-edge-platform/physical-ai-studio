import { useEffect, useMemo, useState } from 'react';

import { Button, Flex, Item, Picker, Slider, Text, TextArea, toast } from '@geti-ui/ui';

import { SchemaModelControlConfig } from '../../../api/openapi-spec';
import { HomeButton } from '../cells/robot-cell';
import { ERROR_TOAST, failureOf, useRuntimeSession } from '../runtime-session-provider';
import { clampHorizon, ExecutionConfigFields } from './execution-config-fields';
import { ExecutionConfig, ExecutionMode, HZ_RANGE, useInferenceSettings } from './inference-settings';

const EXECUTION_MODES: { key: ExecutionMode; label: string; unavailable: string }[] = [
    { key: 'sync', label: 'Synchronous', unavailable: 'Needs a model exported without RTC' },
    { key: 'async', label: 'Asynchronous', unavailable: 'Needs a model exported without RTC' },
    { key: 'rtc', label: 'Real-time chunking (RTC)', unavailable: 'Needs a model exported with RTC' },
];

/** An RTC export runs only with RTC, and an export without RTC only synchronously or asynchronously. */
const fitsModel = (mode: ExecutionMode, modelTakesRtc: boolean | undefined) =>
    modelTakesRtc === undefined || (mode === 'rtc') === modelTakesRtc;

const RTC_ONLY = "This export's manifest lists the RTC inputs, so it runs only with RTC.";
const RTC_UNCHECKED =
    'For a PyTorch checkpoint Studio cannot check that the policy uses them; ' +
    'if it was exported with RTC by mistake, export it again without RTC.';

/** Inference mode's side bar: task, execution settings, play / stop and manual homing. */
export const InferenceMode = () => {
    const { state, statuses, send } = useRuntimeSession();
    // Held above this panel, which unmounts on every mode switch.
    const {
        task,
        setTask,
        offerTask,
        mode: chosenMode,
        setMode,
        threshold,
        hz,
        setHz,
        horizon: chosenHorizon,
        guidance,
    } = useInferenceSettings();
    const modelTakesRtc = state?.model == null ? undefined : state.model.rtc === true;
    // Rebuild item objects when the export changes so Picker refreshes option descriptions.
    const modeItems = useMemo(
        () => EXECUTION_MODES.map((item) => ({ ...item, isUnavailable: !fitsModel(item.key, modelTakesRtc) })),
        [modelTakesRtc]
    );
    const unavailableModes = modeItems.filter((item) => item.isUnavailable).map((item) => item.key);
    const mode = fitsModel(chosenMode, modelTakesRtc) ? chosenMode : modelTakesRtc ? 'rtc' : 'sync';
    const [isPending, setIsPending] = useState(false);

    // A model trained on a fixed set of tasks only takes one of them.
    const tasks = state?.model?.tasks ?? [];
    const selectedTask = tasks.length > 0 && !tasks.includes(task) ? tasks[0] : task;
    // Keep the one shown as the task, so a free-text model loaded next starts from what ran,
    // unless the operator set a task.
    useEffect(() => {
        if (selectedTask !== task) {
            offerTask(selectedTask);
        }
    }, [selectedTask, task, offerTask]);

    const isRunning = state?.control?.type === 'model';
    const canRun =
        state?.environment != null &&
        failureOf(statuses, 'environment') === null &&
        state.model != null &&
        failureOf(statuses, 'model') === null;

    const setControl = async (control: SchemaModelControlConfig | null) => {
        setIsPending(true);
        try {
            const ack = await send({ command: 'set_control', control, home: false });
            if (!ack.ok) {
                toast.negative(ack.error?.message ?? 'Could not run the model.', ERROR_TOAST);
            }
        } finally {
            setIsPending(false);
        }
    };

    const buildExecution = (): ExecutionConfig => {
        if (mode === 'rtc') {
            const { horizon } = clampHorizon(chosenHorizon, state?.model?.rtc_max_horizon);
            return { mode: 'rtc', execution_horizon: horizon, max_guidance_weight: guidance };
        }
        return { mode, request_threshold: threshold };
    };

    const play = () =>
        void setControl({
            type: 'model',
            task: selectedTask,
            hz,
            execution: buildExecution(),
            // The follower eases onto the model's actions, which may start far from where it is.
            grace_s: 3,
        });

    return (
        <Flex direction='column' gap='size-200'>
            {tasks.length > 0 ? (
                <Picker
                    label='Task'
                    width='100%'
                    items={tasks.map((value) => ({ id: value }))}
                    selectedKey={selectedTask}
                    onSelectionChange={(key) => key !== null && setTask(String(key))}
                    isDisabled={isRunning}
                >
                    {(item) => <Item key={item.id}>{item.id}</Item>}
                </Picker>
            ) : (
                <TextArea label='Task' width='100%' value={task} onChange={setTask} isReadOnly={isRunning} />
            )}
            <Picker
                label='Execution'
                width='100%'
                items={modeItems}
                selectedKey={mode}
                disabledKeys={unavailableModes}
                onSelectionChange={(key) => key !== null && setMode(key as ExecutionMode)}
                description={
                    modelTakesRtc
                        ? state?.model?.backend === 'torch'
                            ? `${RTC_ONLY} ${RTC_UNCHECKED}`
                            : RTC_ONLY
                        : undefined
                }
                isDisabled={isRunning}
            >
                {(item) => (
                    <Item key={item.key} textValue={item.label}>
                        <Text>{item.label}</Text>
                        {item.isUnavailable ? <Text slot='description'>{item.unavailable}</Text> : null}
                    </Item>
                )}
            </Picker>
            <Slider
                label='Action rate'
                width='100%'
                minValue={HZ_RANGE.min}
                maxValue={HZ_RANGE.max}
                step={HZ_RANGE.step}
                value={hz}
                onChange={setHz}
                getValueLabel={(value) => `${value} Hz`}
                isDisabled={isRunning}
            />
            <ExecutionConfigFields
                mode={mode}
                exportMaxHorizon={state?.model?.rtc_max_horizon}
                isDisabled={isRunning}
            />
            {isRunning ? (
                <Button variant='secondary' isPending={isPending} onPress={() => void setControl(null)}>
                    Stop
                </Button>
            ) : (
                <Button isPending={isPending} isDisabled={!canRun} onPress={play}>
                    Play
                </Button>
            )}
            {!isRunning && !isPending && <HomeButton />}
        </Flex>
    );
};
