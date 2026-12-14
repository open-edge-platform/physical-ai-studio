import { Slider, Text } from '@geti-ui/ui';

import {
    ExecutionMode,
    GUIDANCE_RANGE,
    MAX_HORIZON,
    THRESHOLD_RANGE,
    useInferenceSettings,
} from './inference-settings';

export const RTC_HORIZON = 25;

export const clampHorizon = (chosen: number | null, exportMaxHorizon: number | null | undefined) => {
    const maxHorizon = Math.min(exportMaxHorizon ?? RTC_HORIZON, MAX_HORIZON);
    return { horizon: Math.min(chosen ?? RTC_HORIZON, maxHorizon), maxHorizon };
};

interface ExecutionFieldsProps {
    isDisabled: boolean;
}

const ChunkThresholdField = ({ isDisabled }: ExecutionFieldsProps) => {
    const { threshold, setThreshold } = useInferenceSettings();
    return (
        <Slider
            label='Request the next chunk at'
            width='100%'
            minValue={THRESHOLD_RANGE.min}
            maxValue={THRESHOLD_RANGE.max}
            step={THRESHOLD_RANGE.step}
            value={threshold}
            onChange={setThreshold}
            formatOptions={{ style: 'percent' }}
            isDisabled={isDisabled}
        />
    );
};

interface RtcExecutionFieldsProps extends ExecutionFieldsProps {
    exportMaxHorizon: number | null | undefined;
}

const RtcExecutionFields = ({ exportMaxHorizon, isDisabled }: RtcExecutionFieldsProps) => {
    const { horizon: chosenHorizon, setHorizon, guidance, setGuidance } = useInferenceSettings();
    const { horizon, maxHorizon } = clampHorizon(chosenHorizon, exportMaxHorizon);

    return (
        <>
            {maxHorizon > 1 ? (
                <Slider
                    label='Guided actions (horizon)'
                    width='100%'
                    minValue={1}
                    maxValue={maxHorizon}
                    step={1}
                    value={horizon}
                    onChange={setHorizon}
                    isDisabled={isDisabled}
                />
            ) : (
                // A chunk of 2 or 3 actions guides exactly one: nothing to choose.
                <Text>Guided actions (horizon): 1</Text>
            )}
            <Slider
                label='Guidance weight'
                width='100%'
                minValue={GUIDANCE_RANGE.min}
                maxValue={GUIDANCE_RANGE.max}
                step={GUIDANCE_RANGE.step}
                value={guidance}
                onChange={setGuidance}
                isDisabled={isDisabled}
            />
        </>
    );
};

interface ExecutionConfigFieldsProps extends ExecutionFieldsProps {
    mode: ExecutionMode;
    exportMaxHorizon: number | null | undefined;
}

/** Per-mode execution controls for the inference side bar. */
export const ExecutionConfigFields = ({ mode, exportMaxHorizon, isDisabled }: ExecutionConfigFieldsProps) => {
    if (mode === 'rtc') {
        return <RtcExecutionFields exportMaxHorizon={exportMaxHorizon} isDisabled={isDisabled} />;
    }
    return <ChunkThresholdField isDisabled={isDisabled} />;
};
