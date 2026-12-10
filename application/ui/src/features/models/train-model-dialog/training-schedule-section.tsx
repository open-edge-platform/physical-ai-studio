import { Flex, NumberField, Slider, Switch, Tooltip, TooltipTrigger } from '@geti-ui/ui';

import { FieldHelp } from './field-help';
import { TrainingLimitUnit } from './training-config';
import { TrainingConfig } from './use-training-config';

import classes from './train-model-dialog.module.css';

export const MIN_BATCH_SIZE_EXPONENT = 0;
export const MAX_BATCH_SIZE_EXPONENT = 8;

// The slider moves in exponents so every stop is a power of two (1, 2, 4, ... 256),
// which is what the trainer expects; the label maps back to the batch size itself.
export const batchSizeToExponent = (batchSize: number): number => {
    const exponent = Math.round(Math.log2(Math.max(batchSize, 1)));

    return Math.min(Math.max(exponent, MIN_BATCH_SIZE_EXPONENT), MAX_BATCH_SIZE_EXPONENT);
};

export const exponentToBatchSize = (exponent: number): number => 2 ** exponent;

export const describeTrainingBudget = (unit: TrainingLimitUnit, estimate: number | undefined, autoBatch: boolean) => {
    if (unit === 'steps') {
        if (autoBatch) {
            return 'Estimated epochs: unavailable with Auto batch size';
        }
        if (estimate === undefined) {
            return undefined;
        }
        const epochs =
            estimate > 0 && estimate < 0.01
                ? `<${(0.01).toLocaleString()}`
                : estimate.toLocaleString(undefined, { maximumFractionDigits: 2 });
        return `Estimated epochs: ${epochs}`;
    }
    if (estimate === undefined) {
        return undefined;
    }
    if (autoBatch) {
        return 'Training steps: set when training starts (Auto batch size)';
    }
    return `Estimated training steps: ${estimate.toLocaleString()}`;
};

interface TrainingScheduleSectionProps {
    config: TrainingConfig;
}

export const TrainingScheduleSection = ({ config }: TrainingScheduleSectionProps) => {
    const {
        state,
        dispatch,
        help,
        activeLimit,
        estimatedTrainingCount,
        autoScaleBatchSize,
        isAutoScaleBatchSupported,
    } = config;
    const { limitUnit } = state;
    const nextUnit: TrainingLimitUnit = limitUnit === 'epochs' ? 'steps' : 'epochs';

    return (
        <div className={classes.scheduleRow}>
            <div className={classes.budgetFieldWrapper}>
                <NumberField
                    label={limitUnit === 'epochs' ? 'Max Epochs' : 'Max Steps'}
                    description={describeTrainingBudget(limitUnit, estimatedTrainingCount, autoScaleBatchSize)}
                    value={activeLimit}
                    onChange={(value) => dispatch({ type: 'setTeacherCount', value })}
                    minValue={1}
                    maxValue={limitUnit === 'epochs' ? 10_000 : 100_000}
                    step={1}
                    width='100%'
                    contextualHelp={
                        <FieldHelp title={limitUnit === 'epochs' ? 'Max epochs' : 'Max steps'}>
                            {limitUnit === 'epochs'
                                ? (help['max_epochs'] ?? (
                                      <>
                                          Total number of training epochs. Training will stop after this many full
                                          passes through the dataset. We recommend training for 5 to 10 epochs.
                                      </>
                                  ))
                                : (help['max_steps'] ?? 'Optimizer updates. Batch size controls samples per update.')}
                        </FieldHelp>
                    }
                />
                <TooltipTrigger delay={300}>
                    <button
                        type='button'
                        className={classes.unitToggleButton}
                        aria-label={`Training limit unit: ${limitUnit}. Switch to ${nextUnit}`}
                        onClick={() => dispatch({ type: 'setLimitUnit', value: nextUnit })}
                    >
                        {limitUnit}
                    </button>
                    <Tooltip>Switch to {nextUnit}</Tooltip>
                </TooltipTrigger>
            </div>

            <div className={classes.batchSizeRow}>
                <Slider
                    label='Batch Size'
                    value={batchSizeToExponent(state.batchSize)}
                    onChange={(exponent) => dispatch({ type: 'setBatchSize', value: exponentToBatchSize(exponent) })}
                    getValueLabel={(exponent) => `${exponentToBatchSize(exponent)}`}
                    minValue={MIN_BATCH_SIZE_EXPONENT}
                    maxValue={MAX_BATCH_SIZE_EXPONENT}
                    step={1}
                    flex
                    isFilled
                    isDisabled={autoScaleBatchSize}
                    contextualHelp={
                        <FieldHelp title='Batch size' ariaLabel='Batch size help'>
                            {help['batch_size'] ?? (
                                <>
                                    Number of samples processed in each training step. Larger batches use the device
                                    more efficiently and give smoother gradient updates, but need more memory and a much
                                    larger batch may need a higher learning rate to train as well.
                                </>
                            )}
                        </FieldHelp>
                    }
                />
                {isAutoScaleBatchSupported && (
                    <Flex direction='row' gap='size-100' alignItems='center'>
                        <Switch
                            isEmphasized
                            isSelected={autoScaleBatchSize}
                            onChange={(value) => dispatch({ type: 'setAutoScaleBatchSizeRequested', value })}
                        >
                            Auto
                        </Switch>
                        <FieldHelp title='Auto scale batch size'>
                            {help['auto_scale_batch_size'] ?? (
                                <>
                                    Automatically finds the largest batch size that fits in GPU memory before training
                                    starts, so the batch size slider is ignored.
                                </>
                            )}
                        </FieldHelp>
                    </Flex>
                )}
            </div>
        </div>
    );
};
