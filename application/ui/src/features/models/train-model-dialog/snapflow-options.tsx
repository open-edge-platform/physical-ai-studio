import { NumberField } from '@geti-ui/ui';

import { FieldHelp } from './field-help';
import { OptionToggle } from './option-toggle';
import { MIN_EPOCHS_FOR_SNAPFLOW } from './training-config';
import { TrainingConfig } from './use-training-config';

interface SnapflowOptionsProps {
    config: TrainingConfig;
}

export const SnapflowOptions = ({ config }: SnapflowOptionsProps) => {
    const { state, dispatch, help, isSnapflowSupported, activeLimit, distillLimit } = config;

    if (!isSnapflowSupported) {
        return null;
    }

    const { limitUnit, snapflow } = state;
    // A single-epoch run has no epoch left over to train the policy that gets distilled.
    const isTooFewEpochs = limitUnit === 'epochs' && activeLimit < MIN_EPOCHS_FOR_SNAPFLOW;

    const unitLabel = limitUnit === 'epochs' ? (distillLimit === 1 ? 'epoch' : 'epochs') : 'steps';
    const summary = snapflow.enabled ? `+${distillLimit.toLocaleString()} ${unitLabel}` : undefined;

    return (
        <OptionToggle
            label='SnapFlow distillation'
            isSelected={snapflow.enabled}
            isDisabled={isTooFewEpochs}
            disabledReason={isTooFewEpochs ? `Requires at least ${MIN_EPOCHS_FOR_SNAPFLOW} epochs` : undefined}
            summary={summary}
            onChange={(value) => dispatch({ type: 'setSnapflowEnabled', value })}
            helpText={
                help['snapflow'] ?? (
                    <>
                        Trains normally for the full training budget, then spends additional time distilling the policy
                        so it generates an action chunk in a single denoising step instead of ten. The exported model is
                        the distilled one, which runs several times faster on the robot at comparable task success.
                    </>
                )
            }
        >
            <NumberField
                label={limitUnit === 'epochs' ? 'Distillation epochs' : 'Distillation steps'}
                maxWidth='size-2400'
                value={distillLimit}
                onChange={(value) => dispatch({ type: 'setDistillCount', value })}
                minValue={1}
                maxValue={limitUnit === 'epochs' ? 10_000 : 100_000}
                step={1}
                width='100%'
                isDisabled={!snapflow.enabled || isTooFewEpochs}
                contextualHelp={
                    <FieldHelp title={limitUnit === 'epochs' ? 'Distillation epochs' : 'Distillation steps'}>
                        {limitUnit === 'epochs'
                            ? (help['snapflow.distill_epochs'] ??
                              'How many additional epochs to perform distilling after normal ' +
                                  'finetuning. We recommend 2-5 epochs.')
                            : (help['snapflow.distill_steps'] ?? 'Extra optimizer updates after the teacher.')}
                    </FieldHelp>
                }
            />
        </OptionToggle>
    );
};
