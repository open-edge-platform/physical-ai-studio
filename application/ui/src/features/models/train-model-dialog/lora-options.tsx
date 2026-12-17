import { Checkbox, Flex, NumberField } from '@geti-ui/ui';

import { FieldHelp } from './field-help';
import { OptionToggle } from './option-toggle';
import { TrainingConfig } from './use-training-config';

import classes from './train-model-dialog.module.css';

interface LoraOptionsProps {
    config: TrainingConfig;
}

export const LoraOptions = ({ config }: LoraOptionsProps) => {
    const { state, dispatch, help, isLoraSupported } = config;

    if (!isLoraSupported) {
        return null;
    }

    const { lora } = state;
    const updateLora = (patch: Partial<typeof lora>) => dispatch({ type: 'updateLora', patch });

    const summary = lora.enabled
        ? [
              `Rank ${lora.rank}`,
              lora.alpha !== null ? `Alpha ${lora.alpha}` : undefined,
              lora.useDora ? 'DoRA' : undefined,
          ]
              .filter(Boolean)
              .join(' · ')
        : undefined;

    return (
        <OptionToggle
            label='LoRA fine-tuning'
            isSelected={lora.enabled}
            summary={summary}
            onChange={(enabled) => updateLora({ enabled })}
            bodyClassName={classes.optionCardStack}
            helpText={
                help['lora'] ?? (
                    <>
                        Freezes the base model and trains small low-rank adapters instead of every parameter. Uses far
                        less memory and trains faster, at the cost of some capacity versus full fine-tuning. The
                        learning rate is automatically scaled up to suit adapter training.
                    </>
                )
            }
        >
            <div className={classes.loraGrid}>
                <NumberField
                    label='LoRA rank'
                    value={lora.rank}
                    onChange={(rank) => updateLora({ rank })}
                    minValue={8}
                    maxValue={256}
                    step={8}
                    width='100%'
                    contextualHelp={
                        <FieldHelp title='LoRA rank'>
                            {help['lora.rank'] ?? (
                                <>
                                    Dimension of the low-rank decomposition. Higher rank means more trainable parameters
                                    and closer to full fine-tuning. 16 is lighter, 32 is a reasonable default, 64 gives
                                    more capacity for larger datasets.
                                </>
                            )}
                        </FieldHelp>
                    }
                />
                <NumberField
                    label='LoRA alpha'
                    description='Defaults to rank'
                    value={lora.alpha ?? undefined}
                    onChange={(alpha) => updateLora({ alpha })}
                    minValue={1}
                    width='100%'
                    contextualHelp={
                        <FieldHelp title='LoRA alpha'>
                            {help['lora.alpha'] ?? (
                                <>
                                    Scaling numerator (scaling = alpha / rank). Leave empty to default to the rank
                                    (scaling = 1.0). Increase for a stronger adaptation signal.
                                </>
                            )}
                        </FieldHelp>
                    }
                />
                <NumberField
                    label='LoRA dropout'
                    value={lora.dropout}
                    onChange={(dropout) => updateLora({ dropout })}
                    minValue={0}
                    maxValue={0.99}
                    step={0.01}
                    width='100%'
                    contextualHelp={
                        <FieldHelp title='LoRA dropout'>
                            {help['lora.dropout'] ?? 'Dropout probability applied to LoRA adapter inputs.'}
                        </FieldHelp>
                    }
                />
            </div>
            <Flex direction='row' gap='size-100' alignItems='center'>
                <Checkbox isEmphasized isSelected={lora.useDora} onChange={(useDora) => updateLora({ useDora })}>
                    Use DoRA
                </Checkbox>
                <FieldHelp title='Use DoRA'>
                    {help['lora.use_dora'] ?? (
                        <>
                            Weight-Decomposed Low-Rank Adaptation: learns a per-column magnitude vector on top of the
                            LoRA update. Typically improves quality at low ranks at the cost of slightly more
                            compute/memory.
                        </>
                    )}
                </FieldHelp>
            </Flex>
        </OptionToggle>
    );
};
