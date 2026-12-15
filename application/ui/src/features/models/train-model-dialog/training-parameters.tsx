import {
    Checkbox,
    Content,
    ContextualHelp,
    Flex,
    Heading,
    Item,
    Key,
    NumberField,
    Picker,
    Slider,
    Switch,
    Text,
    TextField,
} from '@geti-ui/ui';

import { SchemaPolicyTrainingConfiguration } from '../../../api/openapi-spec';
import { CHECKPOINT_PERCENTAGE_PRESETS } from './extra-checkpoints';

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

export const RECOMMENDED_PRECISION: Record<string, string> = {
    cuda: 'bf16-mixed',
};

/**
 * Distillation needs at least one epoch to train the policy it distils, plus
 * one to distil it, so a single-epoch run cannot use SnapFlow at all.
 */
export const MIN_EPOCHS_FOR_SNAPFLOW = 2;

export const PRECISION_LABELS: Record<string, string> = {
    'bf16-mixed': 'BF16 Mixed',
    'bf16-true': 'BF16 True',
    '32-true': '32-bit',
};

interface TrainingParametersProps {
    help?: SchemaPolicyTrainingConfiguration['help'];
    maxEpochs: number;
    onMaxEpochsChange: (value: number) => void;
    batchSize: number;
    trainingSteps?: number;
    onBatchSizeChange: (value: number) => void;
    numWorkers: Key | null;
    onNumWorkersChange: (value: Key | null) => void;
    autoScaleBatchSize: boolean;
    onAutoScaleBatchSizeChange: (value: boolean) => void;
    precision: Key | null;
    onPrecisionChange: (value: Key | null) => void;
    compileModel: boolean;
    onCompileModelChange: (value: boolean) => void;
    augmentImages: boolean;
    onAugmentImagesChange: (value: boolean) => void;
    extraCheckpointsEnabled: boolean;
    onExtraCheckpointsEnabledChange: (value: boolean) => void;
    checkpointPercentages: number[];
    onCheckpointPercentagesChange: (value: number[]) => void;
    checkpointEpochsInput: string;
    onCheckpointEpochsInputChange: (value: string) => void;
    checkpointEpochsError: string | null;
    checkpointStepsInput: string;
    onCheckpointStepsInputChange: (value: string) => void;
    checkpointStepsError: string | null;
    isAutoScaleBatchDisabled: boolean;
    deviceType: string | undefined;
    recommendedPrecision?: string | null;
    /** False for policies without a LoRA/DoRA mixin; hides the LoRA controls entirely. */
    isLoraSupported: boolean;
    loraEnabled: boolean;
    onLoraEnabledChange: (value: boolean) => void;
    loraRank: number;
    onLoraRankChange: (value: number) => void;
    loraAlpha: number | null;
    onLoraAlphaChange: (value: number | null) => void;
    loraDropout: number;
    onLoraDropoutChange: (value: number) => void;
    loraUseDora: boolean;
    onLoraUseDoraChange: (value: boolean) => void;
    /** False for policies without a flow-matching sampler; hides the SnapFlow controls entirely. */
    isSnapflowSupported: boolean;
    snapflowEnabled: boolean;
    onSnapflowEnabledChange: (value: boolean) => void;
    snapflowDistillEpochs: number;
    onSnapflowDistillEpochsChange: (value: number) => void;
}

export const TrainingParameters = ({
    help = {},
    maxEpochs,
    onMaxEpochsChange,
    batchSize,
    trainingSteps,
    onBatchSizeChange,
    numWorkers,
    onNumWorkersChange,
    autoScaleBatchSize,
    onAutoScaleBatchSizeChange,
    precision,
    onPrecisionChange,
    compileModel,
    onCompileModelChange,
    augmentImages,
    onAugmentImagesChange,
    extraCheckpointsEnabled,
    onExtraCheckpointsEnabledChange,
    checkpointPercentages,
    onCheckpointPercentagesChange,
    checkpointEpochsInput,
    onCheckpointEpochsInputChange,
    checkpointEpochsError,
    checkpointStepsInput,
    onCheckpointStepsInputChange,
    checkpointStepsError,
    isAutoScaleBatchDisabled,
    deviceType,
    recommendedPrecision,
    isLoraSupported,
    loraEnabled,
    onLoraEnabledChange,
    loraRank,
    onLoraRankChange,
    loraAlpha,
    onLoraAlphaChange,
    loraDropout,
    onLoraDropoutChange,
    loraUseDora,
    onLoraUseDoraChange,
    isSnapflowSupported,
    snapflowEnabled,
    onSnapflowEnabledChange,
    snapflowDistillEpochs,
    onSnapflowDistillEpochsChange,
}: TrainingParametersProps) => (
    <Flex direction='column' gap='size-250' width='100%'>
        <h3 className={classes.sectionHeading}>Training settings</h3>
        <div className={classes.batchSizeRow}>
            <Slider
                label='Batch Size'
                value={batchSizeToExponent(batchSize)}
                onChange={(exponent) => onBatchSizeChange(exponentToBatchSize(exponent))}
                getValueLabel={(exponent) => `${exponentToBatchSize(exponent)}`}
                minValue={MIN_BATCH_SIZE_EXPONENT}
                maxValue={MAX_BATCH_SIZE_EXPONENT}
                step={1}
                flex
                isFilled
                isDisabled={autoScaleBatchSize}
                contextualHelp={
                    <ContextualHelp variant='info' aria-label='Batch size help'>
                        <Heading>Batch size</Heading>
                        <Content>
                            <Text>
                                {help['batch_size'] ?? (
                                    <>
                                        Number of samples processed in each training step. Larger batches use the device
                                        more efficiently and give smoother gradient updates, but need more memory and a
                                        much larger batch may need a higher learning rate to train as well.
                                    </>
                                )}
                            </Text>
                        </Content>
                    </ContextualHelp>
                }
            />
            <Flex direction='row' gap='size-100' alignItems='center'>
                <Switch
                    isEmphasized
                    isSelected={autoScaleBatchSize}
                    onChange={onAutoScaleBatchSizeChange}
                    isDisabled={isAutoScaleBatchDisabled}
                >
                    Auto
                </Switch>
                <ContextualHelp variant='info'>
                    <Heading>Auto scale batch size</Heading>
                    <Content>
                        <Text>
                            {help['auto_scale_batch_size'] ?? (
                                <>
                                    Automatically finds the largest batch size that fits in GPU memory before training
                                    starts, so the batch size slider is ignored. On XPU auto batch size is disabled.
                                </>
                            )}
                        </Text>
                    </Content>
                </ContextualHelp>
            </Flex>
        </div>
        <div className={classes.parameterGrid}>
            <NumberField
                label='Max Epochs'
                description={
                    trainingSteps === undefined
                        ? undefined
                        : autoScaleBatchSize
                          ? 'Training steps: set when training starts (Auto batch size)'
                          : `Estimated training steps: ${trainingSteps.toLocaleString()}`
                }
                value={maxEpochs}
                onChange={onMaxEpochsChange}
                minValue={1}
                maxValue={1000}
                step={1}
                width='100%'
                contextualHelp={
                    <ContextualHelp variant='info'>
                        <Heading>Max epochs</Heading>
                        <Content>
                            <Text>
                                {help['max_epochs'] ?? (
                                    <>
                                        Total number of training epochs. Training will stop after this many full passes
                                        through the dataset. We recommend training for 5 to 10 epochs.
                                    </>
                                )}
                            </Text>
                        </Content>
                    </ContextualHelp>
                }
            />
            <Picker
                width='100%'
                label='Data Workers'
                selectedKey={numWorkers}
                onSelectionChange={onNumWorkersChange}
                contextualHelp={
                    <ContextualHelp variant='info'>
                        <Heading>Data workers</Heading>
                        <Content>
                            <Text>
                                {help['num_workers'] ?? (
                                    <>
                                        Number of parallel processes for loading training data. Auto selects a value
                                        based on available CPU cores. More workers can speed up training but use more
                                        memory.
                                    </>
                                )}
                            </Text>
                        </Content>
                    </ContextualHelp>
                }
            >
                <Item key='auto'>Auto</Item>
                <Item key='0'>0 (main process)</Item>
                <Item key='1'>1</Item>
                <Item key='2'>2</Item>
                <Item key='4'>4</Item>
                <Item key='8'>8</Item>
                <Item key='16'>16</Item>
            </Picker>
            <Picker
                width='100%'
                label='Precision'
                description={
                    recommendedPrecision
                        ? `${PRECISION_LABELS[recommendedPrecision] ?? recommendedPrecision} recommended by ` +
                          `this policy's defaults`
                        : deviceType
                          ? `${
                                PRECISION_LABELS[RECOMMENDED_PRECISION[deviceType] ?? '32-true']
                            } recommended for ${deviceType.toUpperCase()}`
                          : undefined
                }
                selectedKey={precision}
                onSelectionChange={onPrecisionChange}
                contextualHelp={
                    <ContextualHelp variant='info'>
                        <Heading>Training precision</Heading>
                        <Content>
                            <Text>
                                {help['precision'] ?? (
                                    <>
                                        Controls numerical precision during training. BF16 Mixed uses half-precision
                                        where safe for faster training and lower memory usage. BF16 True runs entirely
                                        in BF16 for maximum speed. 32-bit uses full precision for maximum numerical
                                        stability.
                                    </>
                                )}
                            </Text>
                        </Content>
                    </ContextualHelp>
                }
            >
                <Item key='bf16-mixed'>BF16 Mixed</Item>
                <Item key='bf16-true'>BF16 True</Item>
                <Item key='32-true'>32-bit</Item>
            </Picker>
        </div>
        <section className={classes.trainingOptions} aria-label='Additional options'>
            <h3 className={classes.sectionHeading}>Additional options</h3>
            <Flex direction='row' gap='size-100' alignItems='center'>
                <Checkbox isEmphasized isSelected={compileModel} onChange={onCompileModelChange}>
                    Compile model
                </Checkbox>
                <ContextualHelp variant='info'>
                    <Heading>Compile model</Heading>
                    <Content>
                        <Text>
                            {help['compile_model'] ?? (
                                <>
                                    Enables torch.compile for all policies. Can significantly speed up training after an
                                    initial compilation warmup, but increases startup time.
                                </>
                            )}
                        </Text>
                    </Content>
                </ContextualHelp>
            </Flex>
            <Flex direction='row' gap='size-100' alignItems='center'>
                <Checkbox isEmphasized isSelected={augmentImages} onChange={onAugmentImagesChange}>
                    Augment images
                </Checkbox>
                <ContextualHelp variant='info'>
                    <Heading>Augment images</Heading>
                    <Content>
                        <Text>
                            {help['augment_images'] ?? (
                                <>
                                    Randomly varies brightness, contrast, saturation, hue, sharpness and small rotations
                                    on training images, so the policy is less tied to the exact lighting and camera
                                    placement it was recorded under. This could help when your dataset is small or was
                                    recorded in one fixed setup but the robot will run somewhere more varied. It does
                                    not always improve results and makes each epoch slightly slower. Validation images
                                    are left untouched.
                                </>
                            )}
                        </Text>
                    </Content>
                </ContextualHelp>
            </Flex>
            <Flex direction='column' gap='size-150' width='100%'>
                <Flex direction='row' gap='size-100' alignItems='center'>
                    <Checkbox
                        isEmphasized
                        isSelected={extraCheckpointsEnabled}
                        onChange={onExtraCheckpointsEnabledChange}
                    >
                        Save extra checkpoints
                    </Checkbox>
                    <ContextualHelp variant='info'>
                        <Heading>Save extra checkpoints</Heading>
                        <Content>
                            <Text>
                                Saves additional weight-only checkpoints during training alongside the final epoch. Each
                                checkpoint uses extra disk space and remote transfer time, and can be exported or run
                                directly from Model formats after training.
                            </Text>
                        </Content>
                    </ContextualHelp>
                </Flex>
                {extraCheckpointsEnabled && (
                    <Flex direction='column' gap='size-150' width='100%'>
                        <Flex direction='row' gap='size-200' alignItems='center' wrap>
                            <Text>At training progress:</Text>
                            {CHECKPOINT_PERCENTAGE_PRESETS.map((pct) => {
                                const isSelected = checkpointPercentages.includes(pct);
                                return (
                                    <Checkbox
                                        key={pct}
                                        isEmphasized
                                        isSelected={isSelected}
                                        onChange={(checked) => {
                                            const next = checked
                                                ? [...checkpointPercentages, pct].sort((a, b) => a - b)
                                                : checkpointPercentages.filter((value) => value !== pct);
                                            onCheckpointPercentagesChange(next);
                                        }}
                                    >
                                        {pct}%
                                    </Checkbox>
                                );
                            })}
                        </Flex>
                        <div className={classes.optionFields}>
                            <TextField
                                label='Specific epochs (optional)'
                                placeholder='e.g. 2, 4'
                                value={checkpointEpochsInput}
                                onChange={onCheckpointEpochsInputChange}
                                validationState={checkpointEpochsError ? 'invalid' : undefined}
                                errorMessage={checkpointEpochsError ?? undefined}
                                width='100%'
                            />
                            <TextField
                                label='Specific steps (optional)'
                                placeholder='e.g. 500, 1000'
                                value={checkpointStepsInput}
                                onChange={onCheckpointStepsInputChange}
                                validationState={checkpointStepsError ? 'invalid' : undefined}
                                errorMessage={checkpointStepsError ?? undefined}
                                width='100%'
                            />
                        </div>
                    </Flex>
                )}
            </Flex>
            {isLoraSupported && (
                <Flex direction='column' gap='size-150' width='100%'>
                    <Flex direction='row' gap='size-100' alignItems='center'>
                        <Checkbox isEmphasized isSelected={loraEnabled} onChange={onLoraEnabledChange}>
                            LoRA fine-tuning
                        </Checkbox>
                        <ContextualHelp variant='info'>
                            <Heading>LoRA fine-tuning</Heading>
                            <Content>
                                <Text>
                                    {help['lora'] ?? (
                                        <>
                                            Freezes the base model and trains small low-rank adapters instead of every
                                            parameter. Uses far less memory and trains faster, at the cost of some
                                            capacity versus full fine-tuning. The learning rate is automatically scaled
                                            up to suit adapter training.
                                        </>
                                    )}
                                </Text>
                            </Content>
                        </ContextualHelp>
                    </Flex>
                    {loraEnabled && (
                        <div className={classes.optionFields}>
                            <NumberField
                                label='LoRA rank'
                                value={loraRank}
                                onChange={onLoraRankChange}
                                minValue={8}
                                maxValue={256}
                                step={8}
                                width='100%'
                                contextualHelp={
                                    <ContextualHelp variant='info'>
                                        <Heading>LoRA rank</Heading>
                                        <Content>
                                            <Text>
                                                {help['lora.rank'] ?? (
                                                    <>
                                                        Dimension of the low-rank decomposition. Higher rank means more
                                                        trainable parameters and closer to full fine-tuning. 16 is
                                                        lighter, 32 is a reasonable default, 64 gives more capacity for
                                                        larger datasets.
                                                    </>
                                                )}
                                            </Text>
                                        </Content>
                                    </ContextualHelp>
                                }
                            />
                            <NumberField
                                label='LoRA alpha'
                                value={loraAlpha ?? undefined}
                                onChange={onLoraAlphaChange}
                                minValue={1}
                                width='100%'
                                contextualHelp={
                                    <ContextualHelp variant='info'>
                                        <Heading>LoRA alpha</Heading>
                                        <Content>
                                            <Text>
                                                {help['lora.alpha'] ?? (
                                                    <>
                                                        Scaling numerator (scaling = alpha / rank). Leave empty to
                                                        default to the rank (scaling = 1.0). Increase for a stronger
                                                        adaptation signal.
                                                    </>
                                                )}
                                            </Text>
                                        </Content>
                                    </ContextualHelp>
                                }
                            />
                            <NumberField
                                label='LoRA dropout'
                                value={loraDropout}
                                onChange={onLoraDropoutChange}
                                minValue={0}
                                maxValue={0.99}
                                step={0.01}
                                width='100%'
                                contextualHelp={
                                    <ContextualHelp variant='info'>
                                        <Heading>LoRA dropout</Heading>
                                        <Content>
                                            <Text>
                                                {help['lora.dropout'] ??
                                                    'Dropout probability applied to LoRA adapter inputs.'}
                                            </Text>
                                        </Content>
                                    </ContextualHelp>
                                }
                            />
                            <Flex direction='row' gap='size-100' alignItems='center'>
                                <Checkbox isEmphasized isSelected={loraUseDora} onChange={onLoraUseDoraChange}>
                                    Use DoRA
                                </Checkbox>
                                <ContextualHelp variant='info'>
                                    <Heading>Use DoRA</Heading>
                                    <Content>
                                        <Text>
                                            {help['lora.use_dora'] ?? (
                                                <>
                                                    Weight-Decomposed Low-Rank Adaptation: learns a per-column magnitude
                                                    vector on top of the LoRA update. Typically improves quality at low
                                                    ranks at the cost of slightly more compute/memory.
                                                </>
                                            )}
                                        </Text>
                                    </Content>
                                </ContextualHelp>
                            </Flex>
                        </div>
                    )}
                </Flex>
            )}
            {isSnapflowSupported && (
                <Flex direction='column' gap='size-150' width='100%'>
                    <Flex direction='row' gap='size-100' alignItems='center'>
                        {/* A single-epoch run has no epoch left over to train the policy that gets distilled. */}
                        <Checkbox
                            isEmphasized
                            isSelected={snapflowEnabled}
                            onChange={onSnapflowEnabledChange}
                            isDisabled={maxEpochs < MIN_EPOCHS_FOR_SNAPFLOW}
                        >
                            SnapFlow distillation
                        </Checkbox>
                        <ContextualHelp variant='info'>
                            <Heading>SnapFlow distillation</Heading>
                            <Content>
                                <Text>
                                    {help['snapflow'] ?? (
                                        <>
                                            Trains normally for the full max epochs, then spends additional epochs
                                            distilling the policy so it generates an action chunk in a single denoising
                                            step instead of ten. The exported model is the distilled one, which runs
                                            several times faster on the robot at comparable task success.
                                        </>
                                    )}
                                </Text>
                            </Content>
                        </ContextualHelp>
                    </Flex>
                    {snapflowEnabled && (
                        <div className={classes.optionFields}>
                            <NumberField
                                label='Distillation epochs'
                                maxWidth='size-2400'
                                value={snapflowDistillEpochs}
                                onChange={onSnapflowDistillEpochsChange}
                                minValue={1}
                                maxValue={10_000}
                                step={1}
                                width='100%'
                                isDisabled={!snapflowEnabled || maxEpochs < MIN_EPOCHS_FOR_SNAPFLOW}
                                contextualHelp={
                                    <ContextualHelp variant='info'>
                                        <Heading>Distillation epochs</Heading>
                                        <Content>
                                            <Text>
                                                {help['snapflow.distill_epochs'] ??
                                                    'How many additional epochs to perform distilling after normal ' +
                                                        'finetuning. We recommend 2-5 epochs.'}
                                            </Text>
                                        </Content>
                                    </ContextualHelp>
                                }
                            />
                        </div>
                    )}
                </Flex>
            )}
        </section>
    </Flex>
);
