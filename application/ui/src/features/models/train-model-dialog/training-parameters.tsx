import { Flex, TextField } from '@geti-ui/ui';

import { ImageAugmentationOptions } from './image-augmentation-options';
import { LoraOptions } from './lora-options';
import { PerformanceOptions } from './performance-options';
import { SnapflowOptions } from './snapflow-options';
import { TrainingScheduleSection } from './training-schedule-section';
import { TrainingConfig } from './use-training-config';

import classes from './train-model-dialog.module.css';

export { MIN_EPOCHS_FOR_SNAPFLOW } from './training-config';
export type { TrainingLimitUnit } from './training-config';
export { PRECISION_LABELS, RECOMMENDED_PRECISION } from './performance-options';
export {
    batchSizeToExponent,
    exponentToBatchSize,
    MAX_BATCH_SIZE_EXPONENT,
    MIN_BATCH_SIZE_EXPONENT,
} from './training-schedule-section';

interface TrainingParametersProps {
    name: string;
    onNameChange: (name: string) => void;
    config: TrainingConfig;
}

export const TrainingParameters = ({ name, onNameChange, config }: TrainingParametersProps) => {
    const { state, dispatch, help } = config;

    return (
        <Flex direction='column' gap='size-200' width='100%'>
            <TextField label='Name' value={name} onChange={onNameChange} isRequired width='100%' />

            <TrainingScheduleSection config={config} />

            <section className={classes.trainingOptions} aria-label='Training options'>
                <ImageAugmentationOptions
                    isSelected={state.augmentImages}
                    onChange={(value) => dispatch({ type: 'setAugmentImages', value })}
                    helpText={help['augment_images']}
                />
                <LoraOptions config={config} />
                <SnapflowOptions config={config} />
                <PerformanceOptions config={config} />
            </section>
        </Flex>
    );
};
