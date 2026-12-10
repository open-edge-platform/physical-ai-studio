import { Flex, TextField } from '@geti-ui/ui';

import { LoraOptions } from './lora-options';
import { OptionToggle } from './option-toggle';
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
                <OptionToggle
                    asCard
                    label='Augment images'
                    isSelected={state.augmentImages}
                    onChange={(value) => dispatch({ type: 'setAugmentImages', value })}
                    helpText={
                        help['augment_images'] ?? (
                            <>
                                Randomly varies brightness, contrast, saturation, hue, sharpness and small rotations on
                                training images, so the policy is less tied to the exact lighting and camera placement
                                it was recorded under. This could help when your dataset is small or was recorded in one
                                fixed setup but the robot will run somewhere more varied. It does not always improve
                                results and makes each epoch slightly slower. Validation images are left untouched.
                            </>
                        )
                    }
                />
                <LoraOptions config={config} />
                <SnapflowOptions config={config} />
                <PerformanceOptions config={config} />
            </section>
        </Flex>
    );
};
