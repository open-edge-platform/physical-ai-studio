import { ReactNode } from 'react';

import { OptionToggle } from './option-toggle';

import classes from './train-model-dialog.module.css';

// Keep in sync with DefaultImageAugmentations in library/src/physicalai/transforms/image_transforms.py.
const TRANSFORMS_PER_IMAGE = 3;
const DEFAULT_TRANSFORMS = [
    { name: 'Brightness', range: '0.8×–1.2×' },
    { name: 'Contrast', range: '0.8×–1.2×' },
    { name: 'Saturation', range: '0.5×–1.5×' },
    { name: 'Hue', range: '±5%' },
    { name: 'Sharpness', range: '0.5×–1.5×' },
    { name: 'Rotation & shift', range: '±5°, ±5%' },
];

interface ImageAugmentationOptionsProps {
    isSelected: boolean;
    onChange: (value: boolean) => void;
    helpText?: ReactNode;
}

export const ImageAugmentationOptions = ({ isSelected, onChange, helpText }: ImageAugmentationOptionsProps) => {
    return (
        <OptionToggle
            label='Augment images'
            isSelected={isSelected}
            onChange={onChange}
            summary={isSelected ? `${TRANSFORMS_PER_IMAGE} of ${DEFAULT_TRANSFORMS.length} per image` : undefined}
            bodyClassName={classes.optionCardStack}
            helpText={
                helpText ?? (
                    <>
                        Varies training images so the policy can adapt to changes in lighting and camera placement. This
                        can help with small datasets or recordings from a fixed setup, but can make training slightly
                        slower. Validation images are unchanged.
                    </>
                )
            }
        >
            <p className={classes.augmentationDescription}>
                Training randomly applies {TRANSFORMS_PER_IMAGE} of these {DEFAULT_TRANSFORMS.length} transforms to each
                image.
            </p>
            <ul aria-label='Image transforms' className={classes.augmentationGrid}>
                {DEFAULT_TRANSFORMS.map(({ name, range }) => (
                    <li key={name} className={classes.augmentationItem}>
                        <span className={classes.augmentationItemName}>{name}</span>
                        <span className={classes.augmentationItemRange}>{range}</span>
                    </li>
                ))}
            </ul>
        </OptionToggle>
    );
};
