import { MouseEvent, useId, useState } from 'react';

import { Checkbox, Content, ContextualHelp, Flex, Heading, Text } from '@geti-ui/ui';
import { ChevronRight } from '@geti-ui/ui/icons';

import classes from './train-model-dialog.module.css';

// Keep in sync with DefaultImageAugmentations in library/src/physicalai/transforms/image_transforms.py.
const DEFAULT_TRANSFORMS = [
    { name: 'Brightness', range: '0.8×–1.2×' },
    { name: 'Contrast', range: '0.8×–1.2×' },
    { name: 'Saturation', range: '0.5×–1.5×' },
    { name: 'Hue', range: '±5%' },
    { name: 'Sharpness', range: '0.5×–1.5×' },
    { name: 'Rotation & shift', range: '±5°, ±5%' },
] as const;

interface ImageAugmentationOptionsProps {
    isSelected: boolean;
    onChange: (value: boolean) => void;
}

export const ImageAugmentationOptions = ({ isSelected, onChange }: ImageAugmentationOptionsProps) => {
    const [isExpanded, setIsExpanded] = useState(false);
    const panelId = useId();

    const handleHeaderClick = (event: MouseEvent<HTMLDivElement>) => {
        const target = event.target as HTMLElement;
        if (target.closest('label, input, button')) {
            return;
        }
        setIsExpanded((expanded) => !expanded);
    };

    return (
        <div className={classes.augmentationCard}>
            <div className={classes.augmentationHeader} onClick={handleHeaderClick}>
                <Flex direction='row' gap='size-100' alignItems='center'>
                    <button
                        type='button'
                        className={classes.augmentationChevronButton}
                        aria-label='Image augmentation details'
                        aria-expanded={isExpanded}
                        aria-controls={isExpanded ? panelId : undefined}
                        onClick={() => setIsExpanded((expanded) => !expanded)}
                    >
                        <span
                            className={classes.augmentationChevron}
                            data-expanded={isExpanded || undefined}
                            aria-hidden='true'
                        >
                            <ChevronRight />
                        </span>
                    </button>
                    <Checkbox isEmphasized isSelected={isSelected} onChange={onChange}>
                        <span className={classes.augmentationTitle}>Augment images</span>
                    </Checkbox>
                </Flex>
                <Flex direction='row' gap='size-100' alignItems='center'>
                    {isSelected && <span className={classes.augmentationSummary}>3 of 6 per image</span>}
                    <ContextualHelp variant='info' aria-label='Image augmentation help'>
                        <Heading>Augment images</Heading>
                        <Content>
                            <Text>
                                Varies training images so the policy can adapt to changes in lighting and camera
                                placement. This can help with small datasets or recordings from a fixed setup, but can
                                make training slightly slower. Validation images are unchanged.
                            </Text>
                        </Content>
                    </ContextualHelp>
                </Flex>
            </div>
            {isExpanded && (
                <div id={panelId} className={classes.augmentationPanel}>
                    <p className={classes.augmentationDescription}>
                        {isSelected
                            ? 'Training randomly applies 3 of these 6 transforms to each image.'
                            : 'When enabled, training randomly applies 3 of these 6 transforms to each image.'}
                    </p>
                    <ul aria-label='Image transforms' className={classes.augmentationGrid}>
                        {DEFAULT_TRANSFORMS.map(({ name, range }) => (
                            <li key={name} className={classes.augmentationItem}>
                                <span className={classes.augmentationItemName}>{name}</span>
                                <span className={classes.augmentationItemRange}>{range}</span>
                            </li>
                        ))}
                    </ul>
                </div>
            )}
        </div>
    );
};
