import { MouseEvent, ReactNode } from 'react';

import { Checkbox, Flex, Text } from '@geti-ui/ui';
import { ChevronRight } from '@geti-ui/ui/icons';

import { FieldHelp } from './field-help';

import classes from './train-model-dialog.module.css';

interface OptionToggleProps {
    label: string;
    helpTitle?: string;
    helpText: ReactNode;
    isSelected: boolean;
    isDisabled?: boolean;
    disabledReason?: string;
    summary?: string;
    asCard?: boolean;
    bodyClassName?: string;
    onChange: (value: boolean) => void;
    children?: ReactNode;
}

export const OptionToggle = ({
    label,
    helpTitle = label,
    helpText,
    isSelected,
    isDisabled = false,
    disabledReason,
    summary,
    asCard = false,
    bodyClassName = classes.optionCardBody,
    onChange,
    children,
}: OptionToggleProps) => {
    const isExpandable = children !== undefined;
    const renderAsCard = asCard || isExpandable;

    if (!renderAsCard) {
        return (
            <Flex direction='column' gap='size-75' width='100%'>
                <Flex direction='row' gap='size-100' alignItems='center'>
                    <Checkbox isEmphasized isSelected={isSelected} isDisabled={isDisabled} onChange={onChange}>
                        {label}
                    </Checkbox>
                    <FieldHelp title={helpTitle}>{helpText}</FieldHelp>
                </Flex>
                {isDisabled && disabledReason !== undefined && (
                    <Text UNSAFE_className={classes.optionHint}>{disabledReason}</Text>
                )}
            </Flex>
        );
    }

    const statusText = isDisabled && disabledReason !== undefined ? disabledReason : summary;

    const handleHeaderClick = (event: MouseEvent<HTMLDivElement>) => {
        if (isDisabled) {
            return;
        }
        const target = event.target as HTMLElement;
        if (target.closest('label, input, button')) {
            return;
        }
        onChange(!isSelected);
    };

    return (
        <div className={classes.optionCard}>
            <div
                className={classes.optionCardHeader}
                data-disabled={isDisabled || undefined}
                onClick={handleHeaderClick}
            >
                <Flex direction='row' gap='size-100' alignItems='center'>
                    {isExpandable && (
                        <span
                            className={classes.optionCardChevron}
                            data-expanded={isSelected || undefined}
                            aria-hidden='true'
                        >
                            <ChevronRight />
                        </span>
                    )}
                    <Checkbox isEmphasized isSelected={isSelected} isDisabled={isDisabled} onChange={onChange}>
                        <span className={classes.optionCardTitle}>{label}</span>
                    </Checkbox>
                </Flex>
                <Flex direction='row' gap='size-100' alignItems='center'>
                    {statusText !== undefined && <span className={classes.advancedSummary}>{statusText}</span>}
                    <FieldHelp title={helpTitle}>{helpText}</FieldHelp>
                </Flex>
            </div>
            {isExpandable && isSelected && <div className={bodyClassName}>{children}</div>}
        </div>
    );
};
