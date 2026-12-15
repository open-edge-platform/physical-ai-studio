// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { Checkbox, Content, ContextualHelp, Flex, Heading, Text, TextField } from '@geti-ui/ui';

import { CHECKPOINT_PERCENTAGE_PRESETS, type ExtraCheckpointForm } from './extra-checkpoints';

import classes from './train-model-dialog.module.css';

export interface ExtraCheckpointFieldsProps {
    value: ExtraCheckpointForm;
    onChange: (value: ExtraCheckpointForm) => void;
    errors: { epochs: string | null; steps: string | null };
}

export const ExtraCheckpointFields = ({ value, onChange, errors }: ExtraCheckpointFieldsProps) => (
    <Flex direction='column' gap='size-150' width='100%'>
        <Flex direction='row' gap='size-100' alignItems='center'>
            <Checkbox isEmphasized isSelected={value.enabled} onChange={(enabled) => onChange({ ...value, enabled })}>
                Save extra checkpoints
            </Checkbox>
            <ContextualHelp variant='info'>
                <Heading>Save extra checkpoints</Heading>
                <Content>
                    <Text>
                        Save intermediate weights alongside the final checkpoint. Each checkpoint uses extra disk space
                        and remote transfer time. Export or run it from Model formats after training.
                    </Text>
                </Content>
            </ContextualHelp>
        </Flex>
        {value.enabled && (
            <>
                <Flex direction='row' gap='size-200' alignItems='center' wrap>
                    <Text>At training progress:</Text>
                    {CHECKPOINT_PERCENTAGE_PRESETS.map((pct) => (
                        <Checkbox
                            key={pct}
                            isEmphasized
                            isSelected={value.percentages.includes(pct)}
                            onChange={(checked) => {
                                const percentages = checked
                                    ? [...value.percentages, pct].sort((a, b) => a - b)
                                    : value.percentages.filter((item) => item !== pct);
                                onChange({ ...value, percentages });
                            }}
                        >
                            {pct}%
                        </Checkbox>
                    ))}
                </Flex>
                <div className={classes.optionFields}>
                    {(['epochs', 'steps'] as const).map((field) => (
                        <TextField
                            key={field}
                            label={`Specific ${field} (optional)`}
                            placeholder={field === 'epochs' ? 'e.g. 2, 4' : 'e.g. 500, 1000'}
                            value={value[field]}
                            onChange={(input) => onChange({ ...value, [field]: input })}
                            validationState={errors[field] ? 'invalid' : undefined}
                            errorMessage={errors[field] ?? undefined}
                            width='100%'
                        />
                    ))}
                </div>
            </>
        )}
    </Flex>
);
