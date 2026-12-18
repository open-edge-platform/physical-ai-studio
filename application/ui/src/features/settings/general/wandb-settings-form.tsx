import { useState } from 'react';

import { ActionButton, Flex, Icon, TextField } from '@geti-ui/ui';
import { Close } from '@geti-ui/ui/icons';

import { SchemaSettingsUpdate, SchemaWeightsAndBiasesSettings } from '../../../api/openapi-spec';
import { SettingsSection } from './settings-section';
import { useSettingsPatch } from './use-settings-patch';

type WandbSettingsFormProps = { wandb: SchemaWeightsAndBiasesSettings };

export const WandbSettingsForm = ({ wandb }: WandbSettingsFormProps) => {
    const patchMutation = useSettingsPatch();
    const [apiKey, setApiKey] = useState('');
    const [saved, setSaved] = useState(false);
    const isSet = wandb.api_key != null;
    const isDirty = !isSet && apiKey.trim() !== '';

    const save = () => {
        if (!isDirty || patchMutation.isPending) return;

        const body: SchemaSettingsUpdate = {
            wandb: { api_key: apiKey.trim() },
        };
        patchMutation.mutate(
            { body },
            {
                onSuccess: () => {
                    setApiKey('');
                    setSaved(true);
                },
            }
        );
    };

    const clear = () => {
        patchMutation.mutate(
            { body: { wandb: { api_key: null } } },
            {
                onSuccess: () => {
                    setSaved(true);
                },
            }
        );
    };

    const description =
        'API key used to log training runs to Weights & Biases. Stored in plaintext in the backend ' +
        'settings.json file and sent with every training job (local and remote). ' +
        'For AWS Batch jobs, the key is passed in plaintext container environment overrides and may be ' +
        'visible to anyone with read access to Batch jobs or in CloudTrail logs. ' +
        'When unset, remote targets do not receive a key from Studio; local runs still fall back to ' +
        'WANDB_API_KEY in the backend environment if set.';

    return (
        <SettingsSection
            title='Weights & Biases'
            description={description}
            isDirty={isDirty}
            isPending={patchMutation.isPending}
            saved={saved}
            error={patchMutation.error}
            onSave={save}
        >
            {isSet ? (
                <Flex alignItems='end' gap='size-100'>
                    <TextField
                        label='Weights & Biases API key'
                        value={'wandb_********************************'}
                        isDisabled
                        width='100%'
                    />
                    <ActionButton
                        aria-label='Clear Weights & Biases API key'
                        isQuiet
                        onPress={clear}
                        isDisabled={patchMutation.isPending}
                    >
                        <Icon>
                            <Close />
                        </Icon>
                        <span
                            style={{
                                paddingLeft: 'var(--spectrum-global-dimension-size-100)',
                                paddingRight: 'var(--spectrum-global-dimension-size-200)',
                            }}
                        >
                            Clear
                        </span>
                    </ActionButton>
                </Flex>
            ) : (
                <TextField
                    label='Weights & Biases API key'
                    type='password'
                    value={apiKey}
                    onChange={setApiKey}
                    onKeyDown={(event) => {
                        if (event.key === 'Enter') {
                            event.preventDefault();
                            save();
                        }
                    }}
                    width='100%'
                />
            )}
        </SettingsSection>
    );
};
