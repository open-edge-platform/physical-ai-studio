import { useState } from 'react';

import { ActionButton, Flex, Icon, TextField } from '@geti-ui/ui';
import { Close } from '@geti-ui/ui/icons';
import { useQueryClient } from '@tanstack/react-query';

import { SchemaHuggingFaceSettings, SchemaSettingsUpdate } from '../../../api/openapi-spec';
import { SettingsSection } from './settings-section';
import { useSettingsPatch } from './use-settings-patch';

type HuggingFaceSettingsFormProps = { huggingface: SchemaHuggingFaceSettings };

export const HuggingFaceSettingsForm = ({ huggingface }: HuggingFaceSettingsFormProps) => {
    const queryClient = useQueryClient();
    const patchMutation = useSettingsPatch();
    const [token, setToken] = useState('');
    const [saved, setSaved] = useState(false);
    const isSet = huggingface.hf_token != null;

    const clearPolicyAccess = () => {
        queryClient.removeQueries({
            queryKey: ['get', '/api/policies/{policy}/training-backend/{backend}/huggingface-access'],
        });
    };

    const save = () => {
        const body: SchemaSettingsUpdate = {
            huggingface: { hf_token: token },
        };
        patchMutation.mutate(
            { body },
            {
                onSuccess: () => {
                    setToken('');
                    setSaved(true);
                    clearPolicyAccess();
                },
            }
        );
    };

    const clear = () => {
        patchMutation.mutate(
            { body: { huggingface: { hf_token: null } } },
            {
                onSuccess: () => {
                    setSaved(true);
                    clearPolicyAccess();
                },
            }
        );
    };

    const description =
        'Token used to authenticate downloads of pretrained training assets. Sent with every job - ' +
        'local and remote training (including managed SSH trainers). Studio sends it with each job; ' +
        'managed trainer containers do not receive an HF_TOKEN environment variable. ' +
        'For cloud-based remote training, the token may be exposed in logs depending on ' +
        'your cloud provider settings. ' +
        'We recommend using short-lived tokens scoped to the access required for training.';

    return (
        <SettingsSection
            title='Hugging Face'
            description={description}
            isDirty={!isSet && token !== ''}
            isPending={patchMutation.isPending}
            saved={saved}
            error={patchMutation.error}
            onSave={save}
        >
            {isSet ? (
                <Flex alignItems='end' gap='size-100'>
                    <TextField
                        label='Hugging Face token'
                        value={'hf_**********************************'}
                        isDisabled
                        width='100%'
                    />
                    <ActionButton
                        aria-label='Clear Hugging Face token'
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
                    label='Hugging Face token'
                    type='password'
                    value={token}
                    onChange={setToken}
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
