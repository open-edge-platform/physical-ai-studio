import { Flex, Link as SpectrumLink } from '@geti-ui/ui';
import { Link } from 'react-router';

import { $api } from '../../../api/client';
import { SchemaRemoteTrainerConnectionMode } from '../../../api/openapi-spec';
import { paths } from '../../../paths';
import { InlineAlert } from '../../robots/setup-wizard/shared/inline-alert';

export type PolicyAccessBackend = SchemaRemoteTrainerConnectionMode | 'local';
type PolicyAccessAlertProps = { policy: string; backend: PolicyAccessBackend };

export const PolicyAccessAlert = ({ policy, backend }: PolicyAccessAlertProps) => {
    const {
        data: policyAccess,
        isError: policyAccessCheckFailed,
        isLoading: isCheckingPolicyAccess,
    } = $api.useQuery('get', '/api/policies/{policy}/training-backend/{backend}/huggingface-access', {
        params: { path: { policy, backend } },
    });

    const failedRequirements =
        policyAccess?.requirements.filter(({ status }) => status === 'denied' || status === 'missing_token') ?? [];
    const blocksTraining = failedRequirements.some(({ required }) => required);

    if (failedRequirements.length > 0) {
        return (
            <InlineAlert variant={blocksTraining ? 'error' : 'warning'}>
                <Flex direction='column' gap='size-100'>
                    <span>
                        {failedRequirements.some((requirement) => requirement.status === 'missing_token')
                            ? 'This policy downloads pretrained assets from Hugging Face, but no token is configured.'
                            : 'Your Hugging Face token does not have access to this policy.'}
                    </span>
                    {failedRequirements.map((requirement) => (
                        <SpectrumLink
                            key={requirement.repository}
                            href={requirement.access_url}
                            target='_blank'
                            rel='noopener noreferrer'
                        >
                            Request access to {requirement.repository}
                        </SpectrumLink>
                    ))}
                    <Link to={paths.settings.index.pattern}>Open Settings</Link>
                </Flex>
            </InlineAlert>
        );
    }

    if (policyAccess?.requirements.some(({ status }) => status === 'unverified')) {
        return (
            <InlineAlert variant='warning'>
                Modal uses the deployed function&apos;s HF_TOKEN secret, which Studio cannot verify.
            </InlineAlert>
        );
    }

    const unavailable = policyAccess?.requirements.some((requirement) => requirement.status === 'unavailable');
    if (unavailable || (policyAccessCheckFailed && !isCheckingPolicyAccess)) {
        return (
            <InlineAlert variant='warning'>
                We couldn&apos;t verify Hugging Face access. Check your network connection and try again.
            </InlineAlert>
        );
    }

    return null;
};
