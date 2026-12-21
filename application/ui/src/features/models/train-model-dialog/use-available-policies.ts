import { $api } from '../../../api/client';

export const useAvailablePolicies = (remoteTrainerId?: string) => {
    const {
        data: availablePolicies = [],
        isLoading: isLoadingPolicies,
        isError: policiesUnavailable,
    } = $api.useQuery(
        'get',
        '/api/policies/available',
        { params: { query: { remote_trainer_id: remoteTrainerId } } },
        { staleTime: remoteTrainerId ? 0 : undefined }
    );

    return {
        availablePolicies,
        isLoadingPolicies,
        policiesUnavailable,
    };
};
