import { useParams, useSearchParams } from 'react-router';

import { defaultBackend } from '../backend-selection/backend-selection';

export const useInferenceParams = () => {
    const { project_id, model_id, backend } = useParams();
    const [searchParams] = useSearchParams();
    const variant = searchParams.get('variant') ?? 'original';
    if (variant !== 'original' && variant !== 'int8') throw new Error('Unknown model format');

    if (project_id === undefined) {
        throw new Error('Unknown project_id parameter');
    }

    if (model_id === undefined) {
        throw new Error('Unknown model_id parameter');
    }

    return {
        project_id,
        model_id,
        backend: backend ?? defaultBackend,
        device: searchParams.get('device') ?? undefined,
        variant,
        checkpoint_id: searchParams.get('checkpoint_id') ?? undefined,
    } as const;
};
