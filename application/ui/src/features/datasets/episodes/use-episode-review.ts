import { useEffect, useRef } from 'react';

import { $api } from '../../../api/client';
import type { SchemaEpisodeReview } from '../../../api/openapi-spec';
import { getQueryKey } from '../../../query-client/query-client.interface';

const reviewPath = '/api/dataset/{dataset_id}/review';

export const getReviewQueryKey = (dataset_id: string) =>
    getQueryKey(['get', reviewPath, { params: { path: { dataset_id } } }]);

export const useEpisodeReviews = (dataset_id: string, episodeCount: number) => {
    const reviews = $api.useQuery(
        'get',
        reviewPath,
        { params: { path: { dataset_id } } },
        {
            enabled: episodeCount > 0,
            refetchOnMount: 'always',
        }
    );
    const { refetch } = reviews;
    const previousCount = useRef(episodeCount);
    useEffect(() => {
        // Finalization can append an episode after the viewer has already loaded its reviews.
        if (previousCount.current !== episodeCount && episodeCount > 0) void refetch();
        previousCount.current = episodeCount;
    }, [episodeCount, refetch]);
    return reviews;
};

export const needsReview = (review: SchemaEpisodeReview | undefined) =>
    review !== undefined && !review.reviewed && review.reasons.length > 0;
