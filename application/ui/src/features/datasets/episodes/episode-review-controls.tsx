import { useState } from 'react';

import { Button, Flex, RangeSlider, Text, toast } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { getApiErrorMessage } from '../../../api/errors';
import { SchemaEpisodeReview, SchemaKeptFrameRange } from '../../../api/openapi-spec';
import { useEpisodeViewer } from './episode-viewer-provider.component';
import { getReviewQueryKey } from './use-episode-review';

interface EpisodeReviewControlsProps {
    datasetId: string;
    review: SchemaEpisodeReview;
    onReviewNext?: () => void;
}

export const EpisodeReviewControls = ({ datasetId, review, onReviewNext }: EpisodeReviewControlsProps) => {
    const { episode, player } = useEpisodeViewer();
    const [draft, setDraft] = useState<SchemaKeptFrameRange | null>(null);
    const original = { start: 0, end: episode.length };
    const range = draft ?? review.kept_range ?? (review.reviewed ? null : review.suggested_range) ?? original;
    const reviewKey = getReviewQueryKey(datasetId);
    const updateReview = $api.useMutation('put', '/api/dataset/{dataset_id}/episodes/{episode_index}/review', {
        meta: { invalidates: [reviewKey], awaits: [reviewKey] },
    });

    const save = async (kept_range: SchemaKeptFrameRange | null) => {
        try {
            await updateReview.mutateAsync({
                params: { path: { dataset_id: datasetId, episode_index: episode.episode_index } },
                body: { kept_range },
            });
            setDraft(null);
        } catch (error) {
            toast.negative(getApiErrorMessage(error) ?? 'Could not save the episode review.');
        }
    };

    const changeRange = (next: SchemaKeptFrameRange) => {
        if (next.start >= next.end) return;
        player.seek((next.start !== range.start ? next.start : next.end - 1) / episode.fps);
        setDraft(next);
    };

    return (
        <Flex direction='column' gap='size-50' margin='size-100'>
            {review.reviewed && <Text>Reviewed</Text>}
            {review.reasons.map((reason) => (
                <Text key={`${reason.frame}:${reason.message}`}>
                    Frame {reason.frame}: {reason.message}
                </Text>
            ))}
            <RangeSlider
                label='Trim boundaries (frames)'
                value={range}
                minValue={0}
                maxValue={episode.length}
                width='100%'
                isDisabled={updateReview.isPending || episode.length === 0}
                onChange={changeRange}
            />
            <Flex gap='size-100' wrap='wrap'>
                <Button
                    variant='secondary'
                    isDisabled={episode.length === 0}
                    onPress={() => player.preview(range.start / episode.fps, range.end / episode.fps)}
                >
                    Preview
                </Button>
                <Button
                    variant='accent'
                    isDisabled={updateReview.isPending || (range.start === 0 && range.end === episode.length)}
                    onPress={() => void save(range)}
                >
                    Apply trim
                </Button>
                <Button variant='secondary' isDisabled={updateReview.isPending} onPress={() => void save(null)}>
                    {review.kept_range ? 'Undo trim' : 'Keep original'}
                </Button>
                <Button variant='secondary' isDisabled={!onReviewNext || updateReview.isPending} onPress={onReviewNext}>
                    Review next
                </Button>
            </Flex>
        </Flex>
    );
};
