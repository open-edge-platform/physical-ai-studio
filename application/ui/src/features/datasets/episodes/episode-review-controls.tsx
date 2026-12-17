import { useRef, useState } from 'react';

import { ActionButton, AlertDialog, Button, DialogTrigger, Flex, RangeSlider, Text, toast } from '@geti-ui/ui';

import { $api } from '../../../api/client';
import { getApiErrorMessage } from '../../../api/errors';
import { SchemaEpisodeReview, SchemaKeptFrameRange } from '../../../api/openapi-spec';
import { useDataset } from '../../../routes/datasets/dataset-provider';
import { useEpisodeViewer } from './episode-viewer-provider.component';
import { getReviewQueryKey } from './use-episode-review';
import { useDeleteEpisodeQuery } from './use-episodes';

interface EpisodeReviewControlsProps {
    datasetId: string;
    review: SchemaEpisodeReview;
    onReviewNext?: () => void;
}

export const EpisodeReviewControls = ({ datasetId, review, onReviewNext }: EpisodeReviewControlsProps) => {
    const { episode, player } = useEpisodeViewer();
    const { setSelectedEpisodes } = useDataset();
    const hasFindings = review.reasons.length > 0 || review.kept_range !== null;
    const [expanded, setExpanded] = useState(hasFindings);
    const [draft, setDraft] = useState<SchemaKeptFrameRange | null>(null);
    const original = { start: 0, end: episode.length };
    const range = draft ?? review.kept_range ?? (review.reviewed ? null : review.suggested_range) ?? original;
    const isSavedTrim =
        review.kept_range !== null && range.start === review.kept_range.start && range.end === review.kept_range.end;
    const isSuggestion =
        draft === null && review.kept_range === null && !review.reviewed && review.suggested_range !== null;
    const statusLabel = isSavedTrim
        ? 'Approved trim'
        : draft !== null
          ? 'Unsaved trim'
          : isSuggestion
            ? 'Suggested trim'
            : review.reviewed
              ? 'Reviewed (original)'
              : null;
    const reviewKey = getReviewQueryKey(datasetId);
    const updateReview = $api.useMutation('put', '/api/dataset/{dataset_id}/episodes/{episode_index}/review', {
        meta: { awaits: [reviewKey] },
    });
    const { deleteEpisodes, isPending: isDeleting } = useDeleteEpisodeQuery(datasetId);
    const isBusy = updateReview.isPending || isDeleting;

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

    const removeEpisode = async () => {
        try {
            await deleteEpisodes([episode.episode_index]);
            setDraft(null);
            setSelectedEpisodes([]);
        } catch (error) {
            toast.negative(getApiErrorMessage(error) ?? 'Could not delete the episode.');
        }
    };

    const deleteDialog = (
        <DialogTrigger>
            <Button variant='negative' isDisabled={isBusy} marginStart='auto'>
                Delete episode
            </Button>
            <AlertDialog
                onPrimaryAction={() => void removeEpisode()}
                title='Delete episode'
                variant='warning'
                primaryActionLabel='Delete'
                cancelLabel='Cancel'
                isPrimaryActionDisabled={isDeleting}
            >
                Are you sure you want to delete episode {episode.episode_index + 1}? Deleting episodes renumbers them
                and clears the review decisions and approved trims for this dataset.
            </AlertDialog>
        </DialogTrigger>
    );

    const prevRangeRef = useRef(range);
    prevRangeRef.current = range;

    const changeRange = (next: SchemaKeptFrameRange) => {
        const prev = prevRangeRef.current;
        if (next.start >= next.end || (next.start === prev.start && next.end === prev.end)) return;
        const movedStart = next.start !== prev.start;
        prevRangeRef.current = next;
        player.seek((movedStart ? next.start : next.end - 1) / episode.fps);
        setDraft(next);
    };

    if (!expanded && !hasFindings) {
        return (
            <Flex alignItems='center' gap='size-100' margin='size-100'>
                {statusLabel && <Text>{statusLabel}</Text>}
                <ActionButton isDisabled={episode.length === 0 || isBusy} onPress={() => setExpanded(true)}>
                    Trim episode
                </ActionButton>
                {onReviewNext && (
                    <ActionButton isQuiet isDisabled={isBusy} onPress={onReviewNext}>
                        Review next
                    </ActionButton>
                )}
                {deleteDialog}
            </Flex>
        );
    }

    const keptSeconds = (range.end - range.start) / episode.fps;
    const totalSeconds = episode.length / episode.fps;

    return (
        <Flex direction='column' gap='size-50' margin='size-100'>
            {statusLabel && <Text>{statusLabel}</Text>}
            {review.reasons.length > 0 && (
                <Flex direction='column' alignItems='start' gap='size-25'>
                    {review.reasons.map((reason) => (
                        <ActionButton
                            key={`${reason.frame}:${reason.message}`}
                            isQuiet
                            onPress={() => player.seek(reason.frame / episode.fps)}
                        >
                            Frame {reason.frame}: {reason.message}
                        </ActionButton>
                    ))}
                </Flex>
            )}
            <RangeSlider
                label={`Trim boundaries (frames) · ${keptSeconds.toFixed(1)} s of ${totalSeconds.toFixed(1)} s`}
                value={range}
                minValue={0}
                maxValue={episode.length}
                width='100%'
                isDisabled={isBusy || episode.length === 0}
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
                    isDisabled={isBusy || isSavedTrim || (range.start === 0 && range.end === episode.length)}
                    onPress={() => void save(range)}
                >
                    Apply trim
                </Button>
                {review.kept_range && (
                    <Button variant='secondary' isDisabled={isBusy} onPress={() => void save(null)}>
                        Undo trim
                    </Button>
                )}
                <Button variant='secondary' isDisabled={!onReviewNext || isBusy} onPress={onReviewNext}>
                    Review next
                </Button>
                {deleteDialog}
            </Flex>
        </Flex>
    );
};
