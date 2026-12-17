import { useMemo, useState } from 'react';

import {
    ActionButton,
    AlertDialog,
    Button,
    Content,
    DialogContainer,
    DialogTrigger,
    Flex,
    Heading,
    IllustratedMessage,
    Loading,
    Text,
    ToggleButton,
    View,
} from '@geti-ui/ui';
import { Add, Delete, Filter, SortUpDown } from '@geti-ui/ui/icons';
import { keepPreviousData } from '@tanstack/react-query';
import { Group, Panel, Separator, useDefaultLayout } from 'react-resizable-panels';
import { useNavigate } from 'react-router';

import { $api } from '../../api/client';
import { CleanedCopyDialog } from '../../features/datasets/cleaned-copy-dialog';
import { needsReview, useEpisodeReviews } from '../../features/datasets/episodes/use-episode-review';
import { useDeleteEpisodeQuery } from '../../features/datasets/episodes/use-episodes';
import { ThumbnailCameraMenu } from '../../features/datasets/thumbnail-camera/thumbnail-camera-menu';
import { useThumbnailCamera } from '../../features/datasets/thumbnail-camera/use-thumbnail-camera';
import { useProjectId } from '../../features/projects/use-project';
import { InlineAlert } from '../../features/robots/setup-wizard/shared/inline-alert';
import { paths } from '../../paths';
import { pluralize } from '../../utils';
import { ReactComponent as EmptyIllustration } from './../../assets/illustration.svg';
import { useDataset } from './dataset-provider';
import { EpisodeList } from './episode-list';
import { EpisodeViewer } from './episode-viewer';
import { useActiveEpisode } from './use-active-episode';

import classes from './dataset-viewer.module.css';

export const DatasetViewer = () => {
    const { dataset, episodes, selectedEpisodes, setSelectedEpisodes } = useDataset();
    const { project_id } = useProjectId();
    const navigate = useNavigate();

    const { deleteEpisodes, isPending } = useDeleteEpisodeQuery(dataset.id!);
    const [activeEpisodeIndex, setActiveEpisodeIndex] = useActiveEpisode();
    const [sortOrder, setSortOrder] = useState<'newest' | 'oldest'>('newest');
    const [reviewOnly, setReviewOnly] = useState(false);
    const [showCleanDialog, setShowCleanDialog] = useState(false);
    const [frameSeek, setFrameSeek] = useState<{ datasetId: string; episodeIndex: number; frame: number }>();
    const reviews = useEpisodeReviews(dataset.id!, episodes.length);
    const reviewsByIndex = new Map(reviews.data?.map((row) => [row.episode_index, row] as const));
    const trimmedCount = reviews.data?.filter((row) => row.kept_range !== null).length ?? 0;
    const sortedEpisodes = useMemo(
        () =>
            [...episodes].sort((a, b) =>
                sortOrder === 'newest' ? b.episode_index - a.episode_index : a.episode_index - b.episode_index
            ),
        [episodes, sortOrder]
    );
    const flagged = sortedEpisodes.filter((episode) => needsReview(reviewsByIndex.get(episode.episode_index)));
    const filteringReview = reviewOnly && Boolean(reviews.data);
    const selectedForDelete = filteringReview
        ? selectedEpisodes.filter((index) => needsReview(reviewsByIndex.get(index)))
        : selectedEpisodes;
    const next =
        flagged.find(
            (episode) =>
                activeEpisodeIndex === null ||
                (sortOrder === 'newest'
                    ? episode.episode_index < activeEpisodeIndex
                    : episode.episode_index > activeEpisodeIndex)
        ) ?? flagged.find((episode) => episode.episode_index !== activeEpisodeIndex);
    const selectEpisode = (episodeIndex: number, frame?: number) => {
        setFrameSeek(frame === undefined ? undefined : { datasetId: dataset.id!, episodeIndex, frame });
        setActiveEpisodeIndex(episodeIndex);
    };
    const {
        cameras,
        thumbnailCamera,
        isLoading: isThumbnailCameraLoading,
        changeThumbnailCamera,
    } = useThumbnailCamera(dataset.id!);

    const { data: environment } = $api.useSuspenseQuery(
        'get',
        '/api/projects/{project_id}/environments/{environment_id}',
        {
            params: { path: { project_id, environment_id: dataset.environment_id } },
        }
    );

    const {
        data: selectedEpisode,
        isLoading: isEpisodeLoading,
        isPlaceholderData: isEpisodePlaceholder,
    } = $api.useQuery(
        'get',
        '/api/dataset/{dataset_id}/episodes/{episode_index}',
        {
            params: {
                path: {
                    dataset_id: String(dataset.id),
                    episode_index: Number(activeEpisodeIndex),
                },
            },
        },
        {
            enabled: activeEpisodeIndex !== null,
            placeholderData: keepPreviousData,
        }
    );

    const hasCameras = (environment.cameras?.length ?? 0) > 0;
    const recordPath = paths.project.datasets.record({ project_id: dataset.project_id, dataset_id: dataset.id! });

    const { defaultLayout, onLayoutChanged } = useDefaultLayout({
        id: 'dataset-viewer',
        onlySaveAfterUserInteractions: true,
    });

    if (episodes.length === 0) {
        return (
            <Flex margin={'size-200'} direction={'column'} flex>
                <IllustratedMessage>
                    <EmptyIllustration />
                    <Content>Currently there are no episodes.</Content>
                    <Text>
                        {hasCameras
                            ? "It's time to begin recording a dataset."
                            : 'This environment has no cameras, so episodes cannot be recorded. ' +
                              'Add a camera to the environment first.'}
                    </Text>
                    <Heading>No episodes yet</Heading>
                    <View margin={'size-100'}>
                        <Button
                            href={hasCameras ? recordPath : undefined}
                            isDisabled={!hasCameras}
                            alignSelf='end'
                            marginBottom={'size-200'}
                        >
                            <Text>Start recording</Text>
                        </Button>
                    </View>
                </IllustratedMessage>
            </Flex>
        );
    }
    return (
        <>
            {isPending && <Loading mode='overlay' />}
            <Group
                id='dataset-viewer'
                orientation='horizontal'
                defaultLayout={defaultLayout}
                onLayoutChanged={onLayoutChanged}
            >
                <Panel id='episode-viewer' minSize='30%' className={classes.viewerPanel}>
                    {isEpisodeLoading || !selectedEpisode ? (
                        <Loading />
                    ) : (
                        <EpisodeViewer
                            review={reviewsByIndex.get(selectedEpisode.episode_index)}
                            frameSeek={
                                frameSeek?.datasetId === dataset.id &&
                                frameSeek?.episodeIndex === selectedEpisode.episode_index
                                    ? frameSeek
                                    : undefined
                            }
                            onReviewNext={
                                next
                                    ? () =>
                                          selectEpisode(
                                              next.episode_index,
                                              reviewsByIndex.get(next.episode_index)?.reasons[0]?.frame
                                          )
                                    : undefined
                            }
                            episode={selectedEpisode}
                            dataset={dataset}
                            environment={environment}
                            isPlaceholder={isEpisodePlaceholder}
                        />
                    )}
                </Panel>
                <Separator className={classes.separator} />
                <Panel id='episode-list' defaultSize='35%' minSize='250px' maxSize='70%' className={classes.listPanel}>
                    <Flex justifyContent='space-between' alignItems='center' gap='size-100' marginBottom='size-200'>
                        {selectedForDelete.length === 0 ? (
                            <Button
                                href={hasCameras ? recordPath : undefined}
                                isDisabled={!hasCameras}
                                variant='secondary'
                            >
                                <Add fill='white' style={{ marginRight: '4px' }} />
                                <Text>Add Episode</Text>
                            </Button>
                        ) : (
                            <Flex gap='size-200' justifyContent='end'>
                                <ActionButton onPress={() => setSelectedEpisodes([])}>
                                    <Text>Clear selection</Text>
                                </ActionButton>
                                <DialogTrigger>
                                    <ActionButton>
                                        <Delete fill='white' />
                                    </ActionButton>
                                    <AlertDialog
                                        onPrimaryAction={async () => {
                                            const deletePromise = deleteEpisodes(selectedForDelete);
                                            setSelectedEpisodes([]);

                                            await deletePromise;
                                        }}
                                        title='Delete episodes'
                                        variant='warning'
                                        primaryActionLabel='Delete'
                                        isPrimaryActionDisabled={isPending}
                                    >
                                        Are you sure you want to delete {selectedForDelete.length} selected{' '}
                                        {pluralize(selectedForDelete.length, 'episode', 'episodes')}? Deleting episodes
                                        renumbers them and clears the review decisions and approved trims for this
                                        dataset.
                                    </AlertDialog>
                                </DialogTrigger>
                            </Flex>
                        )}
                        <Flex alignItems='center' gap='size-50'>
                            <ToggleButton
                                isEmphasized
                                isQuiet={!reviewOnly}
                                isSelected={reviewOnly}
                                isDisabled={!reviews.data && !reviewOnly}
                                onChange={(value) => {
                                    setReviewOnly(value);
                                    setSelectedEpisodes([]);
                                }}
                            >
                                <Flex alignItems='center' gap='size-75' marginX='size-50'>
                                    <Filter />
                                    <Text>{reviews.data ? `Needs review (${flagged.length})` : 'Needs review'}</Text>
                                </Flex>
                            </ToggleButton>
                            <ThumbnailCameraMenu
                                cameras={cameras}
                                selectedKey={thumbnailCamera}
                                onChange={changeThumbnailCamera}
                            />
                            <ActionButton
                                isQuiet
                                aria-label={`Sort by episode number: ${sortOrder} first`}
                                onPress={() => setSortOrder((order) => (order === 'newest' ? 'oldest' : 'newest'))}
                            >
                                <SortUpDown />
                            </ActionButton>
                        </Flex>
                    </Flex>
                    {!hasCameras && (
                        <View marginBottom='size-200'>
                            <InlineAlert variant='warning'>
                                This environment has no cameras, so new episodes cannot be recorded. Add a camera to the
                                environment first.
                            </InlineAlert>
                        </View>
                    )}
                    {trimmedCount > 0 && (
                        <Flex marginBottom='size-100'>
                            <ActionButton onPress={() => setShowCleanDialog(true)}>
                                Create cleaned copy ({trimmedCount} trimmed)
                            </ActionButton>
                        </Flex>
                    )}
                    <DialogContainer onDismiss={() => setShowCleanDialog(false)}>
                        {showCleanDialog && (
                            <CleanedCopyDialog
                                dataset={dataset}
                                onDone={(created) => {
                                    setShowCleanDialog(false);
                                    if (created?.id) {
                                        navigate(paths.project.datasets.show({ project_id, dataset_id: created.id }));
                                    }
                                }}
                            />
                        )}
                    </DialogContainer>
                    {reviews.isLoading && <div role='status'>Checking episodes for review…</div>}
                    {reviews.isError && (
                        <InlineAlert variant='warning'>
                            Could not load episode reviews.{' '}
                            <ActionButton onPress={() => void reviews.refetch()}>Retry</ActionButton>
                        </InlineAlert>
                    )}
                    {filteringReview && !flagged.length && <Text>No episodes need review.</Text>}
                    <EpisodeList
                        episodes={filteringReview ? flagged : sortedEpisodes}
                        reviews={reviewsByIndex}
                        onSelectReason={selectEpisode}
                        onSelect={selectEpisode}
                        currentEpisode={activeEpisodeIndex}
                        thumbnailCamera={thumbnailCamera}
                        isThumbnailCameraLoading={isThumbnailCameraLoading}
                    />
                </Panel>
            </Group>
        </>
    );
};
