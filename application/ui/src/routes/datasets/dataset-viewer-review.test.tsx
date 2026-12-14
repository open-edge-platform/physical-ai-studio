import { ReactNode, useState } from 'react';

import * as getiUi from '@geti-ui/ui' with { rstest: 'importActual' };
import { rs } from '@rstest/core';
import { act, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { SchemaEpisodeReview, SchemaEpisodeReviewUpdate } from '../../api/openapi-spec';
import { http } from '../../api/utils';
import { EpisodeVideoCell } from '../../features/datasets/episodes/episode-video-cell.component';
import { server } from '../../msw-node-setup';
import { getMockedDataset } from '../../test-utils/mocks/mock-dataset';
import { getMockedEnvironment } from '../../test-utils/mocks/mock-environment';
import { getMockedEpisode } from '../../test-utils/mocks/mock-episode';
import { getMockedEpisodeDetail, getMockedEpisodeVideo } from '../../test-utils/mocks/mock-episode-detail';
import { render } from '../../test-utils/render';
import { DatasetProvider } from './dataset-provider';
import { DatasetViewer } from './dataset-viewer';

// jsdom doesn't lay out virtualized items or dock panels. Render their contents directly.
rs.mock('@geti-ui/ui', () => ({
    ...getiUi,
    Virtualizer: ({ children }: { children: ReactNode }) => children,
}));
rs.mock('../../features/datasets/episodes/episode-dock-view', () => ({
    EpisodeDockView: () => (
        <>
            <EpisodeVideoCell datasetId='dataset-1' videoId='top' />
            <EpisodeVideoCell datasetId='dataset-1' videoId='wrist' />
        </>
    ),
}));

const setupReview = () => {
    rs.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue(undefined);
    rs.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
    const episodes = [0, 1, 2].map((episode_index) => getMockedEpisode({ episode_index, length: 10, fps: 10 }));
    const reviews: SchemaEpisodeReview[] = episodes.map(({ episode_index }) => ({
        episode_index,
        reasons: episode_index < 2 ? [{ message: 'Idle start', frame: 2 }] : [],
        reviewed: false,
        suggested_range: episode_index < 2 ? { start: 2, end: 9 } : null,
        kept_range: null,
    }));
    const saves: SchemaEpisodeReviewUpdate[] = [];
    server.use(
        http.get('/api/dataset/{dataset_id}', () => HttpResponse.json(getMockedDataset())),
        http.get('/api/projects/{project_id}/environments/{environment_id}', () =>
            HttpResponse.json(getMockedEnvironment())
        ),
        http.get('/api/dataset/{dataset_id}/episodes', () => HttpResponse.json(episodes)),
        http.get('/api/dataset/{dataset_id}/episodes/{episode_index}', ({ params }) =>
            HttpResponse.json(
                getMockedEpisodeDetail({
                    ...episodes[Number(params.episode_index)],
                    tasks: [`Task ${params.episode_index}`],
                    videos: { top: getMockedEpisodeVideo({ start: 3 }), wrist: getMockedEpisodeVideo({ start: 7 }) },
                })
            )
        ),
        http.get('/api/dataset/{dataset_id}/review', () => HttpResponse.json(reviews)),
        http.put('/api/dataset/{dataset_id}/episodes/{episode_index}/review', async ({ request, params }) => {
            const body = await request.json();
            saves.push(body);
            const review = Object.assign(reviews[Number(params.episode_index)], body, { reviewed: true });
            return HttpResponse.json(review);
        })
    );
    const SwitchableViewer = () => {
        const [datasetId, setDatasetId] = useState('dataset-1');
        return (
            <>
                <button onClick={() => setDatasetId('dataset-2')}>Switch dataset</button>
                <DatasetProvider dataset_id={datasetId}>
                    <DatasetViewer />
                </DatasetProvider>
            </>
        );
    };
    const { container } = render(<SwitchableViewer />, {
        route: '/projects/project-1/datasets/dataset-1/episodes/2',
        path: '/projects/:project_id/datasets/:dataset_id/episodes/:episode_index',
    });
    return {
        user: userEvent.setup(),
        saves,
        cameraTimes: () => Array.from(container.querySelectorAll('video'), (video) => video.currentTime),
    };
};

describe('DatasetViewer episode review', () => {
    it('filters flagged episodes, opens the reason frame on both cameras, and keeps or skips explicitly', async () => {
        const { user, saves, cameraTimes } = setupReview();
        await screen.findByRole('img', { name: 'Camera frame of 2' });
        await user.click(await screen.findByRole('button', { name: 'Needs review (2)' }));
        expect(screen.queryByRole('img', { name: 'Camera frame of 2' })).not.toBeInTheDocument();
        await user.click(screen.getByRole('button', { name: 'Idle start, frame 2, episode 1' }));
        await screen.findByText('Task 0');
        expect(await screen.findByText('Frame 2: Idle start')).toBeVisible();
        await waitFor(() => expect(cameraTimes()).toEqual([3.2, 7.2]));
        await user.click(screen.getByRole('button', { name: 'Review next' }));
        await screen.findByText('Task 1');
        expect(saves).toEqual([]);
        expect(screen.queryByRole('button', { name: 'Keep original' })).not.toBeInTheDocument();
        expect(screen.queryByRole('button', { name: 'Undo trim' })).not.toBeInTheDocument();
    });

    it('seeks as each handle changes, previews only the draft and saves or resets on demand', async () => {
        const { user, saves, cameraTimes } = setupReview();
        await user.click(await screen.findByRole('button', { name: 'Idle start, frame 2, episode 1' }));
        await screen.findByText('Task 0');
        expect(await screen.findByText('Suggested trim')).toBeVisible();
        const [start, end] = screen.getAllByRole('slider');
        act(() => start.focus());
        await user.keyboard('{ArrowRight}');
        await waitFor(() => expect(cameraTimes()).toEqual([3.3, 7.3]));
        expect(screen.getByText('Unsaved trim')).toBeVisible();
        await user.click(screen.getByRole('button', { name: 'Frame 2: Idle start' }));
        await waitFor(() => expect(cameraTimes()).toEqual([3.2, 7.2]));
        act(() => end.focus());
        await user.keyboard('{ArrowLeft}');
        await waitFor(() => expect(cameraTimes()).toEqual([3.7, 7.7]));
        await user.click(screen.getByRole('button', { name: 'Preview' }));
        expect(cameraTimes()).toEqual([3.3, 7.3]);
        await screen.findByRole('button', { name: 'Play' });
        expect(cameraTimes()).toEqual([3.7, 7.7]);
        expect(saves).toEqual([]);
        await user.click(screen.getByRole('button', { name: 'Apply trim' }));
        expect(await screen.findByText('Approved trim')).toBeVisible();
        expect(screen.getByRole('button', { name: 'Apply trim' })).toBeDisabled();
        expect(screen.getByRole('button', { name: 'Create cleaned copy (1 trimmed)' })).toBeVisible();
        expect(screen.getByText('Trimmed')).toBeVisible();
        await user.click(await screen.findByRole('button', { name: 'Undo trim' }));
        await waitFor(() => expect(screen.queryByRole('button', { name: 'Undo trim' })).not.toBeInTheDocument());
        expect(saves).toEqual([{ kept_range: { start: 3, end: 8 } }, { kept_range: null }]);
        expect(start).toHaveValue('0');
        expect(end).toHaveValue('10');
    });

    it('keeps episodes visible and allows unchecking Needs review when another dataset review fails', async () => {
        const { user } = setupReview();
        await user.click(await screen.findByRole('button', { name: 'Needs review (2)' }));
        server.use(
            http.get('/api/dataset/{dataset_id}', ({ params }) =>
                HttpResponse.json(getMockedDataset({ id: params.dataset_id }))
            ),
            http.get('/api/dataset/{dataset_id}/review', () =>
                HttpResponse.json({ message: 'Dataset is busy' } as never, { status: 409 })
            )
        );
        await user.click(screen.getByRole('button', { name: 'Switch dataset' }));
        expect(await screen.findByText(/Could not load episode reviews/i)).toBeVisible();
        expect(await screen.findByRole('img', { name: 'Camera frame of 2' })).toBeVisible();
        const filterButton = screen.getByRole('button', { name: 'Needs review' });
        expect(filterButton).toBeEnabled();
        expect(filterButton).toHaveAttribute('aria-pressed', 'true');
        await user.click(filterButton);
        expect(filterButton).toHaveAttribute('aria-pressed', 'false');
        expect(filterButton).toBeDisabled();
    });

    it('deletes the reviewed episode after confirmation and reloads the renumbered episode', async () => {
        const { user } = setupReview();
        const deleted: number[][] = [];
        let renumbered = false;
        server.use(
            http.get('/api/dataset/{dataset_id}/episodes/{episode_index}', ({ params }) => {
                const index = Number(params.episode_index);
                const taskNumber = renumbered ? index + 1 : index;
                return HttpResponse.json(
                    getMockedEpisodeDetail({
                        ...getMockedEpisode({ episode_index: index, length: 10, fps: 10 }),
                        tasks: [`Task ${taskNumber}`],
                        videos: {
                            top: getMockedEpisodeVideo({ start: 3 }),
                            wrist: getMockedEpisodeVideo({ start: 7 }),
                        },
                    })
                );
            }),
            http.delete('/api/dataset/{dataset_id}/episodes', async ({ request }) => {
                deleted.push(await request.json());
                renumbered = true;
                return HttpResponse.json(
                    [0, 1].map((episode_index) =>
                        getMockedEpisodeDetail({
                            ...getMockedEpisode({ episode_index, length: 10, fps: 10 }),
                            tasks: [`Task ${episode_index + 1}`],
                        })
                    )
                );
            })
        );
        await user.click(await screen.findByRole('button', { name: 'Idle start, frame 2, episode 1' }));
        await screen.findByText('Task 0');
        await user.click(screen.getByRole('button', { name: 'Delete episode' }));
        expect(await screen.findByText(/renumbers them and clears the review decisions/i)).toBeVisible();
        await user.click(screen.getByRole('button', { name: 'Delete' }));
        await waitFor(() => expect(deleted).toEqual([[0]]));
        expect(await screen.findByText('Task 1')).toBeVisible();
    });
});
