import { rs } from '@rstest/core';
import { screen, waitFor } from '@testing-library/react';
import { HttpResponse } from 'msw';

import { http } from '../../api/utils';
import { server } from '../../msw-node-setup';
import { getMockedDataset } from '../../test-utils/mocks/mock-dataset';
import { getMockedEpisode } from '../../test-utils/mocks/mock-episode';
import { getMockedEpisodeDetail } from '../../test-utils/mocks/mock-episode-detail';
import { render } from '../../test-utils/render';
import { DatasetProvider } from './dataset-provider';
import { DatasetViewer } from './dataset-viewer';

afterEach(() => {
    rs.restoreAllMocks();
});

it('shows episode videos and playback controls without a recording environment', async () => {
    rs.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => {});
    server.use(
        http.get('/api/dataset/{dataset_id}', () => HttpResponse.json(getMockedDataset())),
        http.get('/api/dataset/{dataset_id}/episodes', () => HttpResponse.json([getMockedEpisode()])),
        http.get('/api/dataset/{dataset_id}/episodes/{episode_index}', () =>
            HttpResponse.json(getMockedEpisodeDetail())
        ),
        http.get('/api/dataset/{dataset_id}/recording-environments', () => HttpResponse.json([]))
    );

    const { container } = render(
        <DatasetProvider dataset_id='dataset-1'>
            <DatasetViewer />
        </DatasetProvider>,
        {
            route: '/projects/project-1/datasets/dataset-1/episodes/0',
            path: '/projects/:project_id/datasets/:dataset_id/episodes/:episode_index',
        }
    );

    expect(await screen.findByRole('button', { name: 'Play' })).toBeInTheDocument();
    await waitFor(() => expect(container.querySelector('video')).toBeInTheDocument());
});
