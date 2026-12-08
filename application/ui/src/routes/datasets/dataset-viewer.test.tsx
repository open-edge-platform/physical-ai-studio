import { describe, expect, it } from '@rstest/core';
import { screen } from '@testing-library/react';
import { HttpResponse } from 'msw';

import { http } from '../../api/utils';
import { server } from '../../msw-node-setup';
import { render } from '../../test-utils/render';
import { DatasetProvider } from './dataset-provider';
import { DatasetViewer } from './dataset-viewer';

const PROJECT_ID = 'project-1';
const DATASET_ID = 'dataset-1';
const ENVIRONMENT_ID = 'environment-1';

const renderViewer = (cameras: Array<{ id: string; name: string }>) => {
    server.use(
        http.get('/api/dataset/{dataset_id}', () =>
            HttpResponse.json({
                id: DATASET_ID,
                project_id: PROJECT_ID,
                environment_id: ENVIRONMENT_ID,
                name: 'Blocks',
                path: '/tmp/blocks',
                default_task: 'Pick block',
            } as never)
        ),
        http.get('/api/dataset/{dataset_id}/episodes', () => HttpResponse.json([] as never)),
        http.get('/api/projects/{project_id}/environments/{environment_id}', () =>
            HttpResponse.json({
                id: ENVIRONMENT_ID,
                name: 'Bench',
                robots: [],
                cameras,
            } as never)
        )
    );

    return render(
        <DatasetProvider dataset_id={DATASET_ID}>
            <DatasetViewer />
        </DatasetProvider>,
        {
            route: `/projects/${PROJECT_ID}/datasets/${DATASET_ID}`,
            path: '/projects/:project_id/datasets/:dataset_id',
        }
    );
};

describe('DatasetViewer', () => {
    it('disables Start recording and explains why when the environment has no cameras', async () => {
        renderViewer([]);

        const button = await screen.findByRole('button', { name: 'Start recording' });
        expect(button).toBeDisabled();
        expect(screen.getByText(/no cameras/i)).toBeInTheDocument();
    });

    it('links Start recording when the environment has a camera', async () => {
        renderViewer([{ id: 'camera-1', name: 'Front' }]);

        const button = await screen.findByRole('button', { name: 'Start recording' });
        expect(button).toHaveAttribute('href', `/projects/${PROJECT_ID}/datasets/${DATASET_ID}/record`);
        expect(button).not.toHaveAttribute('aria-disabled', 'true');
    });
});
