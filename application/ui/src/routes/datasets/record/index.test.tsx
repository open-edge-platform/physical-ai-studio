import { rs } from '@rstest/core';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';
import { useLocation } from 'react-router';

import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { getMockedEnvironmentOutput } from '../../../test-utils/mocks/mock-environment';
import { render } from '../../../test-utils/render';
import { Index } from './index';

rs.mock('../../../features/runtime-session/runtime-session-provider', () => ({
    RuntimeSessionProvider: () => <div data-testid='runtime-session' />,
}));

const TestPage = () => {
    const { pathname } = useLocation();
    return pathname.endsWith('/record') ? <Index /> : <div>Dataset page</div>;
};

it('guards direct recording entry and returns to the dataset on cancellation', async () => {
    server.use(
        http.get('/api/dataset/{dataset_id}/recording-environments', () => HttpResponse.json([])),
        http.get('/api/projects/{project_id}/environments', () =>
            HttpResponse.json([
                getMockedEnvironmentOutput(),
                getMockedEnvironmentOutput({ id: 'environment-2', name: 'Second environment' }),
            ])
        )
    );
    render(<TestPage />, {
        route: '/projects/project-1/datasets/dataset-1/record',
        path: '/projects/:project_id/datasets/:dataset_id/*',
    });

    const cancel = await screen.findByRole('button', { name: 'Cancel' });
    expect(screen.queryByTestId('runtime-session')).not.toBeInTheDocument();
    await userEvent.click(cancel);
    expect(await screen.findByText('Dataset page')).toBeInTheDocument();
});
