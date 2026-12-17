import { rs } from '@rstest/core';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';
import { Tabs } from 'react-aria-components';

import { SchemaDatasetOutput } from '../../api/openapi-spec';
import { http } from '../../api/utils';
import { server } from '../../msw-node-setup';
import { render } from '../../test-utils/render';
import { DatasetTabs } from './dataset-tabs';

const PROJECT_ID = 'project-id';
const FIRST_DATASET_ID = 'first-dataset-id';
const SECOND_DATASET_ID = 'second-dataset-id';

const datasets: SchemaDatasetOutput[] = [
    {
        id: FIRST_DATASET_ID,
        name: 'First dataset',
        default_task: 'first task',
        project_id: PROJECT_ID,
        environment_id: 'first-environment-id',
    },
    {
        id: SECOND_DATASET_ID,
        name: 'Second dataset',
        default_task: 'second task',
        project_id: PROJECT_ID,
        environment_id: 'second-environment-id',
    },
];

const renderDatasetTabs = (selectedDatasetId = FIRST_DATASET_ID) => {
    return render(
        <Tabs selectedKey={selectedDatasetId}>
            <DatasetTabs datasets={datasets} selectedDatasetId={selectedDatasetId} />
        </Tabs>,
        {
            route: `/projects/${PROJECT_ID}/datasets/${selectedDatasetId}`,
            path: '/projects/:project_id/datasets/:dataset_id',
        }
    );
};

describe('DatasetTabs', () => {
    it('renders the action menu only for the selected dataset tab', async () => {
        renderDatasetTabs();

        const firstTab = await screen.findByRole('tab', { name: /first dataset/i });
        const secondTab = screen.getByRole('tab', { name: /second dataset/i });

        expect(firstTab).toHaveAttribute('data-selected');
        expect(firstTab).toHaveTextContent('First dataset');
        expect(secondTab).not.toHaveAttribute('data-selected');
        expect(secondTab).toHaveTextContent('Second dataset');
        expect(firstTab.querySelector('svg')).not.toBeNull();
        expect(secondTab.querySelector('svg')).toBeNull();
    });

    it('exports the selected dataset from its contextual menu', async () => {
        const user = userEvent.setup();
        const open = rs.spyOn(window, 'open').mockImplementation(() => null);

        renderDatasetTabs();

        const selectedTab = await screen.findByRole('tab', { name: /first dataset/i });
        const menuTrigger = selectedTab.querySelector('[aria-haspopup="true"]');

        expect(menuTrigger).not.toBeNull();
        if (menuTrigger === null) {
            return;
        }

        await user.click(menuTrigger);
        await user.click(await screen.findByRole('menuitem', { name: 'Export dataset' }));

        expect(open).toHaveBeenCalledWith(
            `http://localhost:7860/api/dataset/${FIRST_DATASET_ID}/download`,
            '_blank',
            'noopener,noreferrer'
        );
    });

    it('asks before creating a separate dataset from approved trims', async () => {
        const user = userEvent.setup();
        renderDatasetTabs();
        const selectedTab = await screen.findByRole('tab', { name: /first dataset/i });
        const trigger = selectedTab.querySelector('[aria-haspopup="true"]');
        if (!trigger) throw new Error('Missing dataset action menu');
        await user.click(trigger);
        await user.click(await screen.findByRole('menuitem', { name: 'Create cleaned copy' }));
        expect(await screen.findByRole('button', { name: 'Create copy' })).toBeVisible();
        await user.click(screen.getByRole('button', { name: 'Cancel' }));
        await waitFor(() => expect(screen.queryByRole('button', { name: 'Create copy' })).toBeNull());
    });

    it('creates a cleaned copy and supports replacing in place with error feedback', async () => {
        const user = userEvent.setup();
        const requests: string[] = [];
        const cleanedCopy: SchemaDatasetOutput = {
            ...datasets[0],
            id: 'cleaned-dataset-id',
            name: 'First dataset (cleaned)',
        };
        server.use(
            http.post('/api/dataset/{dataset_id}/cleaned-copy', ({ request }) => {
                requests.push(new URL(request.url).search);
                if (requests.length === 1) {
                    return HttpResponse.json({ message: 'A training job is active for this dataset.' } as never, {
                        status: 409,
                    });
                }
                return HttpResponse.json(cleanedCopy, { status: 201 });
            })
        );

        renderDatasetTabs();
        const selectedTab = await screen.findByRole('tab', { name: /first dataset/i });
        const trigger = selectedTab.querySelector('[aria-haspopup="true"]');
        if (!trigger) throw new Error('Missing dataset action menu');
        await user.click(trigger);
        await user.click(await screen.findByRole('menuitem', { name: 'Create cleaned copy' }));

        await user.click(await screen.findByRole('checkbox', { name: 'Replace original dataset in place' }));
        await user.click(screen.getByRole('button', { name: 'Replace dataset' }));
        expect(await screen.findByRole('alert')).toHaveTextContent('A training job is active for this dataset.');

        await user.click(screen.getByRole('checkbox', { name: 'Replace original dataset in place' }));
        await user.click(screen.getByRole('button', { name: 'Create copy' }));
        await waitFor(() => expect(screen.queryByRole('button', { name: 'Create copy' })).toBeNull());
        expect(requests).toEqual(['?replace=true', '?replace=false']);
    });

    it('opens the add and import menu', async () => {
        const user = userEvent.setup();
        renderDatasetTabs();

        const createDatasetButton = await screen.findByRole('button', { name: 'Create new dataset' });
        await user.click(createDatasetButton);

        expect(createDatasetButton).toHaveAttribute('aria-expanded', 'true');
    });
});
