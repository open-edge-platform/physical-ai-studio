import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { http } from '../../../api/utils';
import { server } from '../../../msw-node-setup';
import { getMockedUserSettings } from '../../../test-utils/mocks/mock-settings';
import { render } from '../../../test-utils/render';
import { WandbSettingsForm } from './wandb-settings-form';

describe('WandbSettingsForm', () => {
    it('saves a new API key', async () => {
        let patchedBody: unknown;
        server.use(
            http.patch('/api/settings', async ({ request }) => {
                patchedBody = await request.json();
                return HttpResponse.json(getMockedUserSettings({ wandb: { api_key: '**********' } }));
            })
        );

        const user = userEvent.setup();
        render(<WandbSettingsForm wandb={{ api_key: null }} />);

        const saveButton = screen.getByRole('button', { name: /save/i });
        expect(saveButton).toBeDisabled();

        await user.type(screen.getByLabelText(/weights & biases api key/i), 'wandb-secret');
        await user.click(saveButton);

        expect(await screen.findByText('Saved')).toBeInTheDocument();
        expect(patchedBody).toEqual({ wandb: { api_key: 'wandb-secret' } });
    });

    it('clears a configured API key', async () => {
        let patchedBody: unknown;
        server.use(
            http.patch('/api/settings', async ({ request }) => {
                patchedBody = await request.json();
                return HttpResponse.json(getMockedUserSettings());
            })
        );

        const user = userEvent.setup();
        render(<WandbSettingsForm wandb={{ api_key: '**********' }} />);

        await user.click(screen.getByRole('button', { name: /clear weights & biases api key/i }));

        expect(await screen.findByText('Saved')).toBeInTheDocument();
        expect(patchedBody).toEqual({ wandb: { api_key: null } });
    });
});
