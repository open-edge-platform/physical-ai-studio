// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { rs } from '@rstest/core';
import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { HttpResponse } from 'msw';

import { http } from '../../api/utils';
import { server } from '../../msw-node-setup';
import { getMockedEpisodes } from '../../test-utils/mocks/mock-episode';
import { getMockedProject } from '../../test-utils/mocks/mock-project';
import { render } from '../../test-utils/render';
import { resetAlignmentMemory } from './alignment-settings';
import { CameraAlignmentButton, CameraAlignmentView } from './camera-alignment-view';

const { captureVideoFrame } = rs.hoisted(() => ({
    captureVideoFrame: rs.fn(async (_url: string, _seconds: number) => 'data:image/jpeg;base64,frame'),
}));

// jsdom cannot decode video or images: stub the browser-only parts.
rs.mock('./reference-image', () => ({
    captureVideoFrame,
    readImageFile: async () => 'data:image/jpeg;base64,file',
    edgeImage: async () => 'data:image/png;base64,edges',
}));

const PROJECT_ID = 'project-1';
const source = { subscribe: () => () => undefined };

const mockProject = (videoKey: string) =>
    server.use(
        http.get('/api/projects/{project_id}', () =>
            HttpResponse.json(
                getMockedProject({
                    id: PROJECT_ID,
                    datasets: [{ id: 'dataset-1', name: 'pick-cube', project_id: PROJECT_ID } as never],
                })
            )
        ),
        http.get('/api/dataset/{dataset_id}/episodes', () =>
            HttpResponse.json(
                getMockedEpisodes([
                    {
                        episode_index: 0,
                        videos: { [videoKey]: { start: 2, end: 5, path: 'videos/ep0.mp4', is_depth: false } },
                    },
                    {
                        episode_index: 1,
                        videos: { [videoKey]: { start: 0, end: 3, path: 'videos/ep1.mp4', is_depth: false } },
                    },
                ])
            )
        )
    );

/** Datasets by id, each with its camera keys (one episode). */
const mockDatasets = (datasets: Record<string, string[]>) =>
    server.use(
        http.get('/api/projects/{project_id}', () =>
            HttpResponse.json(
                getMockedProject({
                    id: PROJECT_ID,
                    datasets: Object.keys(datasets).map(
                        (id) => ({ id, name: `${id}-name`, project_id: PROJECT_ID }) as never
                    ),
                })
            )
        ),
        http.get('/api/dataset/{dataset_id}/episodes', ({ params }) =>
            HttpResponse.json(
                getMockedEpisodes([
                    {
                        episode_index: 0,
                        videos: Object.fromEntries(
                            datasets[String(params.dataset_id)].map((key) => [
                                `observation.images.${key}`,
                                { start: 0, end: 3, path: `videos/${params.dataset_id}-${key}.mp4`, is_depth: false },
                            ])
                        ),
                    },
                ])
            )
        )
    );

const choose = async (
    user: ReturnType<typeof userEvent.setup>,
    dialog: HTMLElement,
    picker: RegExp,
    option: string
) => {
    await user.click(await within(dialog).findByRole('button', { name: picker }));
    await user.click(await screen.findByRole('option', { name: option }));
};

const capturedPath = () => decodeURIComponent(captureVideoFrame.mock.calls.at(-1)?.[0] ?? '');

// The button goes in a header above the view, as on the Cameras page and in a session pane.
const renderView = (camera = 'overview') =>
    render(
        <>
            <CameraAlignmentButton projectId={PROJECT_ID} camera={camera} />
            <CameraAlignmentView
                projectId={PROJECT_ID}
                camera={camera}
                source={source}
                label={`Camera: ${camera}`}
                width={640}
                height={480}
            />
        </>
    );

const openPanel = async (user: ReturnType<typeof userEvent.setup>, camera = 'overview') => {
    await user.click(await screen.findByRole('button', { name: `Align ${camera}` }));
    return screen.findByRole('dialog');
};

describe('CameraAlignmentView', () => {
    beforeEach(() => {
        window.localStorage.clear();
        resetAlignmentMemory();
        captureVideoFrame.mockClear();
    });

    it('shows no overlay until a reference is picked, and the overlay toggle is off without one', async () => {
        mockProject('observation.images.overview');
        const user = userEvent.setup();
        renderView();

        expect(screen.queryByTestId('camera-alignment-overlay')).not.toBeInTheDocument();
        const dialog = await openPanel(user);
        expect(within(dialog).getByRole('switch', { name: 'Show overlay' })).toBeDisabled();
    });

    it('takes the reference from the same camera of a dataset episode and shows it', async () => {
        mockProject('observation.images.overview');
        const user = userEvent.setup();
        renderView();
        const dialog = await openPanel(user);

        const useFrame = await within(dialog).findByRole('button', { name: 'Use frame' });
        // The dataset's camera has the same name: there is nothing to choose.
        expect(within(dialog).queryByRole('button', { name: /Dataset camera/ })).not.toBeInTheDocument();
        await user.click(useFrame);

        await waitFor(() => expect(captureVideoFrame).toHaveBeenCalledTimes(1));
        const [url, seconds] = captureVideoFrame.mock.calls[0];
        expect(decodeURIComponent(url)).toContain('/api/dataset/dataset-1/video/videos/ep0.mp4');
        expect(seconds).toBeCloseTo(2 + 0.5 / 30);

        expect(await screen.findByTestId('camera-alignment-overlay')).toBeInTheDocument();
        expect(screen.getByAltText('Alignment reference')).toHaveAttribute('src', 'data:image/jpeg;base64,frame');
        expect(within(dialog).getByRole('switch', { name: 'Show overlay' })).toBeChecked();
        expect(within(dialog).getByText('pick-cube · overview · episode 0 · frame 0')).toBeInTheDocument();
    });

    it('asks for the dataset camera when no camera of the dataset has this name', async () => {
        mockProject('observation.images.top');
        const user = userEvent.setup();
        renderView('front');
        const dialog = await openPanel(user, 'front');

        expect(await within(dialog).findByRole('button', { name: /Dataset camera/ })).toBeInTheDocument();
    });

    it('switches the mode and turns the overlay off again', async () => {
        mockProject('observation.images.overview');
        const user = userEvent.setup();
        renderView();
        const dialog = await openPanel(user);
        await user.click(await within(dialog).findByRole('button', { name: 'Use frame' }));
        await screen.findByTestId('camera-alignment-overlay');

        await user.click(within(dialog).getByRole('button', { name: 'Difference' }));
        expect(within(dialog).getByRole('button', { name: 'Difference' })).toHaveAttribute('aria-pressed', 'true');
        expect(within(dialog).getByRole('slider', { name: 'Opacity' })).toBeDisabled();
        // Full strength whatever the opacity: a part-strength difference only greys the image.
        expect(screen.getByAltText('Alignment reference')).toHaveStyle({ opacity: '1', mixBlendMode: 'difference' });

        await user.click(within(dialog).getByRole('button', { name: 'Edges' }));
        await waitFor(() =>
            expect(screen.getByAltText('Alignment reference')).toHaveAttribute('src', 'data:image/png;base64,edges')
        );

        await user.click(within(dialog).getByRole('switch', { name: 'Show overlay' }));
        expect(screen.queryByTestId('camera-alignment-overlay')).not.toBeInTheDocument();
    });

    it('uses the matching camera of a newly chosen dataset over a camera chosen by hand before', async () => {
        mockDatasets({ first: ['top', 'wrist'], second: ['overview', 'wrist'] });
        const user = userEvent.setup();
        renderView();
        const dialog = await openPanel(user);

        await choose(user, dialog, /Dataset camera/, 'observation.images.wrist');
        await choose(user, dialog, /Dataset$/, 'second-name');

        await waitFor(() =>
            expect(within(dialog).queryByRole('button', { name: /Dataset camera/ })).not.toBeInTheDocument()
        );
        await user.click(within(dialog).getByRole('button', { name: 'Use frame' }));
        await waitFor(() => expect(captureVideoFrame).toHaveBeenCalledTimes(1));
        expect(capturedPath()).toContain('videos/second-overview.mp4');
    });

    it('forgets a camera chosen by hand that the newly chosen dataset does not have', async () => {
        mockDatasets({ first: ['top', 'wrist'], second: ['front', 'side'] });
        const user = userEvent.setup();
        renderView();
        const dialog = await openPanel(user);

        await choose(user, dialog, /Dataset camera/, 'observation.images.wrist');
        await choose(user, dialog, /Dataset$/, 'second-name');
        await waitFor(() =>
            expect(within(dialog).getByRole('button', { name: /Dataset camera/ })).toHaveTextContent('front')
        );
        await choose(user, dialog, /Dataset$/, 'first-name');

        // Back on the first dataset: its first camera again, not the forgotten choice.
        await waitFor(() =>
            expect(within(dialog).getByRole('button', { name: /Dataset camera/ })).toHaveTextContent('top')
        );
        await user.click(within(dialog).getByRole('button', { name: 'Use frame' }));
        await waitFor(() => expect(captureVideoFrame).toHaveBeenCalledTimes(1));
        expect(capturedPath()).toContain('videos/first-top.mp4');
    });

    it('matches a camera by its backend key and shares its settings with the view that uses the key', async () => {
        mockProject('observation.images.overview');
        const user = userEvent.setup();
        const { unmount } = renderView('Overview');
        const dialog = await openPanel(user, 'Overview');

        // `Overview` is the dataset's `overview`: nothing to choose.
        const useFrame = await within(dialog).findByRole('button', { name: 'Use frame' });
        expect(within(dialog).queryByRole('button', { name: /Dataset camera/ })).not.toBeInTheDocument();
        await user.click(useFrame);
        await screen.findByTestId('camera-alignment-overlay');
        await user.click(within(dialog).getByRole('button', { name: 'Edges' }));
        unmount();

        renderView('overview');
        const other = await openPanel(user);
        expect(within(other).getByText('pick-cube · overview · episode 0 · frame 0')).toBeInTheDocument();
        expect(within(other).getByRole('button', { name: 'Edges' })).toHaveAttribute('aria-pressed', 'true');
    });
});
