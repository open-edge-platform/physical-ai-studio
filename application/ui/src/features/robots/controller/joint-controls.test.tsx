// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { expect, it, rs } from '@rstest/core';
import { act, fireEvent, screen } from '@testing-library/react';
import { Link, useParams } from 'react-router';
import type { Options } from 'react-use-websocket';

import { render } from '../../../test-utils/render';
import { JointControls } from './joint-controls';

const { socket } = rs.hoisted(() => ({ socket: rs.fn<(url: string, options: Options) => unknown>() }));

rs.mock('react-use-websocket', () => ({ default: socket, ReadyState: { OPEN: 1 } }));
rs.mock('../use-robot', () => ({
    useRobot: () => ({ type: 'Example_Follower' }),
    useRobotId: () => ({ project_id: 'project', robot_id: useParams().robot_id ?? 'robot' }),
}));
rs.mock('../robot-catalog.hooks', () => ({ useRobotCatalogDefinitionQuery: () => ({ data: { joint_map: {} } }) }));
rs.mock('../use-synchronize-model-joints', () => ({ useSynchronizeModelJoints: () => undefined }));
rs.mock('../robot-models-context', () => ({
    useLoadModelQuery: () => ({ data: {} }),
    featureRange: () => ({ min: -90, max: 90 }),
}));

const receive = (options: Options, payload: unknown) =>
    act(() => options.onMessage?.(new MessageEvent('message', { data: JSON.stringify(payload) })));

it.each([false, true])('uses server-granted slider control (%s) and clears it on close', async (control) => {
    const sendJsonMessage = rs.fn();
    socket.mockClear();
    socket.mockReturnValue({ readyState: 1, sendJsonMessage });
    render(<JointControls isConnected setIsConnected={rs.fn()} />);

    const options = socket.mock.calls[0][1];
    receive(options, { event: 'observation', data: { 'joint.pos': 12 } });
    expect(await screen.findByRole('slider', { name: 'joint.pos' })).toBeDisabled();
    expect(screen.getByText('12.00°')).toBeInTheDocument();

    receive(options, { event: 'state', data: { connected: true, control } });
    const slider = screen.getByRole('slider', { name: 'joint.pos' });
    if (control) {
        expect(slider).toBeEnabled();
        fireEvent.change(slider, { target: { value: '18' } });
        expect(sendJsonMessage).toHaveBeenLastCalledWith({ event: 'action', data: { 'joint.pos': 18 } }, false);
    } else {
        expect(slider).toBeDisabled();
        expect(sendJsonMessage).not.toHaveBeenCalled();
    }

    act(() => options.onClose?.(new CloseEvent('close', { code: 1000 })));
    expect(screen.getByRole('slider')).toBeDisabled();
    expect(screen.getByText('12.00°')).toBeInTheDocument();

    // A replacement transport can be open before the server sends a fresh grant.
    receive(options, { event: 'observation', data: { 'joint.pos': 30 } });
    expect(screen.getByRole('slider')).toBeDisabled();
    receive(options, { event: 'state', data: { connected: true, control } });
    expect(screen.getByText('30.00°')).toBeInTheDocument();
    expect(sendJsonMessage).toHaveBeenCalledTimes(control ? 1 : 0);
});

it('isolates slider permissions and measurements when switching robots', async () => {
    const sendJsonMessage = rs.fn();
    socket.mockClear();
    socket.mockReturnValue({ readyState: 1, sendJsonMessage });
    render(
        <>
            <Link to='/robots/other-robot'>Other robot</Link>
            <JointControls isConnected setIsConnected={rs.fn()} />
        </>,
        { route: '/robots/robot', path: '/robots/:robot_id' }
    );
    const oldOptions = socket.mock.calls[0][1];
    receive(oldOptions, { event: 'state', data: { connected: true, control: true } });
    receive(oldOptions, { event: 'observation', data: { 'joint.pos': 12 } });
    expect(await screen.findByRole('slider')).toBeEnabled();

    fireEvent.click(screen.getByRole('link', { name: 'Other robot' }));
    expect(screen.queryByRole('slider')).not.toBeInTheDocument();
    const [url, newOptions] = socket.mock.calls[socket.mock.calls.length - 1];
    expect(url).toContain('/robots/other-robot/observations/ws');
    receive(newOptions, { event: 'observation', data: { 'joint.pos': 30 } });
    expect(await screen.findByRole('slider')).toBeDisabled();
    receive(newOptions, { event: 'state', data: { connected: true, control: false } });
    receive(oldOptions, { event: 'state', data: { connected: true, control: true } });
    receive(oldOptions, { event: 'observation', data: { 'joint.pos': 12 } });
    act(() => oldOptions.onClose?.(new CloseEvent('close', { code: 1006 })));
    expect(screen.getByRole('slider')).toBeDisabled();
    expect(screen.getByText('30.00°')).toBeInTheDocument();
    expect(sendJsonMessage).not.toHaveBeenCalled();
});
