import { rs } from '@rstest/core';
import { act } from '@testing-library/react';

import { renderHook } from '../../../../test-utils/render';
import { useSetupWebSocket } from './use-setup-websocket';

const sendJsonMessage = rs.fn();
let capturedOptions: { onMessage?: (event: MessageEvent) => void } = {};

rs.mock('react-use-websocket', () => ({
    default: (_url: unknown, options: typeof capturedOptions) => {
        capturedOptions = options;
        return { sendJsonMessage, readyState: 1 };
    },
}));

const deliver = (payload: unknown) => {
    capturedOptions.onMessage?.({ data: JSON.stringify(payload) } as MessageEvent);
};

const renderSetup = () =>
    renderHook(() =>
        useSetupWebSocket({ projectId: 'project-1', robotType: 'SO101_Follower', connectionString: '/dev/mock-so101' })
    );

const calibration = {
    event: 'calibration_result',
    calibration: { wrist_roll: { id: 5, drive_mode: 0, homing_offset: 100, range_min: 100, range_max: 3000 } },
};

describe('SO101 calibration recovery', () => {
    afterEach(() => {
        sendJsonMessage.mockClear();
    });

    it('clears previous success when a verification error arrives', () => {
        const { result } = renderSetup();
        act(() => {
            deliver({ event: 'homing_result', offsets: { wrist_roll: 100 } });
            deliver(calibration);
            deliver({ event: 'state_was_updated', state: { 'wrist_roll.pos': 0 } });
        });
        expect(result.current.state.calibrationResult).not.toBeNull();

        act(() =>
            deliver({ event: 'error', error_code: 'command_error', message: 'wrist_roll did not retain HOMING_OFFSET' })
        );

        expect(result.current.state.calibrationResult).toBeNull();
        expect(result.current.state.homingResult).toBeNull();
        expect(result.current.state.jointState).toBeNull();
        expect(result.current.state.error).toContain('HOMING_OFFSET');
    });

    it.each(['enterCalibration', 'startHoming'] as const)('resets stale calibration before %s', (command) => {
        const { result } = renderSetup();
        act(() => {
            deliver({ event: 'homing_result', offsets: { wrist_roll: 100 } });
            deliver(calibration);
            deliver({ event: 'positions', motors: { wrist_roll: { position: 4090, min: 10, max: 4090 } } });
        });

        act(() => result.current.commands[command]());

        expect(result.current.state.homingResult).toBeNull();
        expect(result.current.state.calibrationResult).toBeNull();
        expect(result.current.state.positions).toBeNull();
        expect(result.current.state.error).toBeNull();
        expect(sendJsonMessage).toHaveBeenCalledWith({
            command: command === 'enterCalibration' ? 'enter_calibration' : 'start_homing',
        });
    });

    it('allows retrying a failed recording without retaining its error', () => {
        const { result } = renderSetup();
        act(() => deliver({ event: 'error', message: 'Encoder wrapped for wrist_roll', error_code: 'command_error' }));
        act(() => result.current.commands.enterCalibration());

        expect(result.current.state.error).toBeNull();
        expect(result.current.state.errorCode).toBeNull();
        expect(sendJsonMessage).toHaveBeenCalledWith({ command: 'enter_calibration' });
    });

    it('does not hide a lost connection when retrying calibration', () => {
        const { result } = renderSetup();
        act(() => deliver({ event: 'error', message: 'Connection lost', error_code: 'connection_closed' }));
        act(() => result.current.commands.enterCalibration());

        expect(result.current.state.error).toBe('Connection lost');
        expect(result.current.state.errorCode).toBe('connection_closed');
        expect(result.current.state.calibrationResult).toBeNull();
    });
});
