import { rs } from '@rstest/core';
import { screen } from '@testing-library/react';

import { render } from '../../../../test-utils/render';
import { CalibrationStep } from './calibration-step';

const startRecording = rs.fn();
const enterCalibration = rs.fn();
const setCalibrationPhase = rs.fn();
let phase: 'instructions' | 'done' | 'homing' = 'done';
let homingResult: { offsets: Record<string, number> } | null = null;
let error: string | null = 'wrist_roll did not retain HOMING_OFFSET';
rs.mock('./wizard-provider', () => ({
    useSetupState: () => ({
        calibrationPhase: phase,
        wsState: {
            error,
            homingResult,
            positions: null,
            calibrationResult: {
                calibration: {
                    wrist_roll: { id: 5, drive_mode: 0, homing_offset: 100, range_min: 100, range_max: 3000 },
                },
            },
        },
    }),
    useSetupActions: () => ({
        commands: { enterCalibration, startRecording },
        setCalibrationPhase,
    }),
    WizardStep: { CALIBRATION: 'calibration' },
}));

beforeEach(() => {
    phase = 'done';
    homingResult = null;
    error = 'wrist_roll did not retain HOMING_OFFSET';
    startRecording.mockClear();
    enterCalibration.mockClear();
    setCalibrationPhase.mockClear();
});

it('shows failed calibration writes and retry instead of stale success or a writing spinner', () => {
    render(<CalibrationStep />);

    expect(screen.getByText(/wrist_roll did not retain HOMING_OFFSET/)).toBeVisible();
    expect(screen.getByRole('button', { name: 'Try Again' })).toBeVisible();
    expect(screen.queryByRole('button', { name: 'Continue to Verification' })).not.toBeInTheDocument();
    expect(screen.queryByText('Writing Calibration')).not.toBeInTheDocument();
    expect(startRecording).not.toHaveBeenCalled();
});

it('does not auto-start recording from a stale homing result when verification has failed', () => {
    phase = 'homing';
    homingResult = { offsets: { wrist_roll: 100 } };
    render(<CalibrationStep />);

    expect(screen.getByText(/wrist_roll did not retain HOMING_OFFSET/)).toBeVisible();
    expect(startRecording).not.toHaveBeenCalled();
});

it('enters calibration once after rendering the instructions', () => {
    phase = 'instructions';
    render(<CalibrationStep />);

    expect(enterCalibration).toHaveBeenCalledTimes(1);
});

it('starts recording once after verified homing without an error', () => {
    phase = 'homing';
    homingResult = { offsets: { wrist_roll: 100 } };
    error = null;
    render(<CalibrationStep />);

    expect(startRecording).toHaveBeenCalledTimes(1);
    expect(setCalibrationPhase).toHaveBeenCalledWith('recording');
});
