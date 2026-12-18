import { useCallback, useEffect, useState } from 'react';

import { Button, Flex, Heading, Loading, Text } from '@geti-ui/ui';

import { CalibrationTable } from '../../calibration-table';
import { InlineAlert } from '../shared/inline-alert';
import { StatusBadge } from '../shared/status-badge';
import { CalibrationPhase, useSetupActions, useSetupState, WizardStep } from './wizard-provider';

import classes from '../shared/setup-wizard.module.css';

const MOTOR_NAMES = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper'];

/**
 * Calibration step:
 * 1. Ask user to center the robot, then apply homing offsets
 * 2. Ask user to move all joints through range while showing live position table
 * 3. Finalize and write calibration to motor EEPROM
 */
export const CalibrationStep = () => {
    const { wsState, calibrationPhase: phase } = useSetupState();
    const { goNext, goBack, markCompleted, commands, setCalibrationPhase } = useSetupActions();
    const { enterCalibration, startRecording } = commands;

    // Tracks whether we've already auto-started recording after homing completes.
    // Reset when going back to instructions for recalibration.
    const [prevHomingDone, setPrevHomingDone] = useState(false);

    // Tracks whether we've already sent the enter_calibration command.
    // The backend streams raw positions in CALIBRATION_INSTRUCTIONS phase.
    const [enteredCalibration, setEnteredCalibration] = useState(false);

    // Helper that updates phase in context.
    // Replaces the old local state + onPhaseChange callback.
    const changePhase = useCallback(
        (newPhase: CalibrationPhase) => {
            setCalibrationPhase(newPhase);
            // Reset homing tracking when going back to instructions,
            // so auto-start recording can fire again on recalibration.
            if (newPhase === 'instructions') {
                setPrevHomingDone(false);
                setEnteredCalibration(false);
            }
        },
        [setCalibrationPhase]
    );

    // The command resets provider state as well as starting raw streaming, so
    // send it after render rather than updating the provider from a child render.
    useEffect(() => {
        if (phase === 'instructions' && !enteredCalibration) {
            setEnteredCalibration(true);
            enterCalibration();
        }
    }, [phase, enteredCalibration, enterCalibration]);

    const { homingResult, positions, calibrationResult, error } = wsState;

    const handleApplyHoming = () => {
        changePhase('homing');
        commands.startHoming();
    };

    // After homing result arrives, move to recording phase
    const homingDone = homingResult !== null;
    const isRecording = phase === 'recording';
    const calibrationDone = calibrationResult !== null;

    // Only advance after verified homing, never from a stale result on an error.
    useEffect(() => {
        if (!error && phase === 'homing' && homingDone && !prevHomingDone) {
            setPrevHomingDone(true);
            changePhase('recording');
            startRecording();
        }
    }, [error, phase, homingDone, prevHomingDone, changePhase, startRecording]);

    const handleStopRecording = () => {
        commands.stopRecording();
        changePhase('done');
    };

    if (error) {
        return (
            <Flex direction='column' gap='size-200'>
                <InlineAlert variant='error'>
                    <strong>Error:</strong> {error}
                </InlineAlert>
                <Flex justifyContent='end'>
                    <Button variant='secondary' onPress={() => changePhase('instructions')}>
                        Try Again
                    </Button>
                </Flex>
            </Flex>
        );
    }

    return (
        <Flex direction='column' gap='size-300'>
            {/* Phase 1: Instructions — center the robot */}
            {phase === 'instructions' && (
                <>
                    {/* Live joint positions while centering */}
                    <div className={classes.sectionCard}>
                        <Flex direction='column' gap='size-100'>
                            <Heading level={4}>Joint Positions</Heading>
                            <table className={classes.rangeTable}>
                                <thead>
                                    <tr>
                                        <th>Joint</th>
                                        <th>Position</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    {MOTOR_NAMES.map((name) => {
                                        const motor = positions?.motors[name];
                                        return (
                                            <tr key={name}>
                                                <td>{name}</td>
                                                <td>{motor?.position ?? '-'}</td>
                                            </tr>
                                        );
                                    })}
                                </tbody>
                            </table>
                        </Flex>
                    </div>

                    <InlineAlert variant='info'>
                        Move the robot arm to the <strong>center of its range of motion</strong> for all joints. Each
                        joint should be roughly in the middle position. When ready, click &ldquo;Apply Homing
                        Offsets&rdquo;.
                    </InlineAlert>
                    <InlineAlert variant='warning'>
                        Make sure the robot is <strong>powered on</strong> but <strong>not under torque</strong> — you
                        should be able to move the joints freely by hand while the live positions update above.
                    </InlineAlert>

                    <Flex justifyContent='space-between'>
                        <Button variant='secondary' onPress={goBack}>
                            Back
                        </Button>
                        <Button variant='accent' onPress={handleApplyHoming}>
                            Apply Homing Offsets
                        </Button>
                    </Flex>
                </>
            )}

            {/* Phase 2: Homing — waiting for result, then auto-starts recording */}
            {phase === 'homing' && (
                <Flex
                    direction='column'
                    gap='size-300'
                    alignItems='center'
                    justifyContent='center'
                    minHeight='size-3000'
                >
                    <Loading mode='inline' />
                    <Heading level={4} margin={0}>
                        Applying Homing Offsets
                    </Heading>
                    <Text
                        UNSAFE_style={{
                            color: 'var(--spectrum-global-color-gray-600)',
                            textAlign: 'center',
                            maxWidth: 400,
                        }}
                    >
                        Reading current motor positions and computing center offsets. This takes a few seconds.
                    </Text>
                </Flex>
            )}

            {/* Phase 3: Recording — live position table */}
            {isRecording && (
                <>
                    <div className={classes.sectionCard}>
                        <Flex direction='column' gap='size-100'>
                            <Flex justifyContent='space-between' alignItems='center'>
                                <Heading level={4}>Range of Motion Recording</Heading>
                                <StatusBadge variant='scanning'>Recording...</StatusBadge>
                            </Flex>
                            <table className={classes.rangeTable}>
                                <thead>
                                    <tr>
                                        <th>Joint</th>
                                        <th>Min</th>
                                        <th>Position</th>
                                        <th>Max</th>
                                        <th>Range</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    {MOTOR_NAMES.map((name) => {
                                        const motor = positions?.motors[name];
                                        if (!motor) {
                                            return (
                                                <tr key={name}>
                                                    <td>{name}</td>
                                                    <td>-</td>
                                                    <td>-</td>
                                                    <td>-</td>
                                                    <td>-</td>
                                                </tr>
                                            );
                                        }
                                        const range = (motor.max ?? motor.position) - (motor.min ?? motor.position);
                                        return (
                                            <tr key={name}>
                                                <td>{name}</td>
                                                <td>{motor.min ?? '-'}</td>
                                                <td>{motor.position}</td>
                                                <td>{motor.max ?? '-'}</td>
                                                <td>{range > 0 ? range : '-'}</td>
                                            </tr>
                                        );
                                    })}
                                </tbody>
                            </table>
                        </Flex>
                    </div>
                    <InlineAlert variant='info'>
                        Move <strong>every joint</strong> slowly through its complete range of motion (minimum to
                        maximum). When you have covered the full range for all joints, click &ldquo;Finish
                        Recording&rdquo;.
                    </InlineAlert>
                    <Flex justifyContent='end'>
                        <Button variant='accent' onPress={handleStopRecording}>
                            Finish Recording
                        </Button>
                    </Flex>
                </>
            )}

            {/* Phase 4: Done — calibration written */}
            {phase === 'done' && (
                <>
                    {calibrationDone ? (
                        <Flex direction='column' gap='size-200'>
                            <div className={classes.sectionCard}>
                                <Flex direction='column' gap='size-100'>
                                    <Heading level={4}>Calibration Values</Heading>
                                    <CalibrationTable
                                        calibration={calibrationResult.calibration}
                                        columns={['homing_offset', 'range_min', 'range_max']}
                                        className={classes.rangeTable}
                                    />
                                </Flex>
                            </div>
                            <InlineAlert variant='success'>
                                Calibration has been written to the motor EEPROM and motors have been configured.
                            </InlineAlert>
                            <Flex justifyContent='space-between'>
                                <Button variant='secondary' onPress={() => changePhase('instructions')}>
                                    Back
                                </Button>
                                <Button
                                    variant='accent'
                                    onPress={() => {
                                        markCompleted(WizardStep.CALIBRATION);
                                        commands.enterVerification();
                                        goNext();
                                    }}
                                >
                                    Continue to Verification
                                </Button>
                            </Flex>
                        </Flex>
                    ) : (
                        <Flex
                            direction='column'
                            gap='size-300'
                            alignItems='center'
                            justifyContent='center'
                            minHeight='size-3000'
                        >
                            <Loading mode='inline' />
                            <Heading level={4} margin={0}>
                                Writing Calibration
                            </Heading>
                            <Text
                                UNSAFE_style={{
                                    color: 'var(--spectrum-global-color-gray-600)',
                                    textAlign: 'center',
                                    maxWidth: 400,
                                }}
                            >
                                Saving calibration data to motor EEPROM and applying PID configuration. This takes a few
                                seconds.
                            </Text>
                        </Flex>
                    )}
                </>
            )}
        </Flex>
    );
};
