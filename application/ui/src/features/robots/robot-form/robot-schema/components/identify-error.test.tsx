import { screen } from '@testing-library/react';

import { render } from '../../../../../test-utils/render';
import { IdentifyError } from './identify-error';

describe('IdentifyError', () => {
    it('shows actionable serial permission guidance for the requested port', () => {
        render(<IdentifyError error={{ error_code: 'serial_permission_denied' }} port='/dev/ttyACM1' />);

        expect(screen.getByText('Permission Denied')).toBeVisible();
        expect(screen.getByText('sudo chmod 666 /dev/ttyACM1')).toBeVisible();
        expect(screen.getByText('sudo usermod -aG dialout $USER')).toBeVisible();
        expect(screen.getByText(/Log out and log back in/)).toBeVisible();
        expect(screen.getByText(/all local users/)).toBeVisible();
    });

    it('uses an explicit example rather than granting access to every serial device', () => {
        render(<IdentifyError error={{ error_code: 'serial_permission_denied' }} port='' />);

        expect(screen.getByText('sudo chmod 666 /dev/ttyACM0')).toBeVisible();
        expect(screen.getByText(/actual USB port/)).toBeVisible();
    });

    it('does not report other failures as permissions', () => {
        render(<IdentifyError error={{ error_code: 'robot_identify_error', message: 'Power-cycle the robot.' }} />);

        expect(screen.getByText('Identify Failed')).toBeVisible();
        expect(screen.getByText(/Power-cycle the robot/)).toBeVisible();
        expect(screen.queryByText(/sudo chmod/)).not.toBeInTheDocument();
    });

    it('retains a helpful fallback for unrecognized errors', () => {
        render(<IdentifyError error={null} />);

        expect(screen.getByText(/Make sure it is powered on/)).toBeVisible();
    });

    it('displays motor setup guidance from the API without misreporting permissions', () => {
        render(
            <IdentifyError
                error={{
                    error_code: 'robot_identify_error',
                    message:
                        'If the robot has been factory reset, continue to the setup wizard and choose Setup Motors.',
                }}
            />
        );

        expect(screen.getByText(/factory reset/)).toBeVisible();
        expect(screen.getByText(/Setup Motors/)).toBeVisible();
        expect(screen.queryByText('Permission Denied')).not.toBeInTheDocument();
    });
});
