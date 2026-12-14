import { $api } from '../../../../api/client';
import { CameraFingerprint, fingerprintKey } from '../../../cameras/fingerprint';
import { CameraDriver } from '../provider';

export const matchesCameraDriver = (cameraDriver: string, driver: CameraDriver) =>
    cameraDriver === driver || (driver === 'usb_camera' && cameraDriver === 'webcam');

export const useAvailableCameras = (driver: CameraDriver) => {
    const query = $api.useSuspenseQuery('get', '/api/hardware/cameras');
    const availableCameras = query.data.filter((camera) => matchesCameraDriver(camera.driver, driver));

    return availableCameras;
};

export const useAllAvailableCameras = () => {
    return $api.useSuspenseQuery('get', '/api/hardware/cameras');
};

export const useSupportedFormats = (driver: CameraDriver, fingerprint: CameraFingerprint | null | undefined) => {
    const query = $api.useQuery(
        'get',
        '/api/cameras/supported_formats/{driver}',
        {
            params: {
                path: { driver },
                query: { fingerprint: fingerprintKey(fingerprint) ?? '' },
            },
        },
        { enabled: !!fingerprint }
    );

    return query.data ?? [];
};
