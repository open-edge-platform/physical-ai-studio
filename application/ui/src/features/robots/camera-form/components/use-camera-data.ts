import { $api } from '../../../../api/client';
import { CameraFingerprint, fingerprintKey } from '../../../cameras/fingerprint';

export const useAvailableCameras = (enabled = true) => $api.useQuery('get', '/api/hardware/cameras', {}, { enabled });

export const useSupportedFormats = (cameraType: string, fingerprint: CameraFingerprint | null | undefined) => {
    const query = $api.useQuery(
        'get',
        '/api/cameras/catalog/{camera_type}/formats',
        {
            params: {
                path: { camera_type: cameraType },
                query: { fingerprint: fingerprintKey(fingerprint) ?? '' },
            },
        },
        { enabled: !!fingerprint }
    );

    return query.data ?? [];
};
