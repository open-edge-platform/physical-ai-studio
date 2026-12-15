import { Item, Picker, Text } from '@geti-ui/ui';

import { SchemaCamera } from '../../../../api/openapi-spec';
import { CameraFingerprint, fingerprintKey, formatFingerprint } from '../../../cameras/fingerprint';
import { useAvailableCameras } from './use-camera-data';

interface CameraPickerProps {
    driver: string;
    label?: string;
    selectedFingerprint: CameraFingerprint | null | undefined;
    onSelect: (camera: SchemaCamera) => void;
}

export const CameraPicker = ({ driver, label = 'Camera', selectedFingerprint, onSelect }: CameraPickerProps) => {
    const { data } = useAvailableCameras();
    const availableCameras = data?.filter((camera) => camera.driver === driver) ?? [];

    return (
        <Picker
            label={label}
            width='100%'
            selectedKey={fingerprintKey(selectedFingerprint)}
            onSelectionChange={(key) => {
                const selected = availableCameras.find(
                    ({ fingerprint }) => fingerprintKey(fingerprint) === String(key)
                );
                if (selected) {
                    onSelect(selected);
                }
            }}
        >
            {availableCameras.map((camera) => (
                <Item
                    textValue={formatFingerprint(camera.fingerprint)}
                    key={fingerprintKey(camera.fingerprint) ?? camera.name}
                >
                    <Text>{camera.name}</Text>
                    <Text slot='description'>
                        {formatFingerprint(camera.fingerprint)} ({camera.driver})
                    </Text>
                </Item>
            ))}
        </Picker>
    );
};
