import { Flex, Item, Picker } from '@geti-ui/ui';

import { SchemaRealsenseCameraInput } from '../../../../api/openapi-spec';
import { CameraPicker } from '../components/camera-picker';
import { FpsPicker } from '../components/fps-picker';
import { NameField } from '../components/name-field';
import { ResolutionPicker } from '../components/resolution-picker';
import { useCameraFormFields } from '../components/use-camera-form-fields';
import { DriverFormSchema } from '../provider';

export const initialRealsenseState: DriverFormSchema<'realsense'> = {
    driver: 'realsense',
    payload: {
        depth_range_min: 0.3,
        depth_range_max: 3,
        output_type: 'color',
    },
};

export const validateRealsense = (formData: DriverFormSchema<'realsense'>): formData is SchemaRealsenseCameraInput => {
    return (
        !!formData.name &&
        !!formData.fingerprint &&
        !!formData.payload?.width &&
        !!formData.payload?.height &&
        !!formData.payload?.fps
    );
};

type RealsenseOutputType = 'color' | 'depth' | 'both';

const OUTPUT_TYPES: { key: RealsenseOutputType; label: string }[] = [
    { key: 'color', label: 'Color' },
    { key: 'both', label: 'Color + depth' },
    { key: 'depth', label: 'Depth only' },
];

export const RealsenseFormFields = () => {
    const { formData, updateField, updatePayload } = useCameraFormFields('realsense');

    return (
        <Flex gap='size-100' alignItems='end' direction='column'>
            <NameField value={formData.name ?? ''} onChange={(name) => updateField('name', name)} />
            <CameraPicker
                driver='realsense'
                selectedFingerprint={formData.fingerprint}
                onSelect={({ fingerprint, name }) => {
                    updateField('fingerprint', fingerprint);
                    updateField('hardware_name', name);
                }}
            />
            <ResolutionPicker
                driver='realsense'
                fingerprint={formData.fingerprint}
                selectedResolution={{
                    width: formData.payload?.width,
                    height: formData.payload?.height,
                }}
                onSelect={({ width, height, fps }) => {
                    const newFps = fps.find((f) => f === formData.payload?.fps) ?? fps.at(-1) ?? 30;
                    updatePayload({ width, height, fps: newFps });
                }}
            />
            <FpsPicker
                driver='realsense'
                fingerprint={formData.fingerprint}
                width={formData.payload?.width}
                height={formData.payload?.height}
                selectedFps={formData.payload?.fps}
                onSelect={(fps) => updatePayload({ fps })}
            />
            <Picker
                label='Recorded streams'
                width='100%'
                selectedKey={formData.payload?.output_type ?? 'color'}
                description='Depth is aligned to the color image and recorded losslessly (12-bit) as <camera>_depth.'
                onSelectionChange={(key) => {
                    if (key !== null) {
                        updatePayload({ output_type: key as RealsenseOutputType });
                    }
                }}
            >
                {OUTPUT_TYPES.map(({ key, label }) => (
                    <Item key={key}>{label}</Item>
                ))}
            </Picker>
        </Flex>
    );
};
