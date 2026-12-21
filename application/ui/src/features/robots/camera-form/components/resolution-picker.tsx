import { Item, Picker } from '@geti-ui/ui';

import { SchemaSupportedCameraFormat } from '../../../../api/openapi-spec';

interface ResolutionPickerProps {
    supportedResolutions: SchemaSupportedCameraFormat[];
    isDisabled: boolean;
    selectedResolution: { width: number | undefined; height: number | undefined } | undefined;
    onSelect: (resolution: SchemaSupportedCameraFormat) => void;
}

export const ResolutionPicker = ({
    supportedResolutions,
    isDisabled,
    selectedResolution,
    onSelect,
}: ResolutionPickerProps) => {
    const selectedKey =
        selectedResolution?.width && selectedResolution?.height
            ? `${selectedResolution.width}_${selectedResolution.height}`
            : undefined;

    return (
        <Picker
            label='Resolution'
            width='100%'
            selectedKey={selectedKey}
            isDisabled={isDisabled}
            onSelectionChange={(key) => {
                const found = supportedResolutions.find(({ width, height }) => `${width}_${height}` === key);

                if (found) {
                    onSelect(found);
                }
            }}
        >
            {supportedResolutions.map(({ width, height }) => (
                <Item key={`${width}_${height}`}>{`${width} x ${height}`}</Item>
            ))}
        </Picker>
    );
};
