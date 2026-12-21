import { Item, Picker } from '@geti-ui/ui';

interface FpsPickerProps {
    supportedFps: number[];
    isDisabled: boolean;
    selectedFps: number | undefined;
    onSelect: (fps: number) => void;
}

export const FpsPicker = ({ supportedFps, isDisabled, selectedFps, onSelect }: FpsPickerProps) => {
    return (
        <Picker
            label='Frames per second (FPS)'
            width='100%'
            isDisabled={isDisabled}
            selectedKey={selectedFps !== undefined ? String(selectedFps) : undefined}
            onSelectionChange={(key) => {
                if (key !== null) {
                    onSelect(Number(key));
                }
            }}
        >
            {supportedFps.map((fps) => (
                <Item key={fps}>{`${fps}`}</Item>
            ))}
        </Picker>
    );
};
