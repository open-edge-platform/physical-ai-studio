import { ReactNode } from 'react';

import { ActionButton, ComboBox, Flex, Icon, Item, Text, View } from '@geti-ui/ui';
import { Refresh } from '@geti-ui/ui/icons';

import { useCatalogIdentifyMutation, useDiscoverRobotsQuery } from '../../../robot-catalog.hooks';
import { SchemaRobotType } from '../../../robot-types';
import { ConnectionItem } from '../types';
import { FieldContextualHelp } from './field-contextual-help';
import { IdentifyError } from './identify-error';

type Device = { serial_number: string | null; connection_string: string | null };

const normalizeDevice = (device: Partial<Device>): Device => ({
    serial_number: device.serial_number ?? null,
    connection_string: device.connection_string ?? null,
});

type ComboBoxFieldProps = {
    label: string;
    value: string;
    devices: Device[];
    allowsCustomValue: boolean;
    isRequired: boolean;
    description?: string;
    contextualHelp?: ReactNode;
    onInputChange: (value: string) => void;
    onSelectionChange: (key: string | number | null) => void;
};

const normalizedSerialNumber = (serialNumber: string | null) =>
    serialNumber === 'no_serial' ? '' : (serialNumber ?? '');

const deviceKey = (device: Device) => {
    const serialNumber = normalizedSerialNumber(device.serial_number);
    return serialNumber ? `serial:${serialNumber}` : `port:${device.connection_string ?? ''}`;
};

const deviceTextValue = (device: Device) =>
    normalizedSerialNumber(device.serial_number) || device.connection_string || '';

const ComboBoxField = ({
    label,
    value,
    devices,
    allowsCustomValue,
    isRequired,
    description,
    contextualHelp,
    onInputChange,
    onSelectionChange,
}: ComboBoxFieldProps) => (
    <ComboBox
        label={label}
        description={description}
        contextualHelp={contextualHelp}
        isRequired={isRequired}
        width='100%'
        allowsCustomValue={allowsCustomValue}
        inputValue={value}
        onInputChange={onInputChange}
        onSelectionChange={onSelectionChange}
    >
        {devices.map((device) => (
            <Item key={deviceKey(device)} textValue={deviceTextValue(device)}>
                <Text>{device.serial_number ?? 'No serial number'}</Text>
                <Text slot='description'>{device.connection_string ?? ''}</Text>
            </Item>
        ))}
    </ComboBox>
);

type ConnectionFieldProps = {
    robotType: SchemaRobotType;
    payload: Record<string, unknown>;
    options: ConnectionItem;
    isRequired: boolean;
    onChange: (field: string, value: unknown) => void;
};

export const ConnectionField = ({ robotType, payload, options, isRequired, onChange }: ConnectionFieldProps) => {
    const discover = useDiscoverRobotsQuery(robotType);
    const identify = useCatalogIdentifyMutation();
    const devices = (discover.data ?? []).map(normalizeDevice);
    const connectionKey = options.bind.connection;
    const serialNumberKey = options.bind.serial_number;
    const value = String(payload[connectionKey] ?? '');
    const identifyPort = identify.variables?.body?.[connectionKey];
    const setManualValue = (next: string) => {
        // Selecting a serial-capable device emits its serial number as an input change after selection.
        if (devices.some((device) => device.serial_number !== null && deviceTextValue(device) === next)) {
            return;
        }
        onChange(connectionKey, next);
        if (serialNumberKey !== undefined) {
            onChange(serialNumberKey, '');
        }
    };

    return (
        <Flex direction='column' gap='size-100'>
            <Flex gap='size-100' alignItems='end'>
                <ComboBoxField
                    label={options.label ?? 'Connection'}
                    description={options.description}
                    contextualHelp={
                        options.info === undefined ? undefined : <FieldContextualHelp info={options.info} />
                    }
                    value={value}
                    devices={devices}
                    allowsCustomValue={options.manual_entry !== false}
                    isRequired={isRequired}
                    onInputChange={setManualValue}
                    onSelectionChange={(key) => {
                        const device = devices.find((item) => deviceKey(item) === key);
                        if (device === undefined) {
                            return;
                        }
                        onChange(connectionKey, device.connection_string ?? '');
                        if (serialNumberKey !== undefined) {
                            onChange(serialNumberKey, normalizedSerialNumber(device.serial_number));
                        }
                    }}
                />
                <View>
                    <ActionButton onPress={() => discover.refetch()} isDisabled={discover.isFetching}>
                        <Icon>
                            <Refresh />
                        </Icon>
                    </ActionButton>
                </View>
                {options.identify && (
                    <View>
                        <ActionButton
                            onPress={() =>
                                identify.mutate({ params: { path: { robot_type: robotType } }, body: payload })
                            }
                            isDisabled={identify.isPending}
                        >
                            Identify
                        </ActionButton>
                    </View>
                )}
            </Flex>
            {identify.isError && (
                <IdentifyError error={identify.error} port={typeof identifyPort === 'string' ? identifyPort : null} />
            )}
        </Flex>
    );
};
