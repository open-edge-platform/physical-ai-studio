import { Flex, Heading, Text, TextField } from '@geti-ui/ui';

import { SchemaCameraCatalogEntry, SchemaSupportedCameraFormat } from '../../../../api/openapi-spec';
import { SchemaField } from '../../robot-form/robot-schema/schema-field';
import { fieldLabel, isRequiredField } from '../../robot-form/robot-schema/schema-utils';
import { ContextualInfo } from '../../robot-form/robot-schema/types';
import { InlineAlert } from '../../setup-wizard/shared/inline-alert';
import { useCameraForm, useCameraPayloadSchema, useSetCameraForm } from '../provider';
import { CameraPicker } from './camera-picker';
import {
    CameraControl,
    CameraSchema,
    defaultStreamProfileBinding,
    normalizeCameraFieldValue,
    resolveCameraField,
    StreamProfileBinding,
    streamProfileControls,
} from './camera-schema';
import { FpsPicker } from './fps-picker';
import { NameField } from './name-field';
import { ResolutionPicker } from './resolution-picker';
import { useSupportedFormats } from './use-camera-data';

const useCameraFields = (driver: string) => {
    const { getFormData } = useCameraForm();
    const { updateFormData } = useSetCameraForm();
    const camera = getFormData(driver);
    const updateCamera = (patch: Partial<typeof camera>) =>
        updateFormData(driver, (previous) => ({ ...previous, ...patch }));
    const updatePayload = (patch: Record<string, unknown>, fingerprintKey?: string, value?: unknown) =>
        updateFormData(driver, (previous) => {
            if (fingerprintKey === undefined) return { ...previous, payload: { ...previous.payload, ...patch } };
            const fingerprint = { ...previous.fingerprint };
            if (value === undefined || value === null || value === '') delete fingerprint[fingerprintKey];
            else fingerprint[fingerprintKey] = value;
            return {
                ...previous,
                fingerprint: Object.keys(fingerprint).length ? fingerprint : null,
                payload: { ...previous.payload, ...patch },
            };
        });
    return { camera, updateCamera, updatePayload };
};

const CameraPayloadField = ({
    name,
    schema,
    value,
    info,
    onChange,
}: {
    name: string;
    schema: CameraSchema;
    value: unknown;
    info?: ContextualInfo;
    onChange: (value: unknown) => void;
}) => {
    const raw = schema.properties?.[name];
    if (!raw) return null;
    const field = resolveCameraField(raw, schema);

    if (field.type === 'array' && field.items?.type === 'string') {
        return (
            <TextField
                label={fieldLabel(name, field)}
                description='One value per line'
                value={Array.isArray(value) ? value.join('\n') : ''}
                onChange={(next) => onChange(next ? next.split('\n') : [])}
            />
        );
    }
    if (!['string', 'number', 'integer', 'boolean'].includes(field.type ?? '') && !field.enum) {
        return <Text>Unsupported field schema: {name}. Its saved value is preserved.</Text>;
    }
    return (
        <SchemaField
            name={name}
            schema={field}
            value={value}
            info={info}
            isRequired={isRequiredField(name, field, new Set(schema.required))}
            onChange={(next) => onChange(normalizeCameraFieldValue(field, next))}
        />
    );
};

const StreamProfileFields = ({
    bind,
    payload,
    formats,
    isDisabled,
    fpsFallback,
    onChange,
}: {
    bind: StreamProfileBinding;
    payload: Record<string, unknown>;
    formats: SchemaSupportedCameraFormat[];
    isDisabled: boolean;
    fpsFallback?: 'first' | 'last';
    onChange: (patch: Record<string, unknown>) => void;
}) => {
    const numberField = (name: string) => {
        const value = payload[name];
        return typeof value === 'number' ? value : undefined;
    };
    const width = numberField(bind.width);
    const height = numberField(bind.height);
    const fps = numberField(bind.fps);
    const profile = formats.find((format) => format.width === width && format.height === height);

    return (
        <>
            <ResolutionPicker
                supportedResolutions={formats}
                isDisabled={isDisabled}
                selectedResolution={{ width, height }}
                onSelect={(resolution) =>
                    onChange({
                        [bind.width]: resolution.width,
                        [bind.height]: resolution.height,
                        [bind.fps]:
                            resolution.fps.find((rate) => rate === fps) ??
                            resolution.fps.at(fpsFallback === 'first' ? 0 : -1) ??
                            30,
                    })
                }
            />
            <FpsPicker
                supportedFps={profile?.fps ?? []}
                isDisabled={isDisabled}
                selectedFps={fps}
                onSelect={(next) => onChange({ [bind.fps]: next })}
            />
        </>
    );
};

const SchemaLayout = ({
    driver,
    schema,
    controls,
}: {
    driver: string;
    schema: CameraSchema;
    controls: CameraControl[];
}) => {
    const { camera, updateCamera, updatePayload } = useCameraFields(driver);
    const hasStreamProfile = streamProfileControls(controls).length > 0;
    const formats = useSupportedFormats(driver, hasStreamProfile ? camera.fingerprint : undefined);
    const payload = camera.payload ?? {};

    const renderControls = (items: CameraControl[]) =>
        items.map((control, index) => {
            switch (control.kind) {
                case 'section':
                    return (
                        <Flex key={control.id} direction='column' gap='size-100' width='100%'>
                            {control.title && <Heading level={4}>{control.title}</Heading>}
                            {control.description && <Text>{control.description}</Text>}
                            {renderControls(control.items)}
                        </Flex>
                    );
                case 'info':
                    return (
                        <InlineAlert key={index} variant={control.variant ?? 'info'}>
                            {control.title && <strong>{control.title}: </strong>}
                            {control.text}
                        </InlineAlert>
                    );
                case 'camera_device':
                    return (
                        control.device_discovery !== false && (
                            <CameraPicker
                                key={index}
                                driver={driver}
                                label={control.label}
                                selectedFingerprint={camera.fingerprint}
                                onSelect={({ fingerprint, name }) => updateCamera({ fingerprint, hardware_name: name })}
                            />
                        )
                    );
                case 'stream_profile':
                    return (
                        <Flex key={index} direction='column' gap='size-100' width='100%'>
                            {control.label && <Heading level={4}>{control.label}</Heading>}
                            <StreamProfileFields
                                bind={control.bind}
                                payload={payload}
                                formats={formats}
                                isDisabled={!camera.fingerprint}
                                fpsFallback={control.fps_fallback}
                                onChange={updatePayload}
                            />
                        </Flex>
                    );
                case 'field': {
                    const fingerprintKey = control.fingerprint_key;
                    const fingerprintValue =
                        fingerprintKey === undefined ? undefined : camera.fingerprint?.[fingerprintKey];
                    return (
                        <CameraPayloadField
                            key={control.name}
                            name={control.name}
                            schema={schema}
                            value={fingerprintValue ?? payload[control.name]}
                            info={control.info}
                            onChange={(value) => updatePayload({ [control.name]: value }, fingerprintKey, value)}
                        />
                    );
                }
            }
        });

    return renderControls(controls);
};

const AutomaticFields = ({ entry, schema }: { entry: SchemaCameraCatalogEntry; schema: CameraSchema }) => {
    const { camera, updateCamera, updatePayload } = useCameraFields(entry.type);
    const payload = camera.payload ?? {};
    const properties = schema.properties ?? {};
    const profileFields: string[] = Object.values(defaultStreamProfileBinding);
    const hasProfileFields = profileFields.every((name) => name in properties);
    const formats = useSupportedFormats(
        entry.type,
        entry.discoverable && hasProfileFields ? camera.fingerprint : undefined
    );
    const showProfile = formats.length > 0;

    return (
        <>
            {entry.discoverable && (
                <CameraPicker
                    driver={entry.type}
                    selectedFingerprint={camera.fingerprint}
                    onSelect={(device) =>
                        updateCamera({
                            fingerprint: device.fingerprint,
                            hardware_name: device.name,
                            payload: hasProfileFields ? { ...payload, ...device.default_stream_profile } : payload,
                        })
                    }
                />
            )}
            {showProfile && (
                <StreamProfileFields
                    bind={defaultStreamProfileBinding}
                    payload={payload}
                    formats={formats}
                    isDisabled={!camera.fingerprint}
                    onChange={updatePayload}
                />
            )}
            {Object.keys(properties)
                .filter((name) => !showProfile || !profileFields.includes(name))
                .map((name) => (
                    <CameraPayloadField
                        key={name}
                        name={name}
                        schema={schema}
                        value={payload[name]}
                        onChange={(value) =>
                            updatePayload(
                                { [name]: value },
                                name === 'url' && !entry.discoverable ? name : undefined,
                                value
                            )
                        }
                    />
                ))}
        </>
    );
};

export const CatalogCameraFields = ({ entry }: { entry: SchemaCameraCatalogEntry }) => {
    const schema = useCameraPayloadSchema(entry.type);
    const { camera, updateCamera } = useCameraFields(entry.type);
    const layout = schema?.['x-physicalai-ui'];

    return (
        <Flex direction='column' gap='size-100' alignItems={layout ? 'end' : undefined}>
            <NameField value={camera.name ?? ''} onChange={(name) => updateCamera({ name })} />
            {schema &&
                (layout ? (
                    <SchemaLayout driver={entry.type} schema={schema} controls={layout} />
                ) : (
                    <AutomaticFields entry={entry} schema={schema} />
                ))}
        </Flex>
    );
};
