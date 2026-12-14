import { Flex, Item, Picker, Text, TextField } from '@geti-ui/ui';

import { $api } from '../../../../api/client';
import { SchemaCameraCatalogEntry } from '../../../../api/openapi-spec';
import { fingerprintKey } from '../../../cameras/fingerprint';
import { SchemaField } from '../../robot-form/robot-schema/schema-field';
import { useCameraForm, useCameraPayloadSchema, useSetCameraForm } from '../provider';
import { CameraPicker } from './camera-picker';
import { CameraSchema, resolveCameraField } from './camera-schema';
import { FpsPicker } from './fps-picker';
import { NameField } from './name-field';
import { ResolutionPicker } from './resolution-picker';

const useCameraFields = (driver: string) => {
    const { getFormData } = useCameraForm();
    const { updateFormData } = useSetCameraForm();
    const camera = getFormData(driver);
    const updateCamera = (patch: Partial<typeof camera>) =>
        updateFormData(driver, (previous) => ({ ...previous, ...patch }));
    return { camera, updateCamera };
};

const SchemaLayout = ({ driver, schema }: { driver: string; schema: CameraSchema }) => {
    const { camera, updateCamera } = useCameraFields(driver);
    const { width, height, fps } = camera.payload ?? {};
    const updatePayload = (patch: Record<string, unknown>) =>
        updateCamera({ payload: { ...camera.payload, ...patch } });

    return schema['x-physicalai-ui']?.map((control) => {
        switch (control.kind) {
            case 'camera_device':
                return (
                    <CameraPicker
                        key={control.kind}
                        driver={driver}
                        selectedFingerprint={camera.fingerprint}
                        onSelect={({ fingerprint, name }) => updateCamera({ fingerprint, hardware_name: name })}
                    />
                );
            case 'stream_profile':
                return (
                    <StreamProfileFields
                        key={control.kind}
                        driver={driver}
                        fingerprint={camera.fingerprint}
                        width={width ?? undefined}
                        height={height ?? undefined}
                        fps={fps ?? undefined}
                        fpsFallback={control.fps_fallback}
                        onChange={updatePayload}
                    />
                );
            case 'field': {
                const raw = schema.properties?.[control.name];
                if (!raw) return null;
                const field = resolveCameraField(raw, schema);
                const required = schema.required?.includes(control.name) ?? false;
                const fingerprintField = control.fingerprint_key;
                const value = camera.payload?.[control.name];
                if (field.type === 'string' && !field.enum) {
                    const input = (fingerprintField && camera.fingerprint?.[fingerprintField]) ?? value;
                    return (
                        <TextField
                            key={control.name}
                            width='100%'
                            label={field.title ?? control.name}
                            isRequired={required}
                            value={typeof input === 'string' ? input : ''}
                            onChange={(next) => {
                                if (fingerprintField) {
                                    updateCamera({
                                        fingerprint: next ? { ...camera.fingerprint, [fingerprintField]: next } : null,
                                        payload: { ...camera.payload, [control.name]: next },
                                    });
                                } else updatePayload({ [control.name]: next });
                            }}
                        />
                    );
                }
                return (
                    <SchemaField
                        key={control.name}
                        name={control.name}
                        schema={field}
                        value={value}
                        isRequired={required}
                        onChange={(next) => updatePayload({ [control.name]: next })}
                    />
                );
            }
        }
    });
};

const StreamProfileFields = ({
    driver,
    fingerprint,
    width,
    height,
    fps,
    fpsFallback,
    onChange,
}: {
    driver: string;
    fingerprint: Record<string, unknown> | null | undefined;
    width?: number;
    height?: number;
    fps?: number;
    fpsFallback?: 'first';
    onChange: (patch: Record<string, unknown>) => void;
}) => (
    <>
        <ResolutionPicker
            driver={driver}
            fingerprint={fingerprint}
            selectedResolution={{ width, height }}
            onSelect={(resolution) =>
                onChange({
                    width: resolution.width,
                    height: resolution.height,
                    fps:
                        resolution.fps.find((rate) => rate === fps) ??
                        resolution.fps.at(fpsFallback === 'first' ? 0 : -1) ??
                        30,
                })
            }
        />
        <FpsPicker
            driver={driver}
            fingerprint={fingerprint}
            width={width}
            height={height}
            selectedFps={fps}
            onSelect={(next) => onChange({ fps: next })}
        />
    </>
);

const AutomaticFields = ({ entry, schema }: { entry: SchemaCameraCatalogEntry; schema: CameraSchema }) => {
    const { camera, updateCamera } = useCameraFields(entry.type);
    const payload = camera.payload ?? {};
    const setPayload = (next: Record<string, unknown>) => updateCamera({ payload: next });
    const devices = $api.useQuery(
        'get',
        '/api/cameras/catalog/{camera_type}/discover',
        { params: { path: { camera_type: entry.type } } },
        { enabled: entry.discoverable }
    );
    const formats = $api.useQuery(
        'get',
        '/api/cameras/catalog/{camera_type}/formats',
        { params: { path: { camera_type: entry.type }, query: { fingerprint: JSON.stringify(camera.fingerprint) } } },
        { enabled: entry.discoverable && !!camera.fingerprint }
    );
    const profile = formats.data?.find((format) => format.width === payload.width && format.height === payload.height);
    const hasFormats = !!formats.data?.length;

    return (
        <>
            {entry.discoverable && (
                <Picker
                    label='Camera'
                    selectedKey={fingerprintKey(camera.fingerprint)}
                    onSelectionChange={(key) => {
                        const device = devices.data?.find((item) => fingerprintKey(item.fingerprint) === String(key));
                        if (device)
                            updateCamera({
                                fingerprint: device.fingerprint,
                                hardware_name: device.name,
                                payload: { ...payload, ...device.default_stream_profile },
                            });
                    }}
                >
                    {(devices.data ?? []).map((device) => (
                        <Item key={fingerprintKey(device.fingerprint) ?? device.name}>{device.name}</Item>
                    ))}
                </Picker>
            )}
            {hasFormats && (
                <>
                    <Picker
                        label='Resolution'
                        selectedKey={profile ? `${profile.width}_${profile.height}` : undefined}
                        onSelectionChange={(key) => {
                            const selected = formats.data?.find((format) => `${format.width}_${format.height}` === key);
                            if (selected)
                                setPayload({
                                    ...payload,
                                    width: selected.width,
                                    height: selected.height,
                                    fps: selected.fps.at(-1),
                                });
                        }}
                    >
                        {(formats.data ?? []).map((format) => (
                            <Item key={`${format.width}_${format.height}`}>{`${format.width} x ${format.height}`}</Item>
                        ))}
                    </Picker>
                    <Picker
                        label='Frames per second (FPS)'
                        selectedKey={String(payload.fps ?? '')}
                        onSelectionChange={(key) => setPayload({ ...payload, fps: Number(key) })}
                    >
                        {(profile?.fps ?? []).map((fps) => (
                            <Item key={String(fps)}>{String(fps)}</Item>
                        ))}
                    </Picker>
                </>
            )}
            {Object.entries(schema.properties ?? {})
                .filter(([name]) => !hasFormats || !['width', 'height', 'fps'].includes(name))
                .map(([name, raw]) => {
                    const field = resolveCameraField(raw, schema);
                    if (field.type === 'array' && field.items?.type === 'string') {
                        return (
                            <TextField
                                key={name}
                                label={field.title ?? name}
                                description='One value per line'
                                value={Array.isArray(payload[name]) ? payload[name].join('\n') : ''}
                                onChange={(value) => setPayload({ ...payload, [name]: value ? value.split('\n') : [] })}
                            />
                        );
                    }
                    if (!['string', 'number', 'integer', 'boolean'].includes(field.type ?? '') && !field.enum) {
                        return <Text key={name}>Unsupported field schema: {name}. Its saved value is preserved.</Text>;
                    }
                    return (
                        <SchemaField
                            key={name}
                            name={name}
                            schema={field}
                            value={payload[name]}
                            isRequired={schema.required?.includes(name) ?? false}
                            onChange={(value) => {
                                if (field.enum)
                                    value = field.enum.find((option) => String(option) === String(value)) ?? value;
                                const next = {
                                    ...payload,
                                    [name]:
                                        value === undefined && raw.anyOf?.some((variant) => variant.type === 'null')
                                            ? null
                                            : value,
                                };
                                if (name === 'url' && !entry.discoverable) {
                                    updateCamera({
                                        payload: next,
                                        fingerprint: typeof value === 'string' && value ? { url: value } : null,
                                    });
                                } else setPayload(next);
                            }}
                        />
                    );
                })}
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
                    <SchemaLayout driver={entry.type} schema={schema} />
                ) : (
                    <AutomaticFields entry={entry} schema={schema} />
                ))}
        </Flex>
    );
};
