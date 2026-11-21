import { Flex, Item, Picker, Text, TextArea, TextField } from '@geti-ui/ui';

import { $api } from '../../../../api/client';
import { SchemaCameraCatalogEntry } from '../../../../api/openapi-spec';
import { fingerprintKey } from '../../../cameras/fingerprint';
import { SchemaField } from '../../robot-form/robot-schema/schema-field';
import { useCameraForm, useSetCameraForm } from '../provider';
import { resolveCameraField } from './camera-schema';

export const CatalogCameraFields = ({ entry }: { entry: SchemaCameraCatalogEntry }) => {
    const { getFormData, schema } = useCameraForm();
    const { updateFormData } = useSetCameraForm();
    const camera = getFormData(entry.type);
    const payload = camera.payload ?? {};
    const setPayload = (next: Record<string, unknown>) => updateFormData(entry.type, { ...camera, payload: next });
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
        <Flex direction='column' gap='size-100'>
            <TextArea
                label='Name'
                isRequired
                value={camera.name ?? ''}
                onChange={(name) => updateFormData(entry.type, { ...camera, name })}
            />
            {entry.discoverable && (
                <Picker
                    label='Camera'
                    selectedKey={fingerprintKey(camera.fingerprint)}
                    onSelectionChange={(key) => {
                        const device = devices.data?.find((item) => fingerprintKey(item.fingerprint) === String(key));
                        if (device)
                            updateFormData(entry.type, {
                                ...camera,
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
            {schema &&
                Object.entries(schema.properties ?? {})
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
                                    onChange={(value) =>
                                        setPayload({ ...payload, [name]: value ? value.split('\n') : [] })
                                    }
                                />
                            );
                        }
                        if (!['string', 'number', 'integer', 'boolean'].includes(field.type ?? '') && !field.enum) {
                            return (
                                <Text key={name}>Unsupported field schema: {name}. Its saved value is preserved.</Text>
                            );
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
                                        updateFormData(entry.type, {
                                            ...camera,
                                            payload: next,
                                            fingerprint: typeof value === 'string' && value ? { url: value } : null,
                                        });
                                    } else setPayload(next);
                                }}
                            />
                        );
                    })}
        </Flex>
    );
};
