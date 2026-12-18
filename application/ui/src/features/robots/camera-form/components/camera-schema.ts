import { resolveReference, schemaDefaults } from '../../robot-form/robot-schema/schema-utils';
import { FieldItem, FieldSchema, InfoItem, JsonSchema, SectionItem } from '../../robot-form/robot-schema/types';

export type CameraField = FieldSchema & {
    anyOf?: CameraField[];
    items?: CameraField;
    minimum?: number;
    maximum?: number;
    minLength?: number;
};
export const defaultStreamProfileBinding = { width: 'width', height: 'height', fps: 'fps' } as const;
export type StreamProfileBinding = Record<keyof typeof defaultStreamProfileBinding, string>;
type StreamProfileControl = {
    kind: 'stream_profile';
    bind: StreamProfileBinding;
    label?: string;
    fps_fallback?: 'first' | 'last';
    resolution_optional?: boolean;
};

export type CameraControl =
    | { kind: 'camera_device'; label?: string; device_discovery?: boolean }
    | StreamProfileControl
    | (FieldItem & { fingerprint_key?: string })
    | InfoItem
    | (Omit<SectionItem, 'items'> & { items: CameraControl[] });

export type CameraSchema = Omit<JsonSchema, 'x-physicalai-ui'> & {
    properties?: Record<string, CameraField>;
    'x-physicalai-ui'?: CameraControl[];
    'x-physicalai-form-defaults'?: Record<string, unknown>;
};

export const streamProfileControls = (controls: CameraControl[] = []): StreamProfileControl[] =>
    controls.flatMap((control) => {
        if (control.kind === 'section') return streamProfileControls(control.items);
        return control.kind === 'stream_profile' ? [control] : [];
    });

/** Reuse the robot form's references and defaults without its robot-specific controls. */
export const resolveCameraField = (field: CameraField, schema: CameraSchema): CameraField => {
    const resolved = resolveReference(field, schema.$defs ?? {}) as CameraField;
    const nonNull = resolved.anyOf?.find((variant) => variant.type !== 'null');
    if (!nonNull) return resolved;
    const variant = resolveCameraField(nonNull, schema);
    return { ...variant, ...resolved, type: variant.type };
};

export const payloadDefaults = (schema: CameraSchema): Record<string, unknown> => {
    const defaults = schemaDefaults(schema.properties ?? {}, schema.$defs ?? {});
    for (const { bind } of streamProfileControls(schema['x-physicalai-ui'])) {
        // The user chooses a hardware profile; backend defaults alone aren't a selection.
        for (const field of Object.values(bind)) delete defaults[field];
    }
    return { ...defaults, ...schema['x-physicalai-form-defaults'] };
};

const isNullable = (field: CameraField) => field.anyOf?.some((variant) => variant.type === 'null');

export const normalizeCameraFieldValue = (field: CameraField, value: unknown): unknown => {
    if ((value === undefined || value === null || value === '') && isNullable(field)) return null;
    return field.enum?.find((option) => String(option) === String(value)) ?? value;
};

/** Lightweight form feedback; Pydantic remains the authoritative validation boundary. */
export const payloadErrors = (schema: CameraSchema, payload: Record<string, unknown>): string[] =>
    Object.entries(schema.properties ?? {}).flatMap(([name, raw]) => {
        const field = resolveCameraField(raw, schema);
        const value = payload[name];
        if (value === undefined || value === null || value === '') {
            return schema.required?.includes(name) && !(value === null && isNullable(field))
                ? [`${name} is required`]
                : [];
        }
        if (field.enum && !field.enum.includes(value)) return [`${name} must be an available option`];
        if (field.type === 'integer' || field.type === 'number') {
            if (
                typeof value !== 'number' ||
                !Number.isFinite(value) ||
                (field.type === 'integer' && !Number.isInteger(value))
            ) {
                return [`${name} must be a ${field.type}`];
            }
            if (
                (field.minimum !== undefined && value < field.minimum) ||
                (field.maximum !== undefined && value > field.maximum)
            ) {
                return [`${name} is outside its allowed range`];
            }
        }
        if (field.type === 'array' && !Array.isArray(value)) return [`${name} must be an array`];
        if (
            field.type === 'string' &&
            (typeof value !== 'string' || (field.minLength !== undefined && value.length < field.minLength))
        ) {
            return [`${name} must be a valid string`];
        }
        if (field.type === 'boolean' && typeof value !== 'boolean') return [`${name} must be a boolean`];
        return [];
    });

export const isCameraPayloadReady = (schema: CameraSchema | undefined, payload: Record<string, unknown>) => {
    if (!schema || payloadErrors(schema, payload).length) return false;
    return streamProfileControls(schema['x-physicalai-ui']).every(
        ({ bind, resolution_optional }) =>
            !!payload[bind.fps] && (resolution_optional === true || (!!payload[bind.width] && !!payload[bind.height]))
    );
};
