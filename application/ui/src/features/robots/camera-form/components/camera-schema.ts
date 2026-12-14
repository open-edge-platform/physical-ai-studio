import { resolveReference, schemaDefaults } from '../../robot-form/robot-schema/schema-utils';
import { FieldSchema, JsonSchema } from '../../robot-form/robot-schema/types';

export type CameraField = FieldSchema & {
    anyOf?: CameraField[];
    items?: CameraField;
    minimum?: number;
    maximum?: number;
    minLength?: number;
};
type CameraControl =
    | { kind: 'camera_device' }
    | { kind: 'stream_profile'; fps_fallback?: 'first'; resolution_optional?: boolean }
    | { kind: 'field'; name: string; fingerprint_key?: string };

export type CameraSchema = Omit<JsonSchema, 'x-physicalai-ui'> & {
    properties?: Record<string, CameraField>;
    'x-physicalai-ui'?: CameraControl[];
    'x-physicalai-form-defaults'?: Record<string, unknown>;
};

export const streamProfileFields = ['width', 'height', 'fps'] as const;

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
    if (schema['x-physicalai-ui']?.some(({ kind }) => kind === 'stream_profile')) {
        // The user chooses a hardware profile; backend defaults alone aren't a selection.
        for (const field of streamProfileFields) delete defaults[field];
    }
    return { ...defaults, ...schema['x-physicalai-form-defaults'] };
};

/** Lightweight form feedback; Pydantic remains the authoritative validation boundary. */
export const payloadErrors = (schema: CameraSchema, payload: Record<string, unknown>): string[] =>
    Object.entries(schema.properties ?? {}).flatMap(([name, raw]) => {
        const field = resolveCameraField(raw, schema);
        const value = payload[name];
        const nullable = raw.anyOf?.some((variant) => variant.type === 'null');
        if (value === undefined || value === null || value === '') {
            return schema.required?.includes(name) && !(value === null && nullable) ? [`${name} is required`] : [];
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
    const streamPicker = schema['x-physicalai-ui']?.find(({ kind }) => kind === 'stream_profile');
    return (
        streamPicker?.kind !== 'stream_profile' ||
        (!!payload.fps && (streamPicker.resolution_optional === true || (!!payload.width && !!payload.height)))
    );
};
