import { resolveReference, schemaDefaults } from '../../robot-form/robot-schema/schema-utils';
import { FieldSchema, JsonSchema } from '../../robot-form/robot-schema/types';

export type CameraField = FieldSchema & {
    anyOf?: CameraField[];
    items?: CameraField;
    minimum?: number;
    maximum?: number;
    minLength?: number;
};
export type CameraSchema = JsonSchema & { properties?: Record<string, CameraField> };

/** Reuse the robot form's references and defaults without its robot-specific controls. */
export const resolveCameraField = (field: CameraField, schema: CameraSchema): CameraField => {
    const resolved = resolveReference(field, schema.$defs ?? {}) as CameraField;
    const nonNull = resolved.anyOf?.find((variant) => variant.type !== 'null');
    if (!nonNull) return resolved;
    const variant = resolveCameraField(nonNull, schema);
    return { ...variant, ...resolved, type: variant.type };
};

export const payloadDefaults = (schema: CameraSchema): Record<string, unknown> =>
    schemaDefaults(schema.properties ?? {}, schema.$defs ?? {});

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
