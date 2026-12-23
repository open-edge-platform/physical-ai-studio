import {
    CameraSchema,
    isCameraPayloadReady,
    payloadDefaults,
    payloadErrors,
    resolveCameraField,
} from './camera-schema';

describe('Camera schema adaptation', () => {
    it('requires an explicitly selected SDK profile using its declared payload bindings', () => {
        const schema = {
            properties: { columns: { default: 640 }, rows: { default: 480 }, rate: { default: 30 } },
            'x-physicalai-ui': [
                { kind: 'stream_profile' as const, bind: { width: 'columns', height: 'rows', fps: 'rate' } },
            ],
        };
        expect(payloadDefaults(schema)).toEqual({});
        expect(isCameraPayloadReady(schema, { width: 640, height: 480, fps: 30 })).toBe(false);
        expect(isCameraPayloadReady(schema, { columns: 640, rows: 480, rate: 30 })).toBe(true);
    });

    it('resolves nullable numeric fields without dropping their bounds', () => {
        expect(
            resolveCameraField({ title: 'Width', anyOf: [{ type: 'integer', minimum: 160 }, { type: 'null' }] }, {})
        ).toMatchObject({ title: 'Width', type: 'integer', minimum: 160 });
    });

    it('preserves false, zero, null and array defaults', () => {
        expect(
            payloadDefaults({
                properties: {
                    enabled: { type: 'boolean', default: false },
                    gain: { type: 'number', default: 0 },
                    width: { default: null },
                    files: { type: 'array', default: [] },
                },
            })
        ).toEqual({ enabled: false, gain: 0, width: null, files: [] });
    });

    it('applies stream selection rules to nested bindings while honoring explicit form defaults', () => {
        const schema: CameraSchema = {
            properties: {
                width: { type: 'integer', default: 42 },
                image_width: { type: 'integer', default: 640 },
                image_height: { type: 'integer', default: 480 },
                frame_rate: { type: 'integer', default: 15 },
            },
            'x-physicalai-ui': [
                {
                    kind: 'section',
                    id: 'group',
                    items: [
                        {
                            kind: 'stream_profile',
                            bind: { width: 'image_width', height: 'image_height', fps: 'frame_rate' },
                            resolution_optional: true,
                        },
                    ],
                },
            ],
            'x-physicalai-form-defaults': { frame_rate: 30 },
        };
        expect(payloadDefaults(schema)).toEqual({ width: 42, frame_rate: 30 });
        expect(isCameraPayloadReady(schema, { fps: 30 })).toBe(false);
        expect(isCameraPayloadReady(schema, { frame_rate: 30 })).toBe(true);
    });

    it('resolves fields from local definitions', () => {
        expect(
            resolveCameraField(
                { $ref: '#/$defs/Mode' },
                { $defs: { Mode: { type: 'string', enum: ['color', 'depth'] } } }
            )
        ).toMatchObject({ enum: ['color', 'depth'] });
    });

    it('accepts required nullable values and false boolean values', () => {
        expect(
            payloadErrors(
                {
                    required: ['width', 'enabled'],
                    properties: {
                        width: { anyOf: [{ type: 'integer' }, { type: 'null' }] },
                        enabled: { type: 'boolean' },
                    },
                },
                { width: null, enabled: false }
            )
        ).toEqual([]);
    });

    it('rejects missing values and invalid numeric/enum values', () => {
        const schema = {
            required: ['url'],
            properties: {
                url: { type: 'string' },
                fps: { type: 'integer', minimum: 1, maximum: 60 },
                mode: { type: 'string', enum: ['color'] },
            },
        };
        expect(payloadErrors(schema, { fps: 0, mode: 'unknown' })).toHaveLength(3);
        expect(payloadErrors(schema, { url: 'stream', fps: 1.5 })).toHaveLength(1);
    });
});
