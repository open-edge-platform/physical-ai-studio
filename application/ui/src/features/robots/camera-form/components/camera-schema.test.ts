import { payloadDefaults, payloadErrors, resolveCameraField } from './camera-schema';

describe('Camera schema adaptation', () => {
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
