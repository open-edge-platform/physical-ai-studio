import { SchemaExportVariantDetail, SchemaModelExportAction } from '../../../api/openapi-spec';

export const MODEL_FORMAT_LABELS: Record<SchemaExportVariantDetail['id'], string> = {
    original: 'Original',
    int8: 'INT8',
    rtc: 'RTC',
    'rtc-int8': 'RTC + INT8',
};

export const getTargetFormat = (action: SchemaModelExportAction): SchemaExportVariantDetail['id'] => {
    if (action.operation === 'export') return 'original';
    const source = action.source_variant ?? 'original';
    const rtc = source === 'rtc' || source === 'rtc-int8' || action.operation === 'rtc';
    const compressed = source === 'int8' || source === 'rtc-int8' || action.operation === 'int8_sym';
    return rtc && compressed ? 'rtc-int8' : rtc ? 'rtc' : 'int8';
};

export const getExportActionKey = (action: SchemaModelExportAction) =>
    action.operation === 'export'
        ? action.backend
        : `${action.backend}/${action.source_variant ?? 'original'}/${action.operation}`;

export const getExportActionDescription = (action: SchemaModelExportAction) => {
    const source = MODEL_FORMAT_LABELS[action.source_variant ?? 'original'];
    if (action.operation === 'rtc') return `Re-export the checkpoint with RTC inputs. ${source} stays unchanged.`;
    if (action.operation === 'int8_sym') return `Compress weights to INT8. ${source} stays unchanged.`;
    return undefined;
};
