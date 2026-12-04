import { createContext, ReactNode, useContext, useEffect, useMemo } from 'react';

import { $api } from '../../../api/client';
import { SchemaExecutionConfig } from '../../../api/openapi-spec';
import { useSessionStorage, useStorageWarning } from '../../../components/storage/use-storage';
import { useProjectId } from '../../projects/use-project';
import { useRuntimeSession } from '../runtime-session-provider';

interface Range {
    min: number;
    max: number;
    step: number;
}

/** The action rate slider's range, in Hz. */
export const HZ_RANGE: Range = { min: 5, max: 100, step: 5 };
/** The chunk request threshold slider's range, as the fraction of the chunk left. */
export const THRESHOLD_RANGE: Range = { min: 0, max: 1, step: 0.05 };

/** What the next Play runs the model with, as the operator last set it. */
interface Settings {
    task: string;
    /** Whether the operator set the task: a task a fixed-task model picks by itself does not replace it. */
    taskEdited: boolean;
    /** The model last loaded. */
    modelId: string | null;
    /** Whether the model last loaded still owes its default task: it fills the task once known, if empty. */
    fillPending: boolean;
    mode: SchemaExecutionConfig['mode'];
    threshold: number;
    // shortcut: set by hand, upgrade to the model's training fps once exports record it.
    hz: number;
}

const DEFAULTS: Settings = {
    task: '',
    taskEdited: false,
    modelId: null,
    fillPending: false,
    mode: 'sync',
    threshold: 0.5,
    hz: 30,
};

const fits = (value: unknown, { min, max, step }: Range): value is number => {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < min || value > max) {
        return false;
    }
    const steps = (value - min) / step;
    return Math.abs(steps - Math.round(steps)) < 1e-6;
};

/** Invalid stored fields fall back independently, without losing the rest of the draft. */
const parseSettings = (value: unknown): Settings => {
    const stored = typeof value === 'object' && value !== null ? (value as Record<string, unknown>) : {};
    return {
        task: typeof stored.task === 'string' ? stored.task : DEFAULTS.task,
        taskEdited: typeof stored.taskEdited === 'boolean' ? stored.taskEdited : DEFAULTS.taskEdited,
        modelId: typeof stored.modelId === 'string' ? stored.modelId : DEFAULTS.modelId,
        fillPending: typeof stored.fillPending === 'boolean' ? stored.fillPending : DEFAULTS.fillPending,
        mode: stored.mode === 'sync' || stored.mode === 'async' ? stored.mode : DEFAULTS.mode,
        threshold: fits(stored.threshold, THRESHOLD_RANGE) ? stored.threshold : DEFAULTS.threshold,
        hz: fits(stored.hz, HZ_RANGE) ? stored.hz : DEFAULTS.hz,
    };
};

/**
 * The default task of the dataset ``model_id`` was trained on: empty if none, undefined while
 * it is not known, which includes a failed fetch: a reload or the next load tries again.
 */
const useDefaultTask = (model_id: string | undefined): string | undefined => {
    const { data: model } = $api.useQuery(
        'get',
        '/api/models/{model_id}',
        { params: { path: { model_id: model_id ?? '' } } },
        { enabled: model_id !== undefined }
    );
    const dataset_id = model?.model.dataset_id ?? undefined;
    const { data: dataset } = $api.useQuery(
        'get',
        '/api/dataset/{dataset_id}',
        { params: { path: { dataset_id: dataset_id ?? '' } } },
        { enabled: dataset_id !== undefined }
    );
    if (model === undefined) {
        return undefined;
    }
    if (dataset_id === undefined) {
        return '';
    }
    return dataset === undefined ? undefined : (dataset.default_task ?? '');
};

interface InferenceSettings {
    task: string;
    /** The operator set the task. */
    setTask: (task: string) => void;
    /** A task picked for the operator, such as a fixed-task model's first one: kept unless they set one. */
    offerTask: (task: string) => void;
    mode: SchemaExecutionConfig['mode'];
    setMode: (mode: SchemaExecutionConfig['mode']) => void;
    threshold: number;
    setThreshold: (threshold: number) => void;
    hz: number;
    setHz: (hz: number) => void;
}

const InferenceSettingsContext = createContext<InferenceSettings | null>(null);

const STORAGE_FAILED_MESSAGE =
    'This browser does not let Studio store the inference settings: they will not be kept after a reload.';

/**
 * The task and execution settings for the whole workspace, kept per project in this tab.
 *
 * They live above the mode panels, which unmount on every mode switch, and are stored so that a
 * reload starts from what the operator last set, not from Studio's defaults. A model's default
 * fills the task only when it is empty, once per model loaded, so neither a model swap nor a
 * reload replaces a task.
 */
export const InferenceSettingsProvider = ({ children }: { children: ReactNode }) => {
    const { project_id } = useProjectId();
    const { state } = useRuntimeSession();
    const model_id = state?.model?.model_id;
    const defaultTask = useDefaultTask(model_id);

    const [settings, setSettings, failed] = useSessionStorage(
        `inferenceSettings:${project_id}`,
        DEFAULTS,
        parseSettings
    );

    useStorageWarning(failed, STORAGE_FAILED_MESSAGE);

    const value = useMemo<InferenceSettings>(
        () => ({
            task: settings.task,
            setTask: (task) => setSettings((current) => ({ ...current, task, taskEdited: true })),
            offerTask: (task) => setSettings((current) => (current.taskEdited ? current : { ...current, task })),
            mode: settings.mode,
            setMode: (mode) => setSettings((current) => ({ ...current, mode })),
            threshold: settings.threshold,
            setThreshold: (threshold) => setSettings((current) => ({ ...current, threshold })),
            hz: settings.hz,
            setHz: (hz) => setSettings((current) => ({ ...current, hz })),
        }),
        [settings, setSettings]
    );

    // Each model loaded owes its default task, which fills the task once known if the task is empty.
    // A failed fetch leaves it owed, for a reload or the next load of that model.
    useEffect(() => {
        if (model_id === undefined) {
            return;
        }
        setSettings((current) => {
            if (model_id === current.modelId && (!current.fillPending || defaultTask === undefined)) {
                return current;
            }
            return {
                ...current,
                modelId: model_id,
                fillPending: defaultTask === undefined,
                ...(current.task === '' && defaultTask !== undefined ? { task: defaultTask, taskEdited: false } : {}),
            };
        });
    }, [model_id, defaultTask, setSettings]);

    return <InferenceSettingsContext.Provider value={value}>{children}</InferenceSettingsContext.Provider>;
};

export const useInferenceSettings = () => {
    const context = useContext(InferenceSettingsContext);
    if (context === null) {
        throw new Error('useInferenceSettings must be used within InferenceSettingsProvider');
    }
    return context;
};
