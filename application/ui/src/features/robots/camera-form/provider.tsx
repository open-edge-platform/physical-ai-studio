import { createContext, ReactNode, SetStateAction, useCallback, useContext, useState } from 'react';

import { $api } from '../../../api/client';
import { SchemaSimulationCameraInput } from '../../../api/openapi-spec';
import { SchemaProjectCamera } from '../../../api/types';
import { CameraSchema, isCameraPayloadReady, payloadDefaults } from './components/camera-schema';

export type CameraDriver = string;
type Payload = { width?: number | null; height?: number | null; fps?: number | null; [key: string]: unknown };
export type DriverFormSchema<T extends string> = {
    driver: T;
    id?: string;
    name?: string;
    fingerprint?: Record<string, unknown> | null;
    hardware_name?: string | null;
    payload?: T extends 'simulation' ? Partial<SchemaSimulationCameraInput['payload']> : Payload;
};

interface CameraFormContextType {
    state: { activeDriver: string; formData: Record<string, DriverFormSchema<string>> };
    initialCamera?: SchemaProjectCamera;
    schema?: CameraSchema;
    getFormData: <T extends string>(driver: T) => DriverFormSchema<T>;
}
interface SetCameraFormContextType {
    setActiveDriver: (driver: string) => void;
    updateFormData: <T extends string>(driver: T, update: SetStateAction<DriverFormSchema<T>>) => void;
}

const CameraFormContext = createContext<CameraFormContextType | null>(null);
export const SetCameraFormContext = createContext<SetCameraFormContextType | null>(null);

export const useCameraPayloadSchema = (driver: string) => {
    const query = $api.useQuery(
        'get',
        '/api/cameras/catalog/{camera_type}/schema',
        { params: { path: { camera_type: driver } } },
        { enabled: driver !== '' && driver !== 'simulation' }
    );
    return query.data as CameraSchema | undefined;
};

export function CameraFormProvider({ children, camera }: { children: ReactNode; camera?: SchemaProjectCamera }) {
    const [state, setState] = useState<CameraFormContextType['state']>({
        activeDriver: camera?.driver ?? '',
        formData: camera ? { [camera.driver]: camera } : {},
    });
    const schema = useCameraPayloadSchema(state.activeDriver);
    const setActiveDriver = useCallback((driver: string) => {
        setState((previous) => ({ ...previous, activeDriver: driver }));
    }, []);
    const readFormData = <T extends string>(
        driver: T,
        current: CameraFormContextType['state']
    ): DriverFormSchema<T> => {
        const data = current.formData[driver] ?? { driver };
        return {
            ...data,
            payload: { ...(driver === state.activeDriver && schema ? payloadDefaults(schema) : {}), ...data.payload },
        } as DriverFormSchema<T>;
    };

    return (
        <CameraFormContext.Provider
            value={{ state, initialCamera: camera, schema, getFormData: (driver) => readFormData(driver, state) }}
        >
            <SetCameraFormContext.Provider
                value={{
                    setActiveDriver,
                    updateFormData: (driver, update) =>
                        setState((previous) => ({
                            ...previous,
                            formData: {
                                ...previous.formData,
                                [driver]:
                                    typeof update === 'function' ? update(readFormData(driver, previous)) : update,
                            },
                        })),
                }}
            >
                {children}
            </SetCameraFormContext.Provider>
        </CameraFormContext.Provider>
    );
}

export const useCameraForm = () => {
    const context = useContext(CameraFormContext);
    if (!context) throw new Error('useCameraForm must be used within CameraFormProvider');
    return context;
};
export const useSetCameraForm = () => {
    const context = useContext(SetCameraFormContext);
    if (!context) throw new Error('useSetCameraForm must be used within CameraFormProvider');
    return context;
};

export const isValid = (camera: DriverFormSchema<string>): camera is SchemaProjectCamera =>
    !!camera.name &&
    !!camera.fingerprint &&
    !!camera.payload &&
    (camera.driver !== 'simulation' || (!!camera.payload.robot_id && !!camera.payload.camera));

export const useCameraFormBody = (camera_id: string): SchemaProjectCamera | null => {
    const { getFormData, state, schema } = useCameraForm();
    const camera = getFormData(state.activeDriver);
    if (!isValid(camera) || (camera.driver !== 'simulation' && !isCameraPayloadReady(schema, camera.payload))) {
        return null;
    }
    return { ...camera, id: camera_id, hardware_name: camera.hardware_name ?? camera.name };
};
