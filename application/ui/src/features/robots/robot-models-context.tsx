import { createContext, ReactNode, useCallback, useContext, useEffect, useState } from 'react';

import { useQuery } from '@tanstack/react-query';
import * as THREE from 'three';
import { clamp, degToRad, lerp, radToDeg } from 'three/src/math/MathUtils.js';
import URDFLoader, { URDFRobot } from 'urdf-loader';

import { SchemaRobotCatalogDefinitionResponse } from '../../api/openapi-spec';
import { useRobotCatalogDefinitionQuery } from './robot-catalog.hooks';
import { SchemaRobot, SchemaRobotType } from './robot-types';

export type RobotModelConfig = Pick<SchemaRobot, 'type'> & Partial<Pick<SchemaRobot, 'payload'>>;

const isNormalizedSO101Robot = (robot?: RobotModelConfig) => {
    if (robot === undefined || robot.payload === undefined) {
        return false;
    }

    if (!(robot.type === 'SO101_Follower' || robot.type === 'SO101_Leader')) {
        return false;
    }

    // Backwards compatibilty: our old normalized SO101 config don't have a unit field
    if (!('unit' in robot.payload)) {
        return false;
    }

    return robot.payload.unit === undefined || robot.payload.unit === 'normalized';
};

const OPENARM_TYPES = new Set([
    'OpenArm_Follower',
    'OpenArm_Leader',
    'BimanualOpenArm_Follower',
    'BimanualOpenArm_Leader',
]);

// physicalai-openarm-plugin's position limits (constants.py), in its degrees. The URDF's own limits
// are placeholders (+-3.14 rad on every arm joint), and its fingers are prismatic (metres) while the
// plugin's gripper is the motor angle: 0 closed, 65 open, +65 on the left arm and -65 on the right.
const OPENARM_LIMITS_DEG: Record<string, [number, number]> = {
    shoulder_pitch: [-175, 175],
    shoulder_roll: [-90, 90],
    shoulder_yaw: [-85, 85],
    elbow: [0, 135],
    wrist_yaw: [-85, 85],
    wrist_pitch: [-40, 40],
    wrist_roll: [-80, 80],
};
const OPENARM_GRIPPER_OPEN_DEG = 65;
const OPENARM_GRIPPER_DEG: Record<string, [number, number]> = { left: [0, 65], right: [-65, 0] };

const isOpenArmRobot = (robot?: RobotModelConfig) => robot !== undefined && OPENARM_TYPES.has(robot.type);

/** An OpenArm feature's range in the plugin's degrees, or undefined when it has none. */
const openArmRange = (name: string, robot: RobotModelConfig): { min: number; max: number } | undefined => {
    const side = name.startsWith('left_')
        ? 'left'
        : name.startsWith('right_')
          ? 'right'
          : (robot.payload as { side?: string } | undefined)?.side;
    const joint = name.replace(/\.pos$/, '').replace(/^(left|right)_/, '');
    const limits = joint === 'gripper' ? OPENARM_GRIPPER_DEG[side ?? ''] : OPENARM_LIMITS_DEG[joint];
    return limits === undefined ? undefined : { min: limits[0], max: limits[1] };
};

/**
 * The URDF a robot type's 3D model loads from, or `null` when the type has none (the backend
 * advertises no `urdf_path` for a type without a model asset).
 */
export const robotModelPath = (definition: Pick<SchemaRobotCatalogDefinitionResponse, 'urdf_path'>) =>
    definition.urdf_path ? definition.urdf_path : null;

export const mapJointToURDFJoint = (
    joint: { name: string; value: number },
    model: URDFRobot,
    jointMap: Record<string, string[]>,
    robot?: RobotModelConfig
) => {
    if (!joint.name.endsWith('.pos')) {
        return;
    }
    const modelJoints = jointMap[joint.name] ?? [];

    modelJoints.forEach((modelJointName) => {
        const modelJoint = model.joints[modelJointName];
        if (!modelJoint) {
            return;
        }

        const isRevolute = modelJoint.jointType === 'revolute';

        if (isRevolute && isNormalizedSO101Robot(robot)) {
            // SO101 body joints use [-100, 100], while the gripper uses [0, 100].
            const fraction = joint.name === 'gripper.pos' ? joint.value / 100 : (joint.value + 100) / 200;
            const { lower, upper } = modelJoint.limit;
            const value = lerp(lower, upper, clamp(fraction, 0, 1));
            model.setJointValue(modelJointName, value);
            return;
        }

        if (!isRevolute && isOpenArmRobot(robot)) {
            // The gripper motor angle (0 closed, +-65 open) drives the prismatic fingers over their travel.
            const fraction = clamp(Math.abs(joint.value) / OPENARM_GRIPPER_OPEN_DEG, 0, 1);
            model.setJointValue(
                modelJointName,
                lerp(Number(modelJoint.limit.lower), Number(modelJoint.limit.upper), fraction)
            );
            return;
        }

        model.setJointValue(modelJointName, isRevolute ? degToRad(joint.value) : joint.value);
    });
};

/**
 * A joint feature's range in the robot's own units, the inverse of `mapJointToURDFJoint`.
 * Undefined when the model has no limited joint for it.
 */
export const featureRange = (
    name: string,
    model: URDFRobot,
    jointMap: Record<string, string[]>,
    robot?: RobotModelConfig
): { min: number; max: number } | undefined => {
    const modelJoint = model.joints[jointMap[name]?.[0] ?? ''];
    if (!modelJoint || !name.endsWith('.pos')) {
        return undefined;
    }
    if (isOpenArmRobot(robot)) {
        return openArmRange(name, robot as RobotModelConfig);
    }
    const lower = Number(modelJoint.limit.lower);
    const upper = Number(modelJoint.limit.upper);
    if (!(lower < upper)) {
        return undefined; // continuous or unlimited joints
    }
    if (modelJoint.jointType !== 'revolute') {
        return { min: lower, max: upper };
    }
    if (isNormalizedSO101Robot(robot)) {
        return name === 'gripper.pos' ? { min: 0, max: 100 } : { min: -100, max: 100 };
    }
    return { min: radToDeg(lower), max: radToDeg(upper) };
};

/**
 * Models are stored in a Map keyed by the URDF path that was loaded.
 * This gives O(1) lookup, prevents duplicates, and caches previously-loaded
 * models so switching between robot types doesn't re-fetch.
 */
type ModelsMap = Map<string, URDFRobot>;

type RobotModelsContextValue = null | {
    /** Get a cached model by its URDF path. */
    getModel: (path: string) => URDFRobot | undefined;
    /** Check whether a model has been loaded for a given URDF path. */
    hasModel: (path: string) => boolean;
    /** Remove all cached models. */
    clearModels: () => void;
    /**
     * The underlying Map — exposed for the rare case where a consumer needs
     * to iterate (e.g. animations). Prefer `getModel` / `hasModel` instead.
     */
    models: ModelsMap;
    /** @internal — used only by `useLoadModelQuery`. */
    setModel: (path: string, model: URDFRobot) => void;
};

const RobotModelsContext = createContext<RobotModelsContextValue>(null);

export const RobotModelsProvider = ({ children }: { children: ReactNode }) => {
    const [models, setModels] = useState<ModelsMap>(() => new Map());

    const getModel = useCallback((path: string) => models.get(path), [models]);
    const hasModel = useCallback((path: string) => models.has(path), [models]);
    const clearModels = useCallback(() => setModels(new Map()), []);

    const setModel = useCallback((path: string, model: URDFRobot) => {
        setModels((prev) => {
            const next = new Map(prev);
            next.set(path, model);
            return next;
        });
    }, []);

    return (
        <RobotModelsContext.Provider
            value={{
                models,
                getModel,
                hasModel,
                clearModels,
                setModel,
            }}
        >
            {children}
        </RobotModelsContext.Provider>
    );
};

export const useRobotModels = () => {
    return useContext(RobotModelsContext)!;
};

export const useLoadModelQuery = (robotType: SchemaRobotType) => {
    const { getModel, setModel } = useRobotModels();

    const { data: definition } = useRobotCatalogDefinitionQuery(robotType);
    const packageMap = definition.package_map ?? {};
    // A type without a URDF has no model to load: the query stays disabled.
    const path = robotModelPath(definition);

    const cachedModel = path == null ? undefined : getModel(path);

    const query = useQuery({
        queryKey: ['robotModel', robotType, path],
        queryFn: () => {
            if (path == null) {
                return undefined;
            }
            return cachedModel ?? loadURDFModel(packageMap, path);
        },
        initialData: cachedModel,
        staleTime: Infinity,
        gcTime: 1000 * 60 * 30,
        enabled: path != null && !cachedModel,
    });

    useEffect(() => {
        if (path != null && query.data && getModel(path) !== query.data) {
            setModel(path, query.data);
        }
    }, [getModel, path, query.data, setModel]);

    return query;
};

const loadURDFModel = async (packages: Record<string, string>, path: string): Promise<URDFRobot> => {
    // Use a custom LoadingManager so the promise only resolves after all STL
    // meshes have finished loading, not just after the URDF XML is parsed.
    const manager = new THREE.LoadingManager();
    const loader = new URDFLoader(manager);
    loader.packages = packages;

    return new Promise<URDFRobot>((resolve, reject) => {
        let model: URDFRobot | null = null;

        manager.onLoad = () => {
            if (model) {
                resolve(model);
            }
        };
        manager.onError = (url) => {
            reject(new Error(`Failed to load: ${url}`));
        };

        loader.load(
            path,
            (result) => {
                model = result;
            },
            undefined,
            reject
        );
    });
};
