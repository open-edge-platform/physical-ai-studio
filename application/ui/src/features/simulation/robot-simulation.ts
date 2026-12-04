// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { SchemaRobotSimulationResponse } from '../../api/openapi-spec';
import { localStorageStore, parseString } from '../../components/storage/browser-storage';
import { useRobotCatalogQuery } from '../robots/robot-catalog.hooks';
import { Simulation } from './use-simulation';

export type RobotSimulationLaunch = SchemaRobotSimulationResponse;

/** How Studio can start the simulation of a robot type, or null when the type is not simulated. */
export const useRobotSimulationLaunch = (robotType: string): RobotSimulationLaunch | null => {
    const { data: catalog } = useRobotCatalogQuery();

    return catalog.find(({ type }) => type === robotType)?.simulation ?? null;
};

/** The robot types Studio can simulate. */
export const useSimulatedRobotTypes = (): Set<string> => {
    const { data: catalog } = useRobotCatalogQuery();

    return new Set(catalog.filter(({ simulation }) => simulation != null).map(({ type }) => type));
};

export type RobotSimulationStatus = 'studio' | 'starting' | 'stopping' | 'external' | 'offline' | 'unknown';

/**
 * Whether a simulated robot's simulation runs, and who started it. Studio's own simulation is
 * matched by robot id; any other simulation that answers under the robot's name (the robot is
 * online) was started outside Studio.
 */
export const robotSimulationStatus = (
    robotId: string,
    simulation: Simulation | undefined,
    connectionStatus: 'online' | 'offline' | 'unknown'
): RobotSimulationStatus => {
    if (simulation?.robot_id === robotId) {
        if (simulation.status === 'running') {
            return 'studio';
        }
        if (simulation.status === 'starting' || simulation.status === 'stopping') {
            return simulation.status;
        }
    }
    if (connectionStatus === 'online') {
        return 'external';
    }

    return connectionStatus;
};

export const ROBOT_SIMULATION_STATUS_LABEL: Record<RobotSimulationStatus, string> = {
    studio: 'Running · Studio',
    starting: 'Starting…',
    stopping: 'Stopping…',
    external: 'Running · external',
    offline: 'Offline',
    unknown: 'Loading...',
};

const SCENE_STORAGE_PREFIX = 'simulation-scene:';

/** The scene last started for a robot, remembered in this browser only. */
export const rememberedScene = (robotId: string, launch: RobotSimulationLaunch): string => {
    const { value: scene } = localStorageStore.getItem(SCENE_STORAGE_PREFIX + robotId, parseString);
    if (scene !== undefined && launch.scenes.some(({ id }) => id === scene)) {
        return scene;
    }

    return launch.default_scene;
};

export const rememberScene = (robotId: string, scene: string) => {
    localStorageStore.setItem(SCENE_STORAGE_PREFIX + robotId, scene);
};
