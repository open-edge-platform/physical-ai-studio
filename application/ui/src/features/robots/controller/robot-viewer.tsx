/* eslint-disable react/no-unknown-property */

import { Suspense, useEffect, useLayoutEffect, useMemo, useRef } from 'react';

import { OrbitControls, PerspectiveCamera } from '@react-three/drei';
import { Canvas } from '@react-three/fiber';
import * as THREE from 'three';
import { degToRad } from 'three/src/math/MathUtils.js';
import { URDFJoint, URDFRobot } from 'urdf-loader';

import { useContainerSize } from '../../../components/zoom/use-container-size';
import { useRobotCatalogDefinitionQuery } from '../robot-catalog.hooks';
import { mapJointToURDFJoint, RobotModelConfig, robotModelPath, useLoadModelQuery } from './../robot-models-context';
import { RobotViewerScene, SCENE_COLORS, useConfigureModelShadows } from './../robot-viewer-scene';

import classes from './robot-viewer.module.css';

/** Material name used by the dark parts in the Trossen URDF. */
const TROSSEN_DARK_MATERIAL = 'trossen_black';

/**
 * Find the shared `trossen_black` material on the model and replace its dark
 * texture with a solid color.
 *
 * The model is guaranteed to have all its STL meshes loaded before it enters
 * React state (see `useLoadModelQuery` which resolves on
 * `LoadingManager.onLoad`), so a plain `useEffect` is sufficient here.
 *
 * Because urdf-loader uses a shared material instance for each named material,
 * mutating it in-place ensures all meshes (even nested deep in the tree) pick
 * up the change.  Originals are restored on cleanup.
 */
const useBrightenDarkMaterials = (model: URDFRobot | undefined, enabled: boolean) => {
    useEffect(() => {
        if (!model || !enabled) return;

        const saved: {
            mat: THREE.MeshPhongMaterial;
            map: THREE.Texture | null;
            color: THREE.Color;
        }[] = [];

        const seen = new Set<THREE.Material>();

        model.traverse((node) => {
            if (!(node as THREE.Mesh).isMesh) {
                return;
            }
            const mesh = node as THREE.Mesh;
            const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];

            for (const mat of materials) {
                if (seen.has(mat)) {
                    continue;
                }

                seen.add(mat);

                if (!mat.name.toLowerCase().includes(TROSSEN_DARK_MATERIAL)) {
                    continue;
                }

                const phong = mat as THREE.MeshPhongMaterial;
                saved.push({ mat: phong, map: phong.map, color: phong.color.clone() });

                phong.map = null;
                phong.color.copy(SCENE_COLORS.trossenReplacement);
                phong.needsUpdate = true;
            }
        });

        return () => {
            for (const s of saved) {
                s.mat.map = s.map;
                s.mat.color.copy(s.color);
                s.mat.needsUpdate = true;
            }
        };
    }, [model, enabled]);
};

interface GhostProps {
    model: URDFRobot;
    angles: Record<string, number>;
    jointMap: Record<string, string[]>;
    robot: RobotModelConfig;
}

const getDrivenJoints = (roots: URDFJoint[]) => {
    const driven = new Set(roots);
    for (const joint of driven) {
        joint.mimicJoints.forEach((mimic) => driven.add(mimic));
    }
    return driven;
};

const hasCompleteGhostPose = (model: URDFRobot, mappedNames: string[]) => {
    const joints = Object.values(model.joints);
    const dependent = new Set<URDFJoint>(joints.flatMap((joint) => joint.mimicJoints));
    const roots = mappedNames.map((name) => model.joints[name]);
    if (
        new Set(mappedNames).size !== mappedNames.length ||
        roots.some((joint) => !['revolute', 'prismatic'].includes(joint?.jointType) || dependent.has(joint))
    ) {
        return false;
    }

    const driven = getDrivenJoints(roots);
    // Otherwise the clone keeps part of the measured pose, not the leader pose.
    return joints.every((joint) => joint.jointType === 'fixed' || driven.has(joint));
};

const AlignmentGhost = ({ model, angles, jointMap, robot }: GhostProps) => {
    const { overlay, material: overlayMaterial } = useMemo(() => {
        const ghost = model.clone();
        const material = new THREE.MeshBasicMaterial({
            color: '#38bdf8',
            transparent: true,
            opacity: 0.32,
            depthWrite: false,
        });
        const drivenJoints: ReadonlySet<THREE.Object3D> = getDrivenJoints(
            Object.values(jointMap)
                .flat()
                .map((name) => ghost.joints[name])
        );
        ghost.traverse((node) => {
            if (!(node instanceof THREE.Mesh)) return;
            // Fixed base geometry already appears on the measured model.
            let parent = node.parent;
            while (parent && !drivenJoints.has(parent)) parent = parent.parent;
            node.visible = node.visible && parent !== null;
            node.material = material;
            node.castShadow = node.receiveShadow = false;
        });
        return { overlay: ghost, material };
    }, [model, jointMap]);
    useEffect(() => () => overlayMaterial.dispose(), [overlayMaterial]);
    useLayoutEffect(() => {
        for (const [name, value] of Object.entries(angles)) {
            mapJointToURDFJoint({ name, value }, overlay, jointMap, robot);
        }
    }, [angles, overlay, jointMap, robot]);
    return <primitive object={overlay} dispose={null} />;
};

const ActualURDFModel = ({
    model,
    isTrossen,
    ghost,
}: {
    model: URDFRobot;
    isTrossen: boolean;
    ghost?: Omit<GhostProps, 'model'>;
}) => {
    // Rotate -90 degrees around X-axis (π/2 radians)
    const rotation = [-Math.PI / 2, 0, (-1 * Math.PI) / 4] as const;
    const scale = [3, 3, 3] as const;

    useBrightenDarkMaterials(model, isTrossen);
    useConfigureModelShadows(model);

    return (
        <group rotation={rotation} scale={scale}>
            <primitive object={model} />
            {ghost && <AlignmentGhost model={model} {...ghost} />}
        </group>
    );
};

interface RobotViewerProps {
    robot: RobotModelConfig;
    ghostAngles?: Record<string, number>;
    featureValues?: number[];
    featureNames?: string[];
}

export const UnavailableRobotViewer = ({ robotType }: { robotType: string }) => (
    <div className={classes.viewer}>
        <div className={classes.canvas}>
            <div className={classes.errorOverlay} role='alert'>
                <span>
                    Plugin unavailable: reinstall <strong>{robotType}</strong> to view or interact with this robot.
                </span>
            </div>
        </div>
    </div>
);

export const RobotViewer = ({
    robot = { type: 'SO101_Follower' },
    featureValues,
    featureNames,
    ghostAngles,
}: RobotViewerProps) => {
    const angle = degToRad(-45);
    const isTrossen = robot.type.toLowerCase().includes('trossen');

    const { data: definition } = useRobotCatalogDefinitionQuery(robot.type);
    const jointMap = definition.joint_map;
    const hasModel = robotModelPath(definition) !== null;

    const { data: model, error, isPending } = useLoadModelQuery(robot.type);
    const ghostFeatures = Object.keys(ghostAngles ?? {});
    const ghost =
        model &&
        ghostAngles &&
        ghostFeatures.length > 0 &&
        ghostFeatures.every(
            (name) => name.endsWith('.pos') && Number.isFinite(ghostAngles[name]) && jointMap[name]?.length
        ) &&
        Object.keys(jointMap).every((name) => !jointMap[name].length || Object.hasOwn(ghostAngles, name)) &&
        hasCompleteGhostPose(
            model,
            ghostFeatures.flatMap((name) => jointMap[name])
        )
            ? { angles: ghostAngles, robot, jointMap }
            : undefined;
    const ref = useRef<HTMLDivElement>(null);
    const size = useContainerSize(ref);

    useEffect(() => {
        if (featureValues !== undefined && featureNames !== undefined && model !== undefined) {
            featureNames.forEach((_, index) => {
                mapJointToURDFJoint(
                    {
                        name: featureNames[index],
                        value: featureValues[index],
                    },
                    model,
                    jointMap,
                    robot
                );
            });
        }
    }, [featureValues, featureNames, model, jointMap, robot]);

    return (
        <div ref={ref} className={classes.viewer}>
            <div className={classes.canvas} style={{ height: `${size.height}px`, width: `${size.width}px` }}>
                <Canvas shadows>
                    <RobotViewerScene />
                    <PerspectiveCamera makeDefault position={[2.0, 1, 1]} />
                    <OrbitControls enableDamping={false} />
                    {model && (
                        <group key={model.uuid} position={[0, 0, 0]} rotation={[0, angle, 0]}>
                            <Suspense fallback={null}>
                                <ActualURDFModel model={model} isTrossen={isTrossen} ghost={ghost} />
                            </Suspense>
                        </group>
                    )}
                </Canvas>
                {!hasModel && (
                    <div className={classes.messageOverlay} role='status'>
                        No 3D model for this robot
                    </div>
                )}
                {hasModel && isPending && <div className={classes.loadingOverlay}>Loading robot model...</div>}
                {hasModel && error && (
                    <div className={classes.messageOverlay} role='alert'>
                        <span>No 3D model for this robot</span>
                        <span className={classes.messageDetail}>
                            {error instanceof Error ? error.message : String(error)}
                        </span>
                    </div>
                )}
            </div>
        </div>
    );
};
