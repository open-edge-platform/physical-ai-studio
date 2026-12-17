---
sidebar_position: 4
---

# Export from Studio and run without Studio

**Goal:** move a trained policy from the UI to a standalone application while preserving the model and hardware contracts.

Prerequisites: a Studio-trained model with reviewed behavior, a supported export backend, a compatible [Runtime](https://github.com/openvinotoolkit/physicalai) deployment environment, and the robot and camera configuration used for recording.

## 1. Download the right artifact

Choose the model's supported export for your intended backend and device. Extract the complete package to the deployment host, for example `./exports/act`. Retain the manifest, weights, and preprocessing statistics. A training checkpoint alone is not the same package.

## 2. Preserve the environment mapping

Record the robot type and plugin, calibration, connection identity, joint ordering and units, action semantics, camera names and modes, task inputs, and control rate. Use these to construct a [Runtime configuration](https://github.com/openvinotoolkit/physicalai/blob/main/docs/how-to/config/write-runtime-config.md). A Studio project or environment record is not automatically that YAML.

Studio can also write a runtime configuration for an environment or a model export. Machine-specific values such as serial port paths and camera devices are flagged as `CHANGE_ME` in the generated bundle; update them for the deployment host. See [Runtime session architecture](../explanation/runtime-session-architecture.md#export) for what the export contains.

## 3. Install the deployment dependencies

Install Runtime plus the robot and camera plugins and the inference backend needed for the export. Check the selected device from the actual host or container. Training and Studio are not mandatory for the base OpenVINO/ONNX deployment path.

If the robot is supplied by a Studio plugin, install the same plugin distribution in the Runtime environment before running the downloaded configuration. See [Robot plugins](../development/robot-plugins.md#using-a-robot-plugin-with-the-physical-ai-runtime).

## 4. Verify before motion

Load the policy and compare representative observations with the export contract. Check output semantics and reset behavior. Follow [Run a policy](https://github.com/openvinotoolkit/physicalai/blob/main/docs/how-to/runtime/run-policy-on-robot.md) for a short supervised trial in a clear workspace.

If behavior differs from Studio, compare versions, preprocessing, task input, camera mapping, calibration, device and backend, and scheduling before retraining.

**Expected result:** the policy runs through Runtime independently of the UI, with traceable artifacts and a matching hardware configuration.

## Next

- [Deployment](../how-to/deployment.md) for the in-app execution path and export formats.
- [Storage and data privacy](../explanation/storage.md) for what leaves the Studio host.
