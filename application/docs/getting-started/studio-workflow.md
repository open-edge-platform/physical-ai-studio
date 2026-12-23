---
sidebar_position: 3
---

# Record, train, deploy with Studio

**Goal:** complete a visual learning workflow while preserving the environment and dataset contract.

Prerequisites: [Studio installed](installation.md), a supported calibrated leader/follower environment, working cameras, a task workspace, and suitable local or approved remote compute.

## 1. Establish a repeatable task

Choose a bounded manipulation task, define the successful outcome, and arrange a repeatable reset. Verify the hardware emergency stop and keep the workspace clear. Create the project and [environment](../how-to/environments.md), using stable camera names.

Changing camera placement, joint units, or robot calibration changes the learning problem. Record environment changes so you can tell whether existing datasets and models remain compatible.

## 2. Record useful demonstrations

Create a task-labeled dataset and follow [recording](../how-to/datasets.md). Review early episodes for missing frames, incorrect joint traces, and incomplete task execution.

Collect variation relevant to the intended deployment, not uncontrolled changes in camera placement or calibration. The source guide recommends at least 50 episodes as a starting point, but the required amount depends on task complexity and policy; it is not a success threshold.

## 3. Train a first candidate

Choose a supported policy and compute target in **Models**. Verify pretrained-asset access, inspect initial logs, and monitor the job.

Remote targets transfer a dataset snapshot; obtain approval before submission. Keep the dataset version and training configuration associated with the model. See [Training](../how-to/training.md) and [Remote training](../how-to/remote-training/README.md).

## 4. Validate behavior

Use [Studio execution](../how-to/deployment.md) in the matching environment. Reset the scene and conduct supervised trials with defined success and failure criteria. Do not extend run duration to compensate for unexplained actions. Iterate on data quality and policy settings before claiming task reliability.

## 5. Preserve the result

Export the dataset and the supported model formats, [back up](../how-to/backup.md) project state and calibration, and record trial outcomes and software versions.

**Expected result:** traceable demonstrations, model artifacts, and observed behavior in a verified environment.

## Next

- Continue with [Studio to Runtime](studio-to-runtime.md) to deploy the policy without the Studio UI.
- For artifact and format details, see [Deployment](../how-to/deployment.md).
