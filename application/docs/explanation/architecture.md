---
sidebar_position: 3
---

# Architecture

The stack separates learning from deployment. Studio orchestrates these components through its UI; developers can also use them independently.

| Component                                                                                     | Responsibility                                                                                |
| --------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| [Runtime](https://github.com/openvinotoolkit/physicalai)                                       | Policy loading, inference, camera capture, robot interfaces, and control-loop orchestration   |
| [Training](https://github.com/open-edge-platform/physical-ai-studio/blob/main/library/README.md) | Data modules, policies, PyTorch Lightning training, evaluation, and export                    |
| Studio                                                                                        | Projects, environments, demonstration recording, training-job orchestration, and in-app execution |

## The data-to-deployment contract

1. **Record demonstrations.** An environment defines the robot and cameras. Dataset features describe images, state, actions, tasks, and sampling rate.
2. **Train a policy.** A data module supplies batches and dataset statistics. A policy learns to predict actions. Checkpoints preserve training state and model parameters.
3. **Export and optimize.** Export produces backend-specific model artifacts and the metadata needed to interpret inputs and outputs.
4. **Deploy.** Runtime loads the deployment package, captures observations, and dispatches policy actions through the robot interface.

A checkpoint is not interchangeable with an exported deployment package. Preserve the entire export directory, including its manifest and preprocessing statistics, rather than copying only a model file.

## What each component owns

```mermaid
flowchart LR
  studio["Studio<br/>projects · recording · jobs · execution UI"] --> train["Training library<br/>data modules · policies · export"]
  studio --> runtime["Runtime<br/>inference · robots · cameras · control loop"]
  train --> artifacts["Checkpoints and exports"]
  artifacts --> runtime
```

Studio uses the Training library for learning and Runtime components for hardware and inference. The runtime session that Studio runs in-process is described in [Runtime session architecture](runtime-session-architecture.md); the export path it must remain compatible with is documented there under Export.

## Runtime responsibilities

Runtime separates policy computation from the hardware control loop. That separation allows a developer to test inference without commanding motion and to use a teleoperation source in place of a learned policy. Studio's own session follows the same rule: controls run as threads in the API process, and anything that holds hardware or holds the GIL for long runs in its own process.

## Match the contracts, not just the shapes

The same-sized vectors may describe different robots. Preserve camera names and image conventions, joint ordering and units, action semantics, normalization statistics, task inputs, and sampling rate throughout the workflow.

Camera keys must match what the model was trained on, which is not always the environment's current camera names. Studio checks the model's manifest when the model loads and refuses a model whose inputs do not fit the environment.

## Local and remote are independent choices

Training can run on the Studio host, a self-hosted trainer, or a supported cloud target. Deployment can use local inference or a remote inference host. Remote training sends a dataset snapshot; remote inference sends live observations and receives model outputs. Neither option is necessary for local operation.

See [Training backends](../reference/training-backends/README.md) for target boundaries and [Storage and data privacy](storage.md) for data movement.

Next: [Choose your starting point](starting-points.md).
