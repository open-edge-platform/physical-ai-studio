---
sidebar_position: 2
---

# Physical AI concepts

Physical AI connects learned behavior to observations and actions in a physical environment. A robot policy does not simply label an image: it uses the inputs defined by its model contract to predict actions that an application can dispatch to a robot. Those actions can produce motion, so hardware protective controls and supervised evaluation remain essential.

## Projects and environments

A project groups a task's work. An environment defines the robots and cameras used for recording and execution. The follower performs the task; a leader or other teleoperator can provide demonstrations. Camera view names, calibration, joint order, and action units help define the environment's data contract.

Changing camera placement or calibration can change the learning problem even when the devices and tensor shapes remain the same. A saved environment is context for the workflow, not proof that every model can control it.

## Demonstrations, episodes, and datasets

A demonstration shows the intended task behavior. An episode is a bounded recording with a known start and end; a dataset combines episodes with their image, state, action, task, and timing metadata. Review demonstrations before training: a larger dataset with missing frames or incompatible action semantics is not necessarily better.

Studio records and manages datasets in the visual workflow. The [PhysicalAI library](https://github.com/open-edge-platform/physical-ai-studio/blob/main/library/README.md) owns the precise data loading and feature contract.

## Policies and training

A policy learns to predict actions from compatible observations, often including camera images, robot state, and task text. Different policy families have different input, compute, and export requirements. A pretrained checkpoint for one embodiment is not automatically suitable for another robot.

Training produces checkpoints and measurements. Falling loss means the optimization objective is improving; it does not establish successful or safe closed-loop behavior. Compare candidates with defined task criteria and repeated supervised trials.

## Checkpoints, exports, and execution

A checkpoint preserves model and training state. A deployment export packages supported backend artifacts and the processing metadata required to interpret live inputs and outputs. Downloading an export is not the same as proving it works on a particular device or through Studio's execution UI.

Studio coordinates the visual workflow; [OpenVINO PhysicalAI](https://github.com/openvinotoolkit/physicalai) provides the application interfaces for hardware and policy execution. Export lets a developer build a standalone application without keeping the Studio UI or training environment on the deployment host. Read [Architecture](architecture.md) for these handoffs.

## Local and remote workflows

Studio is local-first, not universally offline. Optional remote training transfers a dataset snapshot, and model downloads or Hub publishing also use the network. Training location is separate from inference location. See [Storage and data privacy](storage.md) before choosing a remote target.

Next: [complete your first Studio workflow](../getting-started/quickstart.md), then [record, train, and trial a policy end to end](../getting-started/studio-workflow.md).
