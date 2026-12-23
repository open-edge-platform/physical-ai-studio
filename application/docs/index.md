---
sidebar_position: 1
---

# Physical AI Studio

Studio is a local-first application for managing the robot-learning workflow through a web UI. It connects hardware configuration, demonstration recording, datasets, training, model management, and robot execution.

## What Studio manages

- **Projects:** group related work.
- **Robots and cameras:** configure and verify hardware integrations.
- **Environments:** combine robots, teleoperators, and cameras into reusable setups.
- **Datasets:** record, review, import, and export demonstrations.
- **Models and training jobs:** choose policies and compute targets, monitor progress, and retrieve artifacts.
- **Execution:** run a compatible model in Studio or export it for standalone Runtime deployment.

Studio uses the Training library for learning and Runtime components for hardware and inference. Installing the application is not required for Python or CLI workflows.

## For users

Follow this path from a fresh install to a policy running on hardware:

1. [Install Studio](getting-started/installation.md).
2. [Complete the first workflow](getting-started/quickstart.md).
3. Read [storage and data privacy](explanation/storage.md) before configuring remote services.

| I want to...                                     | Go to                                                                                    |
| ------------------------------------------------ | ---------------------------------------------------------------------------------------- |
| Install or update Studio                         | [Installation](getting-started/installation.md), [Updating Studio](how-to/updating.md)    |
| Install robot, camera, or simulation plugins     | [Plugins](how-to/plugins.md), [Simulation](how-to/simulation.md)                          |
| Configure robots, cameras, and environments      | [Environments](how-to/environments.md)                                                   |
| Record, review, import, or export datasets       | [Datasets](how-to/datasets.md)                                                           |
| Train a policy locally or remotely               | [Training](how-to/training.md), [Remote training](how-to/remote-training/README.md)              |
| Run a policy or export it for deployment         | [Deployment](how-to/deployment.md)                                                       |
| Connect a robot over a virtual serial port       | [Virtual USB ports](how-to/virtual-usb-ports.md)                                          |
| Back up an installation                          | [Backup](how-to/backup.md)                                                               |
| Diagnose a failure                               | [Troubleshooting](how-to/troubleshooting.md)                                             |

## For contributors

| I want to...                                          | Go to                                                                     |
| ----------------------------------------------------- | ------------------------------------------------------------------------- |
| Set up a development environment and open a pull request | [Contributing](development/contributing.md)                            |
| Add or change a robot or camera integration           | [Robot plugins](development/robot-plugins.md), [Camera plugins](development/camera-plugins.md) |
| Follow coding standards or run end-to-end tests       | [Testing and standards](development/testing-and-standards.md)             |
| Understand the internal design                        | [Runtime session architecture](explanation/runtime-session-architecture.md) |

## Find the guidance you need

- [Getting started](getting-started/README.md) teaches the end-to-end visual workflow and the handoff to standalone deployment.
- [How-to guides](how-to/README.md) cover specific application tasks.
- [Concepts](explanation/README.md) explain demonstrations, environments, policies, artifacts, and data movement.
- [Reference](reference/README.md) identifies application and service contracts and training-target boundaries.
- [Development](development/README.md) documents contribution workflows, standards, and testing.

For programmatic training, use the [PhysicalAI library](https://github.com/open-edge-platform/physical-ai-studio/blob/main/library/docs/index.md). To build a standalone application, use [OpenVINO PhysicalAI](https://github.com/openvinotoolkit/physicalai/blob/main/docs/index.md).
