---
sidebar_position: 3
sidebar_label: How-To Guides
---

# How-to guides

Goal-oriented guides for specific tasks in an existing Studio workflow. Each guide assumes Studio is installed and a project exists.

## Set up

- [Install Studio](../getting-started/installation.md).
- [Update an existing installation](updating.md).
- [Install robot, camera, and simulation plugins](plugins.md).
- [Configure robots, cameras, and environments](environments.md).
- [Try Studio with MuJoCo simulation](simulation.md).
- [Connect a robot over a virtual serial port](virtual-usb-ports.md).

## Collect and train

- [Record, review, import, and export datasets](datasets.md).
- [Train and manage models](training.md).
- [Train on a remote or cloud target](remote-training/README.md).

## Run and operate

- [Run a policy in Studio or export it for deployment](deployment.md).
- [Prepare a backup](backup.md).
- [Troubleshoot application and remote-job failures](troubleshooting.md).

Hardware-plugin and inference implementation details belong to [OpenVINO PhysicalAI](https://github.com/openvinotoolkit/physicalai). Data-module, policy, and export implementation details belong to the [PhysicalAI library](https://github.com/open-edge-platform/physical-ai-studio/blob/main/library/README.md). Studio guides describe application operation and link to those contracts rather than maintaining a second copy.

## Related

- [Getting started](../getting-started/README.md) if you are new to the application.
- [Concepts](../explanation/README.md) for why the workflow is structured this way.
- [Reference](../reference/README.md) for commands and training-target boundaries.
