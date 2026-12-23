---
sidebar_position: 2
sidebar_label: Getting Started
---

# Getting started

Tutorials that take you from an installed Studio to a policy running on hardware. Each guide builds on the previous one.

| Tutorial                                     | Starting point             | Outcome                                                                   |
| -------------------------------------------- | -------------------------- | ------------------------------------------------------------------------- |
| [Installation](installation.md)              | A workstation and hardware | Docker or native Studio install                                           |
| [Quickstart](quickstart.md)                  | Installed Studio           | Orientation through projects, recording, training, and execution          |
| [Record, train, deploy](studio-workflow.md)  | Verified environment       | Reviewed dataset, trained model, and a supervised trial                   |
| [Studio to Runtime](studio-to-runtime.md)    | Studio-trained model       | Deployment that runs without Studio                                       |

## Learning path

```mermaid
graph LR
    A[Installation] --> B[Quickstart]
    B --> C[Studio workflow]
    C --> D[Studio to Runtime]
```

## Before you start

- A supported robot, calibrated, with its emergency stop reachable — or [MuJoCo simulation](../how-to/simulation.md) if you want to try Studio without physical hardware.
- One or more cameras.
- Disk space for datasets and model exports.
- Compute appropriate to the policy you intend to train.

Tutorial values such as frame rate, duration, and batch size are illustrative. Use policy- and hardware-compatible settings. Begin physical execution only after calibration, action semantics, and protective mechanisms are verified.

## Next steps

- [How-to guides](../how-to/README.md) for specific tasks.
- [Concepts](../explanation/README.md) for why the workflow is structured this way.
