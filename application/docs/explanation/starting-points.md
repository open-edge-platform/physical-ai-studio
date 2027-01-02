---
sidebar_position: 1
---

# Choose your starting point

You do not need to install the entire Physical AI stack. Start with the product that matches your immediate goal.

| Your goal                                                              | Start here                                                                                     | What you need                                    |
| ---------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| Get started visually with hardware, data collection, and training       | [Studio quickstart](../getting-started/quickstart.md)                                           | Studio, a supported environment, and storage     |
| Train from an existing dataset with Python or the CLI                   | [PhysicalAI library](https://github.com/open-edge-platform/physical-ai-studio/blob/main/library/README.md) | Training library, a dataset, and compute |
| Deploy an already-exported policy                                       | [OpenVINO PhysicalAI](https://github.com/openvinotoolkit/physicalai)                            | Runtime and a compatible deployment package      |
| Build a custom robot application                                        | [Runtime configuration](https://github.com/openvinotoolkit/physicalai/blob/main/docs/how-to/config/write-runtime-config.md) | Runtime plus your hardware integrations |
| Contribute to Studio                                                    | [Contributing](../development/contributing.md)                                                  | The repository, uv, and Node.js                  |

## Understand the names

`physicalai` is the deployment distribution. `physicalai-train` is the training distribution. They expose different modules in the shared `physicalai` Python namespace: for example, `physicalai.inference` belongs to Runtime, while `physicalai.train` belongs to Training.

Runtime owns the `physicalai` executable and `pai` alias. Installing a coordinated Training release adds commands such as `fit`, `benchmark`, and `export`. The Studio application has its own `physicalai-studio` entry point, and the remote training service has `physicalai-trainer`. See [Commands](../reference/commands.md).

## Before moving a robot

Clear the workspace, verify calibration and joint limits, and keep the hardware's emergency-stop mechanism accessible. A software stop is not a safety-rated emergency stop.

Training success does not establish safe robot behavior. Evaluate the policy, verify observations and action units, and begin with supervised trials in a controlled environment.

Next: [Architecture](architecture.md).
