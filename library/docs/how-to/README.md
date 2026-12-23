---
sidebar_position: 3
sidebar_label: How-To Guides
---

# How-To Guides

Goal-oriented guides for specific tasks. Each guide assumes you've completed the [Getting Started](../getting-started/README.md) tutorials.

## Data

| Guide                                         | Description                                        |
| --------------------------------------------- | -------------------------------------------------- |
| [Recording a Dataset](recording-a-dataset.md) | What to record and why, so it actually trains well |

## Training

| Guide                                             | Description                                               |
| ------------------------------------------------- | --------------------------------------------------------- |
| [CLI Training](cli.md)                            | Train policies from the command line                      |
| [SnapFlow Distillation](snapflow-distillation.md) | Distill a policy to single-step (1-NFE) action generation |
| [Image Augmentations](image-augmentations.md)     | Configure image transforms for training                   |
| [Distributed Training (XPU)](distributed-xpu.md)  | Multi-GPU training on Intel XPU with `xpu_ddp`            |

## Engines

| Guide                                                      | Description                                                          |
| ---------------------------------------------------------- | -------------------------------------------------------------------- |
| [Add a Model Plugin](../development/add-a-model-plugin.md) | Train a framework's model with its own trainer and run it in Runtime |

## Benchmark

| Guide                           | Description                                    |
| ------------------------------- | ---------------------------------------------- |
| [Benchmark Guide](benchmark.md) | Evaluate policies on standardized environments |

## Export & Deployment

| Guide                                                                                                                         | Description                                                        |
| ----------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| [Export & Inference](export-inference.md)                                                                                     | Export trained checkpoints to OpenVINO, ONNX, Torch, or ExecuTorch |
| [Run a Policy on a Robot](https://github.com/openvinotoolkit/physicalai/blob/main/docs/how-to/runtime/run-policy-on-robot.md) | Deploy exported models with Physical AI Runtime                    |

## Quick Links

Looking for something else?

- **New to PhysicalAI?** → [Getting Started](../getting-started/README.md)
- **Architecture details?** → [Explanation](../explanation/README.md)
