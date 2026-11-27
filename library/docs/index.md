# PhysicalAI Library Documentation

Welcome to the PhysicalAI Library documentation. This library helps you train and deploy Vision-Language-Action (VLA) policies for robotic imitation learning.

## Quick Links

| I want to...             | Go to                                           |
| ------------------------ | ----------------------------------------------- |
| Get started quickly      | [Quickstart](getting-started/quickstart.md)     |
| Install the library      | [Installation](getting-started/installation.md) |
| Train my first policy    | [Getting Started](getting-started/)             |
| Solve a specific problem | [How-To Guides](how-to/)                        |
| Understand how it works  | [Explanation](explanation/)                     |

## Getting Started

New to PhysicalAI? Start here:

1. **[Installation](getting-started/installation.md)** - Install the library
2. **[Quickstart](getting-started/quickstart.md)** - Train your first policy in 5 minutes
3. **[First Benchmark](getting-started/first-benchmark.md)** - Evaluate your trained policy
4. **[First Deployment](getting-started/first-deployment.md)** - Export and deploy to production

## Documentation Structure

This documentation follows the [Diátaxis framework](https://diataxis.fr/):

```text
docs/
├── getting-started/    # Tutorials - learning-oriented
├── how-to/             # How-to guides - goal-oriented
└── explanation/        # Explanation - understanding-oriented
```

### [Getting Started](getting-started/)

**Learning-oriented tutorials** that take you through a series of steps to complete a project. Start here if you're new.

### [How-To Guides](how-to/)

**Goal-oriented guides** that show you how to solve specific problems. Use these when you know what you want to do.

### [Explanation](explanation/)

**Understanding-oriented** discussion of concepts and design decisions. Read this to understand why things work the way they do.

## Workflow Overview

```mermaid
graph LR
    A[Record Demos] --> B[Train Policy]
    B --> C[Benchmark]
    C --> D{Good enough?}
    D -->|No| B
    D -->|Yes| E[Export]
    E --> F[Deploy]
```

## Supported Policies

| Policy                                       | Description                                                     | Reference                                                         |
| -------------------------------------------- | --------------------------------------------------------------- | ----------------------------------------------------------------- |
| **ACT**                                      | Action Chunking with Transformers                               | [Zhao et al. 2023](https://arxiv.org/abs/2304.13705)              |
| **SmolVLA**                                  | Lightweight vision-language-action model                        | [Cadene et al. 2025](https://arxiv.org/abs/2506.01844)            |
| **Pi0.5**                                    | Vision-Language-Action model with open-world generalization     | [Black et al. 2025](https://arxiv.org/pdf/2504.16054)             |
| **RLDX-1**                                   | Flow-matching VLA with a Qwen3-VL backbone and MSAT action head | [RLWRLD RLDX-1](https://huggingface.co/RLWRLD/RLDX-1-PT)          |
| [**DM0.5**](explanation/policy/dm05.md)      | Dexmal flow-matching VLA (inference and OpenVINO export)        | [lerobot/dm05_libero](https://huggingface.co/lerobot/dm05_libero) |
| [**Cosmos3**](explanation/policy/cosmos3.md) | World Action Model policy                                       | [NVIDIA et al. 2026](https://arxiv.org/abs/2606.02800)            |

Additional policies (Pi0, Pi0-FAST, GR00T, X-VLA) are also available
through the LeRobot wrapper via `get_policy(..., source="lerobot")`.

## Native Framework Engines

Use [`physicalai.engine`](explanation/policy/engine-and-frameworks.md) to run a framework's own trainer instead of wrapping its model in Lightning. The first-party `physicalai.train.Trainer` remains the Lightning API; the optional LeRobot plugin provides `LeRobotEngine`, native `physicalai train lerobot` argument passthrough, and a locked worker environment. Studio owns labels and forms separately through its policy catalog.

## Need Help?

- **Bug reports**: [GitHub Issues](https://github.com/open-edge-platform/physical-ai-studio/issues)
- **Questions**: [GitHub Discussions](https://github.com/open-edge-platform/physical-ai-studio/discussions)
- **Contributing**: [Contribution Guide](../../CONTRIBUTING.md)
