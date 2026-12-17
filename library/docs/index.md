---
sidebar_position: 1
---

# Physical AI Learning

`physicalai-train` is the training and evaluation library for Vision-Language-Action (VLA) policies in robot imitation learning. It depends on the runtime package, which owns the top-level `physicalai` executable: [Physical AI Studio](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/docs/index.md) contributes training and benchmark subcommands via entry points, and [Physical AI Runtime](https://github.com/openvinotoolkit/physicalai/blob/main/docs/index.md) provides shared configuration, data, and inference. The user-facing commands stay the same across all three.

## Quick Start

```bash
# Install
pip install physicalai-train

# Train
physicalai fit --config configs/physicalai/act/pusht/default.yaml

# Benchmark
physicalai benchmark \
    --benchmark physicalai.benchmark.gyms.LiberoBenchmark \
    --policy physicalai.policies.ACT \
    --ckpt_path ./checkpoints/model.ckpt

# Export
policy.export("./exports", backend="openvino")
```

## Getting Started

New to PhysicalAI? Follow the tutorials in order:

1. **[Installation](getting-started/installation.md)** - Install the library
2. **[Quickstart](getting-started/quickstart.md)** - Train your first policy in 5 minutes
3. **[First Benchmark](getting-started/first-benchmark.md)** - Evaluate your trained policy
4. **[First Deployment](getting-started/first-deployment.md)** - Export and deploy to production

Then go deeper:

- **[How-To Guides](how-to/README.md)** - Goal-oriented guides for specific tasks
- **[Policies](policies/README.md)** - First-party policies and third-party LeRobot wrappers
- **[Explanation](explanation/README.md)** - Concepts, architecture, and design decisions
- **[Development](development/README.md)** - Contributor rules for `library/`, including required security rules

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

| Policy                        | Description                                                     | Reference                                                    |
| ----------------------------- | --------------------------------------------------------------- | ------------------------------------------------------------ |
| [**ACT**](policies/act.md)                                     | Action Chunking with Transformers                               | [Zhao et al. 2023](https://arxiv.org/abs/2304.13705)         |
| [**SmolVLA**](policies/smolvla.md)                             | Lightweight vision-language-action model                        | [Cadene et al. 2025](https://arxiv.org/abs/2506.01844)       |
| [**Pi0.5**](policies/pi05.md)                                  | Vision-Language-Action model with open-world generalization     | [Black et al. 2025](https://arxiv.org/pdf/2504.16054)        |
| [**MolmoAct2**](policies/molmoact2.md)                         | Vision-language-action policy from the Allen Institute for AI   | [MolmoAct2 2026](https://arxiv.org/abs/2605.02881)           |
| [**RLDX-1**](policies/rldx1.md)                                | Flow-matching VLA with a Qwen3-VL backbone and MSAT action head | [RLWRLD RLDX-1](https://huggingface.co/RLWRLD/RLDX-1-PT)     |
| [**XR0**](policies/xr0.md)                                     | Xiaomi Robotics-0 flow-matching VLA                             | —                                                            |
| [**Cosmos3**](policies/cosmos3.md)                             | World Action Model policy                                       | [NVIDIA et al. 2026](https://arxiv.org/abs/2606.02800)       |
| [**PatchPolicy**](policies/patch-policy.md)                    | Vision-encoder patch policy with diffusion or VQ-BeT heads      | [Patch Policy 2026](https://arxiv.org/abs/2607.18236)        |

Additional policies (ACT, Diffusion, SmolVLA, Pi0, Pi0.5, Pi0-FAST, GR00T, and
X-VLA) are also available through the LeRobot wrapper via
`get_policy(..., source="lerobot")`. See [Policies](policies/README.md) for the
full list and details.

## Native Framework Engines

Use [`physicalai.engine`](explanation/policy/engine-and-frameworks.md) to run a framework's own trainer instead of wrapping its model in Lightning. The first-party `physicalai.train.Trainer` remains the Lightning API; the optional LeRobot plugin provides `LeRobotEngine`, native `physicalai train lerobot` argument passthrough, and a locked worker environment. Studio owns labels and forms separately through its policy catalog.

## Need Help?

- **Bug reports**: [GitHub Issues](https://github.com/open-edge-platform/physical-ai-studio/issues)
- **Questions**: [GitHub Discussions](https://github.com/open-edge-platform/physical-ai-studio/discussions)
- **Contributing**: [Contribution Guide](https://github.com/open-edge-platform/physical-ai-studio/blob/main/CONTRIBUTING.md)
