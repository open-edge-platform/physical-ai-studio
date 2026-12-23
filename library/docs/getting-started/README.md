---
sidebar_position: 2
sidebar_label: Getting Started
---

# Getting Started

Learn PhysicalAI through hands-on tutorials. Each guide builds on the previous one.

## Tutorials

| Tutorial                                    | Description                           |
| ------------------------------------------- | ------------------------------------- |
| [Installation](installation.md)             | Install the library and prerequisites |
| [Quickstart](quickstart.md)                 | Train your first policy               |
| [First Benchmark](first-benchmark.md)       | Evaluate your trained policy          |
| [First Deployment](first-deployment.md)     | Export and deploy to production       |
| [Physical AI Studio](physical-ai-studio.md) | Manage workflows in the Studio web UI |

## Learning Path

```mermaid
graph LR
    A[Installation] --> B[Quickstart]
    B --> C[First Benchmark]
    C --> D[First Deployment]
```

## Prerequisites

- Python 3.12+
- Basic Python knowledge
- Disk space for demo datasets
- GPU recommended (CPU works but is slower)

## What You'll Build

By the end of these tutorials, you'll have:

1. A trained ACT policy on the ALOHA cube transfer task
2. Benchmark results showing your policy's performance
3. An exported model ready for deployment

## Next Steps

After completing the Getting Started tutorials:

- [How-To Guides](../how-to/README.md) - Solve specific problems
- [Explanation](../explanation/README.md) - Understand the architecture
