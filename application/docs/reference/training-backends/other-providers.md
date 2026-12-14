---
sidebar_position: 8
---

# Other providers

Integrate your own compute orchestration around Studio's dataset, job, and artifact contracts. A provider adapter is distinct from replacing the library's Lightning training engine.

## Current documentation scope

The Studio documentation covers local training, the self-hosted trainer service, AWS EC2 over SSH, AWS Batch, and Modal. For Nebius, see the [Nebius page](nebius.md): a self-managed GPU host can use the self-hosted remote workflow, but no native provider adapter is documented.

A GPU host from another cloud can use the documented [self-hosted remote workflow](remote.md) if it meets that workflow's requirements; that is distinct from a native provider integration.

## Evaluate a custom integration

Before integrating a backend, define and test:

- Dataset snapshot transfer, feature preservation, and storage limits.
- Training configuration and policy and dependency compatibility.
- Submission, job identity, progress, logs, and cancellation semantics.
- Checkpoint and export retrieval and artifact validation.
- Authentication, encrypted transport, token scope, and secret handling.
- Failure recovery, remote retention, resource teardown, and cost reporting.

## Provider adapters and training engines

Extending a training **provider** is different from replacing the training **engine**. The library is PyTorch Lightning-based. A custom engine needs a tested adapter for policy, data, checkpoint, and export contracts; arbitrary engines are not automatically interchangeable.

The [remote trainer contract](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/backend/docs/remote-trainer.md) and the existing trainer implementation are the starting points. Keep provider-specific instructions versioned with their owning integration.

Next: [Training backends](README.md) or [Training](../../how-to/training.md).
