---
sidebar_position: 2
---

# Training backends

A training backend determines where a job runs. Studio registers it as a **training target**. Choose it independently of the robot's eventual inference backend.

| Target                                       | Use it for                              | Data flow and operations                                                    |
| -------------------------------------------- | --------------------------------------- | --------------------------------------------------------------------------- |
| [Local](local.md)                            | A host with sufficient compute          | Training uses the Studio backend host                                       |
| [Self-hosted remote](remote.md)              | Dedicated compute you administer        | Dataset snapshot sent to trainer; artifacts retrieved                        |
| [AWS Batch](aws-batch.md)                    | On-demand jobs in your AWS account      | Snapshot staged in S3; Batch job executes remotely                          |
| [AWS EC2 over SSH](aws-ec2.md)               | A persistent GPU trainer                | SSH-based remote workflow; instance remains running until terminated         |
| [Modal](modal.md)                            | On-demand GPU functions on Modal        | Snapshot uploaded to a Modal Volume; one GPU call per job                    |
| [Nebius](nebius.md)                          | Self-managed GPU host on Nebius         | Use the self-hosted remote workflow; no native provider adapter documented   |
| [Other providers](other-providers.md)        | User-managed orchestration              | Verify contracts, dependencies, security, and lifecycle first                |

For the difference between the two AWS resource models, see [AWS targets](aws.md). Local, remote, and cloud backend integrations are orchestration choices, not interchangeable policy-training engines.

## Before choosing

Check policy compatibility, GPU memory, credentials, network access, storage, and cleanup behavior. Training on NVIDIA hardware does not prevent exporting a compatible policy for Intel deployment.

Remote jobs transfer data outside the Studio host. Consult [Storage and data privacy](../../explanation/storage.md) and your organization's data-handling policy before submitting.

Provider registration is not resource lifecycle management. Removing a target from Studio does not necessarily terminate its instances or delete retained storage.

## Choosing a target

1. Confirm the policy you intend to train and the GPU memory it needs. See [Training](../../how-to/training.md).
2. Use [Local](local.md) when the Studio host meets them.
3. Use [Self-hosted remote](remote.md) when you administer a suitable GPU host.
4. Use [AWS Batch](aws-batch.md) or [AWS EC2 over SSH](aws-ec2.md) when the job should run in your AWS account.
5. Use [Modal](modal.md) for on-demand GPU functions without SSH or an AWS account.

Provisioning steps for each target are in [Remote training](../../how-to/remote-training/README.md).
