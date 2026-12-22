---
sidebar_position: 4
---

# AWS EC2 over SSH

Use an EC2 GPU instance as a persistent SSH-connected training host. This uses Studio's [self-hosted remote trainer](remote.md) workflow, not the one-off [AWS Batch](aws-batch.md) provider.

For step-by-step stack deployment and registration in Studio, follow [How-to: AWS EC2 over SSH](../../how-to/remote-training/aws-ec2.md).

## Contract and outputs

- **CloudFormation template:** `application/cloudformation/remote-trainer.yaml` (requires `us-east-1`; stack creation takes 5–10 minutes).
- **Required outputs:** `SshHost`, `SshPort`, `SshUserName`, paired with a private key path resolved on the Studio backend host (inside the container for Docker deployments).
- **Transport:** SSH tunnel on an automatically assigned local loopback port; a lost connection does not necessarily stop an in-progress training job.

## Lifecycle and cleanup

The EC2 instance keeps running after training finishes. **Removing the target from Studio only deletes its registration—it does not terminate the EC2 instance or delete its CloudFormation stack.** Delete the CloudFormation stack when finished to stop compute and storage charges.

Keep SSH keys and forwarded model-download tokens scoped and protected. Review cloud logging and privilege guidance in [Security and known limitations](../../how-to/remote-training/security.md#aws-ec2-over-ssh).

Next: [AWS Batch](aws-batch.md) for the scale-to-zero resource model, or [Training](../../how-to/training.md) to start a job.
