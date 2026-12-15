---
sidebar_position: 3
---

# AWS targets

Studio documents two different AWS workflows. Do not treat their cost and cleanup behavior as equivalent.

| Workflow                                      | Execution                                             | Cleanup                                                                        |
| --------------------------------------------- | ----------------------------------------------------- | ------------------------------------------------------------------------------ |
| [AWS Batch provider](aws-batch.md)            | One-off jobs with managed queues and S3 staging       | Supplied stack scales compute to zero when idle; storage charges remain         |
| [EC2 SSH trainer](aws-ec2.md)                 | Persistent GPU instance connected through SSH         | Instance keeps running until its CloudFormation stack or resources are removed  |

## Shared prerequisites

Both workflows need:

- an AWS account with permission to create the stack and its resources;
- enough On-Demand quota and capacity for the selected GPU instance type;
- an SSH key pair on the Studio host, for the EC2 workflow.

If the Studio backend must use a proxy for outbound connections, set `HTTPS_PROXY` and `HTTP_PROXY` before starting Studio, or in `application/docker/.env` for Docker Compose.

For cloud-based remote training, the Hugging Face token may be exposed in logs depending on your cloud provider settings. Use short-lived tokens scoped to the access required for training.

## AWS Batch

Use the dedicated [AWS Batch setup page](aws-batch.md) for this provider's registration, identity, job lifecycle, and cleanup.

1. Confirm account permissions, region support, service quotas, and policy-compatible capacity.
2. In **Settings > Training Targets**, select **AWS Provider**.
3. Deploy the supplied Batch stack or use an existing compatible deployment.
4. Copy its `StackIdentifier` output and register the target.
5. Configure authentication following the [provisioning steps](../../how-to/remote-training/aws-batch.md#provision-robot-identity), then validate the connection.
6. Select the target in a training job and monitor logs and metrics.

Studio uploads a dataset snapshot to S3, submits the job, and retrieves the trained model. Canceling a job terminates its Batch job; check provider state when connectivity is interrupted.

The source guide recommends a provisioned robot identity for production. Host AWS profiles are documented for development only. Review IAM, certificate permissions, token handling, and the guide's known security limitations before deployment.

## EC2 over SSH

Use the dedicated [AWS EC2 setup page](aws-ec2.md) for this persistent trainer's provisioning, connection, and termination.

Use the **SSH Remote Trainer** workflow and its **Deploy AWS stack** action. Supply the SSH public key, wait for stack creation, then register the instance using its outputs. The documented template uses `us-east-1`; do not assume it works unchanged in every region.

:::warning Costs and resource removal

Removing an EC2 target from Studio removes its registration, not its AWS resources. Terminate the instance or delete the appropriate stack when finished. Batch compute may scale to zero, but retained storage and other resources can still incur charges.

:::

Use the [remote training guide](../../how-to/remote-training/README.md) for exact templates, identity provisioning, quotas, and deprovisioning. Do not replace it with generic AWS credentials instructions.
