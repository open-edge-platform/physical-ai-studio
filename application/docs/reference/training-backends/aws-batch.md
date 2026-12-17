---
sidebar_position: 5
---

# AWS Batch

The AWS Provider target submits one-off policy training jobs to AWS Batch in your account. Studio stages a dataset snapshot in S3, tracks progress, and downloads model artifacts when the job finishes.

## Prepare and register

1. Verify account permissions, supported region, service quotas, and policy-compatible GPU capacity.
2. In **Settings > Training Targets**, select **AWS Provider**.
3. Deploy the supplied compatible CloudFormation stack, or use an existing deployment.
4. Wait for creation and copy the `StackIdentifier` output.
5. Register the target, configure authentication, and validate the connection.

The production guidance uses a provisioned robot identity to obtain temporary AWS credentials. Host AWS profiles are documented for development only. Follow the exact IAM and certificate steps in [Remote training](../../how-to/remote-training/aws-batch.md#provision-robot-identity) and review its known security limitations before deployment.

## Train and retrieve

Choose AWS Provider when creating a model job. Studio selects the instance type, queue, and job definition automatically:

| Policy       | Instance type  |
| ------------ | -------------- |
| ACT, SmolVLA | `g4dn.2xlarge` |
| Pi0.5        | `g6e.2xlarge`  |
| MolmoAct2    | `g7e.8xlarge`  |

Studio uploads the snapshot, submits work, streams status, logs, and metrics, and retrieves the export. Cancellation terminates the Batch job; verify provider state if connectivity fails.

Remote compute receives dataset content and may need model-download credentials. Use scoped tokens and review S3 retention, logs, and access control with your data policy.

## Cost and cleanup

The supplied stack scales compute to zero when idle, but storage and other resources can still incur charges. Confirm job completion or cancellation and retention separately from removing a Studio registration. Deprovision robot identities before deleting the stack.

For a continuously running GPU server instead, use [EC2 over SSH](aws-ec2.md); its cost and lifecycle model differs.

Next: [Training](../../how-to/training.md) to start a job.
