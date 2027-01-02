---
sidebar_position: 5
---

# AWS Batch

The **AWS** target submits one-off policy training jobs to AWS Batch in your account. Studio stages a dataset snapshot in S3, tracks progress, and downloads model artifacts when the job finishes.

For step-by-step stack deployment, robot identity provisioning, and registration, follow [How-to: AWS Batch](../../how-to/remote-training/aws-batch.md).

## Authentication and contract

- **Production:** provisioned robot identity via AWS IoT Greengrass (`GREENGRASS_CONFIG_PATH`, default `/var/snap/aws-iot-greengrass/common/greengrass/v2/config.yaml`) exchanging an X.509 certificate for temporary `StudioRole` credentials.
- **Development only:** named AWS profiles from `~/.aws` on the Studio backend host.
- **CloudFormation template:** `application/cloudformation/aws-batch-trainer.yaml` (register via its `StackIdentifier` output).

## Instance mapping

Studio selects the instance type, queue, and job definition automatically per policy:

| Policy       | Instance type  |
| ------------ | -------------- |
| ACT, SmolVLA | `g4dn.2xlarge` |
| Pi0.5        | `g6e.2xlarge`  |
| MolmoAct2    | `g7e.8xlarge`  |

Studio uploads the snapshot to S3, submits work, streams status, logs, and metrics, and retrieves the export. Cancellation terminates the Batch job; verify provider state if connectivity fails.

## Cost, security, and cleanup

The supplied stack scales compute to zero when idle, but S3 storage and other resources can still incur charges. Deprovision robot identities before deleting the stack. Review credential handling and known limitations in [Security and known limitations](../../how-to/remote-training/security.md#aws-batch).

For a continuously running GPU server instead, use [EC2 over SSH](aws-ec2.md); its cost and lifecycle model differs.

Next: [Training](../../how-to/training.md) to start a job.
